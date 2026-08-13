"""Phase 0 baseline — naive HuggingFace `generate()`.

This is the comparison point for every later phase, so it is deliberately
*naive* in the specific ways this project exists to fix:

1. **Static batching.** Requests are grouped into fixed batches. A batch is only
   finished when its slowest member finishes; short requests sit idle holding
   memory. Continuous batching (Phase 3) removes this.
2. **Padded, contiguous KV.** Every sequence in a batch is left-padded to the
   batch's longest prompt, and HF allocates one dense KV tensor across that
   padded length. The padding slots are allocated but never carry real tokens —
   that is the internal fragmentation the paged allocator (Phase 1) removes, and
   we report it here as `kv_padding_waste_frac`.
3. **No cross-request reuse.** Two requests sharing a 500-token system prompt
   each prefill it from scratch. The radix-tree prefix cache (Phase 4) removes
   this.

Decoding is greedy (`do_sample=False`) so that later phases can be compared
against this run token-for-token, not just statistically.

Example:
    python benchmarks/baseline_hf.py --num-requests 32 --batch-size 8 \\
        --max-new-tokens 128 --workload independent
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor

# Allow running as a plain script without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mini_vllm.constants import DEFAULT_DTYPE, DEFAULT_MODEL  # noqa: E402
from mini_vllm.metrics import RequestMetrics, RunMetrics  # noqa: E402
from mini_vllm.runtime import DEFAULT_TORCH_THREADS, configure_torch_runtime  # noqa: E402
from mini_vllm.workloads import WORKLOADS  # noqa: E402

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


class StepTimer(LogitsProcessor):
    """Records a timestamp at each decode step.

    HF gives no first-token callback, but a logits processor runs once per
    generated token, immediately after that token's forward pass. The first call
    therefore marks the end of prefill — our TTFT. We synchronise only on the
    first call: an explicit sync every step would serialise generation and
    depress the throughput number we are trying to measure honestly.
    """

    def __init__(self) -> None:
        self.step_times: list[float] = []

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        if not self.step_times:
            torch.cuda.synchronize()
        self.step_times.append(time.perf_counter())
        return scores

    def reset(self) -> None:
        self.step_times = []


def kv_bytes_per_token(config, dtype: torch.dtype) -> int:
    """KV cache bytes for a single token across all layers (K and V)."""
    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    n_kv = getattr(config, "num_key_value_heads", config.num_attention_heads)
    return 2 * config.num_hidden_layers * n_kv * head_dim * dtype.itemsize


def run_baseline(args: argparse.Namespace) -> RunMetrics:
    torch_dtype = DTYPES[args.dtype]
    # Must happen before any generation. See mini_vllm.runtime: the thread count
    # is worth 33x on decode and the cuDNN SDPA backend costs ~12s per new
    # shape. Left at their defaults, every later phase's "speedup" would really
    # be a measurement of this misconfiguration.
    runtime_cfg = configure_torch_runtime(
        args.torch_threads, disable_cudnn_sdp=not args.keep_cudnn_sdp
    )

    print(f"Loading {args.model} ({args.dtype}) ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # Llama has no pad token; decoder-only generation needs LEFT padding so that
    # every sequence's last real token sits at the final position.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch_dtype,
        attn_implementation=args.attn_impl,
    ).to(args.device)
    model.eval()

    requests = WORKLOADS[args.workload](
        num_requests=args.num_requests, max_new_tokens=args.max_new_tokens, seed=args.seed
    )

    timer = StepTimer()
    metrics: list[RequestMetrics] = []
    allocated_kv_slots = 0
    useful_kv_slots = 0

    # --- warmup ---
    # Uses the real batch size, because the one-time costs (CUDA context setup,
    # cuBLAS handles, allocator growth) are shape-dependent: a batch-1 warmup
    # leaves the first measured batch cold and shows up as a TTFT outlier.
    # A server warms up before taking traffic, so excluding this is honest.
    if args.warmup:
        warm = tokenizer(
            [requests[0].prompt] * args.batch_size, return_tensors="pt", padding=True
        ).to(args.device)
        with torch.inference_mode():
            model.generate(
                **warm, max_new_tokens=8, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats(args.device)
    run_start = time.perf_counter()

    for start in range(0, len(requests), args.batch_size):
        batch = requests[start : start + args.batch_size]
        encoded = tokenizer(
            [r.prompt for r in batch], return_tensors="pt", padding=True
        ).to(args.device)

        # Real (unpadded) prompt length per request.
        real_lens = encoded["attention_mask"].sum(dim=1).tolist()
        padded_len = encoded["input_ids"].shape[1]

        timer.reset()
        arrival = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                # Force a fixed token count so throughput is not confounded by
                # requests that happen to emit EOS early.
                min_new_tokens=args.max_new_tokens if args.ignore_eos else None,
                do_sample=False,
                logits_processor=[timer],
                pad_token_id=tokenizer.pad_token_id,
            )
        torch.cuda.synchronize()
        finish = time.perf_counter()

        first_token = timer.step_times[0] if timer.step_times else None
        generated = out.shape[1] - padded_len

        for req, real_len in zip(batch, real_lens):
            metrics.append(
                RequestMetrics(
                    request_id=req.request_id,
                    prompt_tokens=int(real_len),
                    output_tokens=int(generated),
                    arrival=arrival,
                    first_token=first_token,
                    finish=finish,
                )
            )
            useful_kv_slots += int(real_len) + int(generated)

        # Naive serving allocates KV for the padded length, for every member.
        allocated_kv_slots += len(batch) * (padded_len + generated)

        done = min(start + args.batch_size, len(requests))
        # Per-batch timing is printed because this is a shared machine: a batch
        # that is several times slower than its peers means external CPU
        # contention, not a property of the code being measured.
        print(
            f"  batch {start // args.batch_size + 1}: {done}/{len(requests)} requests"
            f"  {finish - arrival:6.2f}s  ({(finish - arrival) / max(generated, 1) * 1000:6.1f} ms/tok)"
            f"  load={os.getloadavg()[0]:.1f}",
            flush=True,
        )

    wall = time.perf_counter() - run_start
    peak = torch.cuda.max_memory_allocated(args.device)

    per_token = kv_bytes_per_token(model.config, torch_dtype)
    waste_frac = 1.0 - (useful_kv_slots / allocated_kv_slots) if allocated_kv_slots else 0.0

    return RunMetrics(
        name=f"baseline-hf-{args.workload}",
        model=args.model,
        dtype=args.dtype,
        device=torch.cuda.get_device_name(args.device),
        wall_time=wall,
        requests=metrics,
        peak_memory_bytes=peak,
        extra={
            "batch_size": args.batch_size,
            "attn_impl": args.attn_impl,
            "workload": args.workload,
            "kv_bytes_per_token": per_token,
            "kv_slots_useful": useful_kv_slots,
            "kv_slots_allocated": allocated_kv_slots,
            # Headline fragmentation number the paged allocator must beat.
            "kv_padding_waste_frac": waste_frac,
            "kv_wasted_gb": (allocated_kv_slots - useful_kv_slots) * per_token / 1024**3,
            **runtime_cfg,
        },
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--dtype", default=DEFAULT_DTYPE, choices=list(DTYPES))
    p.add_argument("--device", default="cuda")
    p.add_argument("--workload", default="independent", choices=list(WORKLOADS))
    p.add_argument("--num-requests", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--attn-impl", default="sdpa", choices=["sdpa", "eager"])
    p.add_argument("--torch-threads", type=int, default=DEFAULT_TORCH_THREADS,
                   help="CPU threads for torch; the default matters a lot (see mini_vllm.runtime)")
    p.add_argument("--keep-cudnn-sdp", action="store_true",
                   help="keep the cuDNN SDPA backend (~12s host-side cost per new shape)")
    # On by default so throughput is not confounded by requests that emit EOS
    # early; --no-ignore-eos lets EOS stop generation for realism checks.
    p.add_argument("--no-ignore-eos", dest="ignore_eos", action="store_false", default=True,
                   help="let EOS end a request early (default: forces exactly --max-new-tokens)")
    p.add_argument("--no-warmup", dest="warmup", action="store_false", default=True)
    p.add_argument("--output", default="results/baseline_hf.json")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; this baseline requires a GPU.")

    results = run_baseline(args)
    print()
    print(results.render())
    path = results.save(args.output)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
