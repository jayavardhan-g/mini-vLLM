"""Phase 6 result: the whole server against the naive HF baseline, like for like.

Earlier phases each isolated one variable — Phase 3 isolated scheduling, Phase 5
isolated the attention kernel. This one deliberately does *not* isolate: it
measures the system a user would actually deploy against the system they would
otherwise have written. That makes the comparison meaningful and the methodology
fragile, so the two confounds that matter are removed explicitly.

**Confound 1: output-length distribution.** The Phase 5 write-up compared a
baseline forced to exactly `--max-new-tokens` against a server running
`varied_lengths()`. Different amounts of work, so the ratio was partly a
measurement of the workload rather than the system. Here both arms are handed
the *identical* per-request length list, and two length modes are reported:

* `uniform` — every request gets exactly the same number of tokens. Static
  batching wastes nothing when all members of a batch finish together, so this
  strips Phase 3's contribution out almost entirely and measures the attention
  and memory path alone. **This is the conservative floor and the number to
  quote.**
* `varied` — lengths spread 0.2-1.0x, the same generator every other benchmark
  here uses. Realistic serving traffic, and the regime continuous batching
  exists for. The bigger number, and the one that needs its accounting
  explained (see below).

**Confound 2: host load.** This is a shared box; the README records the same
baseline command measuring 647 and 1001 tok/s on different days. Arms therefore
alternate *within* a round and the median of the per-round paired ratios is
reported, exactly as `decode_kernel.py` does. Taking each arm's median
independently reported 4.77x in Phase 5 where the paired ratios were 7.61, 4.76
and 7.51 — the arms had simply been measured under different neighbours.

**How the HF arm is accounted for in `varied` mode.** A static batch runs until
its slowest member is done, so every member is charged the batch maximum of
compute while only its own requested tokens are useful to the caller. Each
request is therefore *counted* at its intended length while the wall clock
absorbs the whole batch — which is precisely the waste continuous batching
removes. Both `output_tokens_useful` and `output_tokens_computed` are recorded
so the arithmetic is auditable rather than asserted. In `uniform` mode the two
are equal by construction and the question does not arise.

**Confound 3: when a request is considered to have arrived.** Both arms are
handed all N requests at once, so all N arrive at t=0. Timing an HF request from
the moment *its batch* is reached would erase the time it spent queued behind
earlier batches — the dominant term in its TTFT, and exactly the cost continuous
batching removes. Measuring it that way made the baseline look 8x better on TTFT
than it is. Both arms now measure from submission.

**Peak memory is not a clean comparison here** and is recorded only for the
record: both the HF model and `PagedLlama` are resident in one process so the
numbers include the other arm's weights. `fragmentation.py` is the script that
answers the memory question properly.

Example:
    python benchmarks/serving.py --repeats 3 --length-mode both
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from baseline_hf import StepTimer  # noqa: E402
from continuous_batching import varied_lengths  # noqa: E402

from mini_vllm.constants import DEFAULT_BLOCK_SIZE, DEFAULT_MODEL  # noqa: E402
from mini_vllm.engine import ContinuousBatchingEngine  # noqa: E402
from mini_vllm.metrics import RequestMetrics, RunMetrics  # noqa: E402
from mini_vllm.model import PagedLlama  # noqa: E402
from mini_vllm.runtime import configure_torch_runtime  # noqa: E402
from mini_vllm.scheduler import SchedulerConfig  # noqa: E402
from mini_vllm.workloads import WORKLOADS  # noqa: E402


def run_hf(hf_model, tokenizer, prompts, lengths, batch_size, device) -> RunMetrics:
    """Naive serving: static batches of `batch_size`, padded, dense KV.

    Mirrors `baseline_hf.py` exactly in how it generates; it differs only in
    taking a per-request length list so the two arms can be handed the same one.
    """
    timer = StepTimer()
    metrics: list[RequestMetrics] = []
    computed = 0

    torch.cuda.synchronize()
    start = time.perf_counter()

    for offset in range(0, len(prompts), batch_size):
        batch = prompts[offset : offset + batch_size]
        wants = lengths[offset : offset + batch_size]
        # The batch runs until its slowest member is done. That is the waste.
        budget = max(wants)

        encoded = tokenizer(batch, return_tensors="pt", padding=True).to(device)
        real_lens = encoded["attention_mask"].sum(dim=1).tolist()

        timer.reset()
        with torch.inference_mode():
            hf_model.generate(
                **encoded,
                max_new_tokens=budget,
                # Forced, so throughput is not confounded by an early EOS. The
                # engine arm has no eos_token_id set, so it too runs to exactly
                # the requested length — the arms stop for the same reason.
                min_new_tokens=budget,
                do_sample=False,
                logits_processor=[timer],
                pad_token_id=tokenizer.pad_token_id,
            )
        torch.cuda.synchronize()
        finish = time.perf_counter()

        first_token = timer.step_times[0] if timer.step_times else None
        computed += len(batch) * budget

        for real_len, want in zip(real_lens, wants):
            metrics.append(
                RequestMetrics(
                    request_id=f"hf{len(metrics)}",
                    prompt_tokens=int(real_len),
                    # Counted at what the caller asked for, not what the batch
                    # was charged. See the module docstring.
                    output_tokens=int(want),
                    # Every request arrives when the run starts, not when its
                    # batch is reached. Charging a request in batch 4 only from
                    # the moment batch 4 begins silently deletes the time it
                    # spent queued behind batches 1-3 — which is the dominant
                    # part of its TTFT and precisely what static batching costs
                    # you. The engine arm has always measured from submission,
                    # so this is what makes the two arms comparable.
                    arrival=start,
                    first_token=first_token,
                    finish=finish,
                )
            )

    wall = time.perf_counter() - start
    useful = sum(lengths)
    return RunMetrics(
        name="hf-static-batching",
        model=DEFAULT_MODEL,
        dtype="bfloat16",
        device=torch.cuda.get_device_name(device),
        wall_time=wall,
        requests=metrics,
        peak_memory_bytes=torch.cuda.max_memory_allocated(device),
        extra={
            "batch_size": batch_size,
            "output_tokens_useful": useful,
            "output_tokens_computed": computed,
            # 0.0 in uniform mode by construction; the static-batch tax in varied.
            "static_batch_waste_frac": 1.0 - useful / computed if computed else 0.0,
        },
    )


def run_ours(model, prompt_ids, lengths, num_blocks, device) -> tuple[RunMetrics, dict]:
    """Our server: continuous batching, paged KV, prefix cache, fused decode."""
    engine = ContinuousBatchingEngine(
        model,
        num_blocks=num_blocks,
        block_size=DEFAULT_BLOCK_SIZE,
        device=device,
        scheduler_config=SchedulerConfig(max_num_seqs=64, max_num_batched_tokens=8192),
    )
    for i, (prompt, want) in enumerate(zip(prompt_ids, lengths)):
        engine.add_request(f"r{i}", prompt, want)

    torch.cuda.synchronize()
    start = time.perf_counter()
    results = []
    while engine.scheduler.has_unfinished_requests():
        results.extend(engine.step())
    torch.cuda.synchronize()
    wall = time.perf_counter() - start

    metrics = [
        RequestMetrics(
            request_id=r.request_id,
            prompt_tokens=len(r.prompt_token_ids),
            output_tokens=len(r.output_token_ids),
            arrival=start,
            first_token=r.first_token_time,
            finish=r.finish_time,
        )
        for r in results
    ]

    cache = engine.cache_stats
    cache_extra = {}
    if cache is not None:
        cache_extra = {
            "prefix_cache_hit_rate": cache.hit_rate,
            "prefix_cache_tokens_reused": cache.cached_tokens_reused,
            "prefix_cache_query_tokens": cache.total_query_tokens,
            "prefix_cache_evictions": cache.num_evictions,
        }

    run = RunMetrics(
        name="mini-vllm-server",
        model=DEFAULT_MODEL,
        dtype="bfloat16",
        device=torch.cuda.get_device_name(device),
        wall_time=wall,
        requests=metrics,
        peak_memory_bytes=torch.cuda.max_memory_allocated(device),
        extra={
            "attention": "fused-triton" if model.use_fused_decode else "naive-gather",
            "num_iterations": engine.stats.num_iterations,
            "num_preemptions": engine.stats.num_preemptions,
            "max_running": engine.stats.max_running,
            **cache_extra,
        },
    )
    return run, cache_extra


def paired_rounds(args, hf_model, tokenizer, model, prompts, prompt_ids, lengths, mode):
    """Alternate the arms within each round and return the per-round ratios.

    Order alternates between rounds as well, so neither arm systematically gets
    the warmer cache or the quieter neighbour.
    """
    ratios, hf_runs, our_runs = [], [], []

    for r in range(args.repeats):
        hf_first = r % 2 == 0
        if hf_first:
            hf = run_hf(hf_model, tokenizer, prompts, lengths, args.batch_size, args.device)
            ours, _ = run_ours(model, prompt_ids, lengths, args.num_blocks, args.device)
        else:
            ours, _ = run_ours(model, prompt_ids, lengths, args.num_blocks, args.device)
            hf = run_hf(hf_model, tokenizer, prompts, lengths, args.batch_size, args.device)

        h, o = hf.summary(), ours.summary()
        ratio = o["output_throughput_tok_s"] / h["output_throughput_tok_s"]
        ratios.append(ratio)
        hf_runs.append(hf)
        our_runs.append(ours)
        print(
            f"  [{mode}] round {r + 1}/{args.repeats}"
            f"  hf {h['output_throughput_tok_s']:7.1f}"
            f"  ours {o['output_throughput_tok_s']:7.1f} tok/s"
            f"  ratio {ratio:5.2f}x"
            f"  ({'hf first' if hf_first else 'ours first'})",
            flush=True,
        )

    return ratios, hf_runs, our_runs


def run_mode(args, hf_model, tokenizer, model, prompts, prompt_ids, mode) -> dict:
    if mode == "uniform":
        lengths = [args.max_new_tokens] * len(prompt_ids)
    else:
        lengths = varied_lengths(len(prompt_ids), args.max_new_tokens, args.seed)

    print(
        f"\n=== {mode} lengths: {min(lengths)}-{max(lengths)} "
        f"(mean {sum(lengths) / len(lengths):.0f}, total {sum(lengths)}) ==="
    )

    ratios, hf_runs, our_runs = paired_rounds(
        args, hf_model, tokenizer, model, prompts, prompt_ids, lengths, mode
    )

    median_ratio = statistics.median(ratios)
    # The representative round is the one whose ratio is the median, so the
    # detailed numbers reported belong to a single real run rather than being
    # averaged across runs that saw different host load.
    idx = ratios.index(median_ratio) if len(ratios) % 2 else min(
        range(len(ratios)), key=lambda i: abs(ratios[i] - median_ratio)
    )
    print()
    print(hf_runs[idx].render())
    print()
    print(our_runs[idx].render())

    return {
        "length_mode": mode,
        "lengths": lengths,
        "ratios": ratios,
        "median_ratio": median_ratio,
        "representative_round": idx,
        "hf": hf_runs[idx].to_dict(),
        "ours": our_runs[idx].to_dict(),
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--num-requests", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=8, help="HF static batch size")
    p.add_argument("--num-blocks", type=int, default=4096)
    p.add_argument("--workload", default="independent", choices=list(WORKLOADS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=3,
                   help="paired rounds per length mode; the median ratio is reported")
    p.add_argument("--length-mode", default="both", choices=["uniform", "varied", "both"])
    p.add_argument("--output", default="results/serving.json")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; this benchmark requires a GPU.")

    configure_torch_runtime()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    requests = WORKLOADS[args.workload](
        num_requests=args.num_requests,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    prompts = [r.prompt for r in requests]
    prompt_ids = [tokenizer(r.prompt)["input_ids"] for r in requests]

    print(f"loading {args.model} twice (HF baseline + paged) ...", flush=True)
    hf_model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(args.device)
    hf_model.eval()
    model = PagedLlama.from_pretrained(args.model, device=args.device)
    if not model.use_fused_decode:
        raise SystemExit("triton unavailable: our arm would silently run the naive gather")

    # Warm both arms. CUDA context, cuBLAS handles and Triton's first-launch
    # compile are one-time costs; a server warms up before taking traffic, so
    # charging them to round 1 would misreport whichever arm ran first.
    print("warming up both arms ...", flush=True)
    warm_lengths = [8] * min(8, len(prompt_ids))
    run_hf(hf_model, tokenizer, prompts[:8], warm_lengths, args.batch_size, args.device)
    run_ours(model, prompt_ids[:8], warm_lengths, args.num_blocks, args.device)
    torch.cuda.synchronize()

    modes = ["uniform", "varied"] if args.length_mode == "both" else [args.length_mode]
    results = {}
    for mode in modes:
        torch.cuda.reset_peak_memory_stats(args.device)
        results[mode] = run_mode(args, hf_model, tokenizer, model, prompts, prompt_ids, mode)

    print("\n=== mini-vLLM vs naive HF baseline ===")
    print(f"  workload      {args.workload}, {args.num_requests} requests, "
          f"{args.repeats} paired rounds")
    for mode in modes:
        r = results[mode]
        spread = f"{min(r['ratios']):.2f}-{max(r['ratios']):.2f}"
        print(f"  {mode:<8}      {r['median_ratio']:.2f}x  (rounds {spread})")
    if "uniform" in results:
        print(f"\n  quote the uniform figure: {results['uniform']['median_ratio']:.2f}x")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "config": vars(args),
        "modes": results,
    }, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
