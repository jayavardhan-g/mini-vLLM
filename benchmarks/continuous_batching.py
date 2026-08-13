"""Phase 3 result: continuous batching vs the static-batch runner.

Both use the same paged attention and the same model, so the only difference is
*scheduling*. That isolation is the point — a comparison against the Phase 0 HF
baseline would confound scheduling with attention implementation, and the naive
gather in Phase 2 is deliberately slow (Phase 5 fixes that).

What continuous batching wins, and what it does not:

* **Request throughput improves**, because a finished request leaves
  immediately instead of holding its slot until the slowest member of its batch
  is done. The more variance there is in output length, the bigger the gap.
* **Peak block usage goes up, not down.** Measured at 77 blocks for static
  against 175 for continuous. That is not a regression: static batching runs 8
  sequences at a time while continuous keeps all 32 resident, so it is holding
  four times the concurrency in roughly twice the memory. Blocks *are* returned
  the instant a request finishes — the per-request efficiency is better — but
  aggregate peak is driven by how many sequences are in flight. Trading memory
  for throughput is the intended bargain; `max_num_seqs` is the dial.

Output lengths are varied deliberately, since with uniform lengths static
batching wastes nothing and there is nothing to win — the same lesson the
Phase 1 fragmentation numbers taught.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from transformers import AutoTokenizer  # noqa: E402

from mini_vllm.constants import DEFAULT_BLOCK_SIZE, DEFAULT_MODEL  # noqa: E402
from mini_vllm.engine import ContinuousBatchingEngine  # noqa: E402
from mini_vllm.metrics import RequestMetrics, RunMetrics  # noqa: E402
from mini_vllm.model import PagedLlama, PagedRunner  # noqa: E402
from mini_vllm.runtime import configure_torch_runtime  # noqa: E402
from mini_vllm.scheduler import SchedulerConfig  # noqa: E402
from mini_vllm.workloads import WORKLOADS  # noqa: E402


def varied_lengths(num_requests: int, base: int, seed: int = 0) -> list[int]:
    """Output lengths spread around `base`.

    Real traffic does not finish in lockstep, and length variance is precisely
    what static batching handles badly.
    """
    import random

    rng = random.Random(seed)
    return [max(4, int(base * rng.uniform(0.2, 1.0))) for _ in range(num_requests)]


def run_static(model, prompt_ids, lengths, num_blocks, device) -> RunMetrics:
    """Static batches: a batch is done only when its slowest member is."""
    runner = PagedRunner(model, num_blocks=num_blocks, device=device)
    metrics: list[RequestMetrics] = []
    batch_size = 8
    torch.cuda.synchronize()
    start = time.perf_counter()
    peak_blocks = 0

    for offset in range(0, len(prompt_ids), batch_size):
        batch = prompt_ids[offset : offset + batch_size]
        batch_lengths = lengths[offset : offset + batch_size]
        arrival = time.perf_counter()
        # Every member runs for the batch maximum: that is the waste.
        outputs = runner.generate(batch, max_new_tokens=max(batch_lengths))
        torch.cuda.synchronize()
        finish = time.perf_counter()
        # Sampled inside the runner: blocks are freed before generate returns.
        peak_blocks = max(peak_blocks, runner.peak_blocks)
        for i, (prompt, want) in enumerate(zip(batch, batch_lengths)):
            metrics.append(
                RequestMetrics(
                    request_id=f"s{offset + i}",
                    prompt_tokens=len(prompt),
                    output_tokens=want,
                    arrival=arrival,
                    first_token=None,
                    finish=finish,
                )
            )
    wall = time.perf_counter() - start
    return RunMetrics(
        name="static-batching", model=DEFAULT_MODEL, dtype="bfloat16",
        device=torch.cuda.get_device_name(device), wall_time=wall, requests=metrics,
        peak_memory_bytes=torch.cuda.max_memory_allocated(device),
        extra={"batch_size": batch_size, "peak_blocks": peak_blocks},
    )


def run_continuous(model, prompt_ids, lengths, num_blocks, device) -> RunMetrics:
    engine = ContinuousBatchingEngine(
        model, num_blocks=num_blocks, block_size=DEFAULT_BLOCK_SIZE, device=device,
        scheduler_config=SchedulerConfig(max_num_seqs=64, max_num_batched_tokens=8192),
    )
    for i, (prompt, want) in enumerate(zip(prompt_ids, lengths)):
        engine.add_request(f"c{i}", prompt, want)

    peak_blocks = 0
    torch.cuda.synchronize()
    start = time.perf_counter()
    results = []
    while engine.scheduler.has_unfinished_requests():
        results.extend(engine.step())
        peak_blocks = max(peak_blocks, engine.allocator.num_allocated_blocks)
    torch.cuda.synchronize()
    wall = time.perf_counter() - start

    metrics = [
        RequestMetrics(
            request_id=r.request_id, prompt_tokens=len(r.prompt_token_ids),
            output_tokens=len(r.output_token_ids), arrival=start,
            first_token=r.first_token_time, finish=r.finish_time,
        )
        for r in results
    ]
    return RunMetrics(
        name="continuous-batching", model=DEFAULT_MODEL, dtype="bfloat16",
        device=torch.cuda.get_device_name(device), wall_time=wall, requests=metrics,
        peak_memory_bytes=torch.cuda.max_memory_allocated(device),
        extra={
            "peak_blocks": peak_blocks,
            "num_preemptions": engine.stats.num_preemptions,
            "num_iterations": engine.stats.num_iterations,
            "max_running": engine.stats.max_running,
        },
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--num-requests", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--num-blocks", type=int, default=4096)
    p.add_argument("--workload", default="independent", choices=list(WORKLOADS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default="results/continuous_batching.json")
    args = p.parse_args()

    configure_torch_runtime()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    requests = WORKLOADS[args.workload](
        num_requests=args.num_requests, max_new_tokens=args.max_new_tokens, seed=args.seed
    )
    prompt_ids = [tokenizer(r.prompt)["input_ids"] for r in requests]
    lengths = varied_lengths(len(prompt_ids), args.max_new_tokens, args.seed)
    print(f"{len(prompt_ids)} requests, output lengths {min(lengths)}-{max(lengths)} "
          f"(mean {sum(lengths)/len(lengths):.0f})")

    model = PagedLlama.from_pretrained(args.model, device=args.device)

    print("\nrunning static batching ...", flush=True)
    static = run_static(model, prompt_ids, lengths, args.num_blocks, args.device)
    print(static.render())

    print("\nrunning continuous batching ...", flush=True)
    continuous = run_continuous(model, prompt_ids, lengths, args.num_blocks, args.device)
    print(continuous.render())

    s, c = static.summary(), continuous.summary()
    speedup = c["request_throughput_req_s"] / s["request_throughput_req_s"]
    print(f"\n=== continuous vs static ===")
    print(f"  wall time      {s['wall_time_s']:.2f}s -> {c['wall_time_s']:.2f}s")
    print(f"  request tput   {s['request_throughput_req_s']:.2f} -> "
          f"{c['request_throughput_req_s']:.2f} req/s  ({speedup:.2f}x)")
    print(f"  output tput    {s['output_throughput_tok_s']:.1f} -> "
          f"{c['output_throughput_tok_s']:.1f} tok/s")
    print(f"  peak blocks    {s['peak_blocks']} -> {c['peak_blocks']}")
    print(f"  preemptions    n/a -> {c['num_preemptions']}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"static": static.to_dict(), "continuous": continuous.to_dict(),
         "speedup_req_s": speedup}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
