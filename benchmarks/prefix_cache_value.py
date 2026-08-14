"""Phase 6: what a prefix-cache hit is actually worth, against context length.

`multi_turn.py` measures an 81.6% hit rate that saves no wall clock at all —
1.00x against a cache-off control. That looks like a broken cache and is not
one, so this script exists to explain it with measurements rather than
argument. It answers two questions in order.

**When does prefill start costing anything?** A forward pass has a fixed cost —
Python dispatch, kernel launches, 16 layers of small ops — that does not depend
on how many tokens it carries. Below some length the tokens are free. Table one
finds that length.

**What does a hit save, given that?** Table two times the same request twice:
once with 90% of its prefix already in the cache, once with an empty cache. The
last 10% always differs, so there is real work left either way — a fully cached
request would have nothing to prefill and the comparison would be vacuous.

The answer is that the crossover is around 1k tokens, and that the cache is
worth nothing below it and a large factor above it. Both facts belong in the
write-up: a hit rate quoted without the context length it was measured at does
not tell you whether the cache is earning its complexity.

Not run in CI — it needs a GPU and weights, and takes a few minutes.

Example:
    python benchmarks/prefix_cache_value.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mini_vllm.constants import DEFAULT_BLOCK_SIZE, DEFAULT_MODEL  # noqa: E402
from mini_vllm.engine import ContinuousBatchingEngine  # noqa: E402
from mini_vllm.model import PagedLlama  # noqa: E402
from mini_vllm.runtime import configure_torch_runtime  # noqa: E402
from mini_vllm.scheduler import SchedulerConfig  # noqa: E402

#: Stops at 16384. The naive prefill path materialises the full
#: [heads, q_len, ctx_len] score matrix, so 32768 tokens asks the allocator for
#: 128 GiB and dies even on a 141 GiB H200. That ceiling is a property of the
#: unfused prefill, not of the paged cache — see the README's known limitations.
SCALING_LENGTHS = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
VALUE_LENGTHS = [512, 1024, 2048, 4096, 8192]


def make_engine(model, device, enable_prefix_cache: bool):
    return ContinuousBatchingEngine(
        model,
        num_blocks=4096,
        block_size=DEFAULT_BLOCK_SIZE,
        device=device,
        scheduler_config=SchedulerConfig(max_num_seqs=8, max_num_batched_tokens=65536),
        enable_prefix_cache=enable_prefix_cache,
    )


def drain(engine) -> None:
    while engine.scheduler.has_unfinished_requests():
        engine.step()


def _median(values: list[float]) -> float:
    values = sorted(values)
    return values[len(values) // 2]


def time_prefill(model, device, num_tokens: int, repeats: int) -> float:
    """Median wall time of one prefill-only step over `num_tokens`."""
    samples = []
    for _ in range(repeats):
        engine = make_engine(model, device, enable_prefix_cache=False)
        # Arbitrary in-vocab ids; content cannot affect the timing.
        engine.add_request("r0", [1000 + (i % 5000) for i in range(num_tokens)], 1)
        torch.cuda.synchronize()
        start = time.perf_counter()
        engine.step()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return _median(samples)


def time_with_prefix(model, device, n: int, cached: bool, repeats: int) -> float:
    """Prefill time for a request sharing 90% of its prefix with an earlier one."""
    shared = n * 9 // 10
    base = [1000 + (i % 5000) for i in range(n)]
    other = base[:shared] + [7000 + (i % 500) for i in range(n - shared)]

    samples = []
    for _ in range(repeats):
        engine = make_engine(model, device, enable_prefix_cache=cached)
        engine.add_request("warm", base, 1)
        drain(engine)

        engine.add_request("timed", other, 1)
        torch.cuda.synchronize()
        start = time.perf_counter()
        drain(engine)
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return _median(samples)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--device", default="cuda")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", default="results/prefix_cache_value.json")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; this benchmark requires a GPU.")

    configure_torch_runtime()
    model = PagedLlama.from_pretrained(args.model, device=args.device)

    # Triton's first-launch compile and the allocator's initial growth would
    # otherwise be charged to the first row of the first table.
    time_prefill(model, args.device, 256, repeats=1)

    print("prefill cost against prompt length")
    print(f"  {'tokens':>7}  {'prefill':>10}  {'us/token':>9}  regime")
    scaling = []
    baseline_ms = None
    for n in SCALING_LENGTHS:
        ms = time_prefill(model, args.device, n, args.repeats) * 1000
        baseline_ms = ms if baseline_ms is None else baseline_ms
        regime = "overhead-bound" if ms < baseline_ms * 1.5 else "compute-bound"
        scaling.append({"tokens": n, "prefill_ms": ms, "regime": regime})
        print(f"  {n:>7}  {ms:>9.1f}ms  {ms * 1000 / n:>9.2f}  {regime}")

    print("\nwhat a 90%-cached prefix saves")
    print(f"  {'context':>7}  {'no cache':>10}  {'cached':>10}  {'saved':>9}  {'speedup':>8}")
    value = []
    for n in VALUE_LENGTHS:
        cold = time_with_prefix(model, args.device, n, cached=False, repeats=args.repeats)
        warm = time_with_prefix(model, args.device, n, cached=True, repeats=args.repeats)
        value.append({
            "context_tokens": n,
            "uncached_ms": cold * 1000,
            "cached_ms": warm * 1000,
            "speedup": cold / warm,
        })
        print(f"  {n:>7}  {cold * 1000:>9.1f}ms  {warm * 1000:>9.1f}ms"
              f"  {(cold - warm) * 1000:>8.1f}ms  {cold / warm:>7.2f}x")

    crossover = next((r["tokens"] for r in scaling if r["regime"] == "compute-bound"), None)
    print(f"\n  prefill becomes compute-bound at ~{crossover} tokens")
    print("  below that a cache hit skips tokens that were not costing anything")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "device": torch.cuda.get_device_name(args.device),
        "model": args.model,
        "prefill_scaling": scaling,
        "cache_value": value,
        "compute_bound_from_tokens": crossover,
    }, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
