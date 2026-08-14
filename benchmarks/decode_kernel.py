"""Phase 5 result: the fused Triton decode kernel vs the naive Python gather.

Everything is held fixed except which attention implementation the decode steps
call — same weights, same scheduler, same block pool, same prompts, same
process. The Phase 3 benchmark isolated *scheduling*; this one isolates the
*kernel*, and the two are kept as separate scripts so neither result has to be
re-derived when the other changes.

Two things this script does that a naive timing harness would not:

**Runs the arms back to back and alternating.** The README records baseline
throughput varying ~1.5x with load on this shared box — 647 vs 1001 tok/s for
the same command. A number from one arm measured minutes after the other is
partly a measurement of what else was running. Arms alternate within a repeat
and the median is reported, so a transient neighbour job perturbs both.

**Checks the two arms produced the same tokens.** A decode kernel that is fast
because it is wrong is the failure mode worth guarding against, and a benchmark
that only reports throughput would not notice. This is a coarse check on top of
the numerical tests, not a substitute for them: bfloat16 near-ties mean the two
paths may legitimately diverge on a coin-flip token, so a mismatch is reported
with its position rather than asserted away.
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

from transformers import AutoTokenizer  # noqa: E402

from continuous_batching import varied_lengths  # noqa: E402

from mini_vllm.constants import DEFAULT_BLOCK_SIZE, DEFAULT_MODEL  # noqa: E402
from mini_vllm.engine import ContinuousBatchingEngine  # noqa: E402
from mini_vllm.metrics import RequestMetrics, RunMetrics  # noqa: E402
from mini_vllm.model import PagedLlama  # noqa: E402
from mini_vllm.runtime import configure_torch_runtime  # noqa: E402
from mini_vllm.scheduler import SchedulerConfig  # noqa: E402
from mini_vllm.workloads import WORKLOADS  # noqa: E402


def run_once(model, prompt_ids, lengths, num_blocks, device, fused: bool):
    """One full continuous-batching run with the attention path pinned."""
    previous = model.use_fused_decode
    model.use_fused_decode = fused
    try:
        engine = ContinuousBatchingEngine(
            model,
            num_blocks=num_blocks,
            block_size=DEFAULT_BLOCK_SIZE,
            device=device,
            scheduler_config=SchedulerConfig(
                max_num_seqs=64, max_num_batched_tokens=8192
            ),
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
    finally:
        model.use_fused_decode = previous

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
    run = RunMetrics(
        name="fused-decode" if fused else "naive-decode",
        model=DEFAULT_MODEL,
        dtype="bfloat16",
        device=torch.cuda.get_device_name(device),
        wall_time=wall,
        requests=metrics,
        peak_memory_bytes=torch.cuda.max_memory_allocated(device),
        extra={
            "attention": "fused-triton" if fused else "naive-gather",
            "num_iterations": engine.stats.num_iterations,
            "num_preemptions": engine.stats.num_preemptions,
        },
    )
    tokens = {r.request_id: list(r.output_token_ids) for r in results}
    return run, tokens


#: Mirrors `tests/greedy_compare.py`. bfloat16 has 8 mantissa bits, so logits
#: near 20 carry ~0.06 per ulp and a few accumulated operations reach ~0.15. A
#: top-2 gap under this is a coin flip; above it the two paths genuinely
#: disagree. Measured on this workload: every divergence came in at 0.125 or
#: exactly 0.0, i.e. the top two candidates were tied to the last bit.
NEAR_TIE_LOGIT_GAP = 0.5


def compare_tokens(naive: dict, fused: dict, prompt_ids, hf_model) -> dict:
    """Where the two arms diverged, and whether the model cared.

    A raw divergence count is misleading on its own. Greedy decoding takes an
    argmax, the two paths reduce over the context in different orders, and in
    bfloat16 the top two candidates are routinely separated by less than that
    difference — so a flip is expected and means nothing. One flip then changes
    every subsequent token, which is why this reports the *first* divergence per
    request and grades it by the model's confidence there, exactly as
    `assert_greedy_agrees` does for the tests.

    A confident disagreement is what a real kernel bug looks like. Those are
    counted separately and are the number worth reading.
    """
    device = next(hf_model.parameters()).device
    divergences = []

    for request_id in sorted(naive.keys() & fused.keys(), key=lambda s: int(s[1:])):
        a, b = naive[request_id], fused[request_id]
        position = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if position is None:
            continue

        context = list(prompt_ids[int(request_id[1:])]) + list(a[:position])
        with torch.inference_mode():
            logits = hf_model(torch.tensor([context], device=device)).logits[0, -1].float()
        top2 = torch.topk(logits, 2)
        gap = (top2.values[0] - top2.values[1]).item()

        divergences.append({
            "request_id": request_id,
            "position": position,
            "length": len(a),
            "naive_token": a[position],
            "fused_token": b[position],
            "top2_logit_gap": gap,
            "near_tie": gap < NEAR_TIE_LOGIT_GAP,
        })

    confident = [d for d in divergences if not d["near_tie"]]
    return {
        "num_requests_compared": len(naive.keys() & fused.keys()),
        "num_divergent_requests": len(divergences),
        "num_confident_disagreements": len(confident),
        "max_top2_gap": max((d["top2_logit_gap"] for d in divergences), default=0.0),
        "near_tie_threshold": NEAR_TIE_LOGIT_GAP,
        "divergences": divergences,
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--num-requests", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--num-blocks", type=int, default=4096)
    p.add_argument("--workload", default="independent", choices=list(WORKLOADS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=5,
                   help="alternating naive/fused rounds; the median is reported")
    p.add_argument("--output", default="results/decode_kernel.json")
    args = p.parse_args()

    configure_torch_runtime()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    requests = WORKLOADS[args.workload](
        num_requests=args.num_requests,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    prompt_ids = [tokenizer(r.prompt)["input_ids"] for r in requests]
    lengths = varied_lengths(len(prompt_ids), args.max_new_tokens, args.seed)
    print(f"{len(prompt_ids)} requests, output lengths {min(lengths)}-{max(lengths)} "
          f"(mean {sum(lengths) / len(lengths):.0f})")

    model = PagedLlama.from_pretrained(args.model, device=args.device)
    if not model.use_fused_decode:
        raise SystemExit("triton unavailable: the fused arm would silently be naive")

    # Warm up both paths. Triton compiles on first launch, and charging that
    # one-off cost to the first timed run would flatter whichever ran second.
    print("warming up both paths ...", flush=True)
    for fused in (False, True):
        run_once(model, prompt_ids[:4], lengths[:4], args.num_blocks, args.device, fused)

    rounds = []
    naive_tokens = fused_tokens = None
    for repeat in range(args.repeats):
        # Alternate the order so a drifting machine load does not land on one
        # arm systematically.
        order = (False, True) if repeat % 2 == 0 else (True, False)
        result = {}
        for fused in order:
            run, tokens = run_once(
                model, prompt_ids, lengths, args.num_blocks, args.device, fused
            )
            result["fused" if fused else "naive"] = run.summary()
            if fused:
                fused_tokens = tokens
            else:
                naive_tokens = tokens
        rounds.append(result)
        n = result["naive"]["output_throughput_tok_s"]
        f = result["fused"]["output_throughput_tok_s"]
        print(f"  round {repeat + 1}: naive {n:7.1f} -> fused {f:7.1f} tok/s "
              f"({f / n:.2f}x)", flush=True)

    def median(arm, field, sub=None):
        def value(r):
            v = r[arm][field]
            return v[sub] if sub else v

        return statistics.median(value(r) for r in rounds)

    naive_tput = median("naive", "output_throughput_tok_s")
    fused_tput = median("fused", "output_throughput_tok_s")
    naive_wall = median("naive", "wall_time_s")
    fused_wall = median("fused", "wall_time_s")
    agreement = compare_tokens(naive_tokens, fused_tokens, prompt_ids, model.hf)

    # The headline ratio is the median of the *paired* per-round speedups, not
    # the ratio of the two arms' independent medians. On this shared box the
    # absolute numbers drift by ~1.5x between rounds as other jobs come and go;
    # within a round both arms see the same machine, so the paired ratio cancels
    # what the unpaired one leaves in. Measured here: unpaired 4.77x against a
    # paired 7.51x on the same three rounds, purely from that drift.
    per_round = [
        r["fused"]["output_throughput_tok_s"] / r["naive"]["output_throughput_tok_s"]
        for r in rounds
    ]
    paired_speedup = statistics.median(per_round)

    print("\n=== fused vs naive decode ===")
    print(f"  speedup        {paired_speedup:.2f}x  "
          f"(median of per-round paired ratios: "
          f"{', '.join(f'{s:.2f}' for s in sorted(per_round))})")
    print(f"  wall time      {naive_wall:.2f}s -> {fused_wall:.2f}s (medians)")
    print(f"  output tput    {naive_tput:.1f} -> {fused_tput:.1f} tok/s (medians)")
    for stat in ("p50", "p99"):
        print(f"  {stat} latency    {median('naive', 'latency_s', stat):.3f}s -> "
              f"{median('fused', 'latency_s', stat):.3f}s")
    print(f"  mean TTFT      {median('naive', 'ttft_s', 'mean'):.4f}s -> "
          f"{median('fused', 'ttft_s', 'mean'):.4f}s")
    identical = agreement["num_requests_compared"] - agreement["num_divergent_requests"]
    print(f"\n  token agreement  {identical}/{agreement['num_requests_compared']} "
          f"requests identical, {agreement['num_divergent_requests']} diverged")
    print(f"  of those, confident disagreements: "
          f"{agreement['num_confident_disagreements']} "
          f"(max top-2 gap {agreement['max_top2_gap']:.4f} vs "
          f"{agreement['near_tie_threshold']} threshold)")
    if agreement["num_confident_disagreements"]:
        print("  *** a confident disagreement is a kernel bug, not float noise ***")
        for d in agreement["divergences"]:
            if not d["near_tie"]:
                print(f"    {d['request_id']} token {d['position']}/{d['length']}, "
                      f"gap {d['top2_logit_gap']:.4f}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "rounds": rounds,
        "median": {
            "speedup": paired_speedup,
            "speedup_method": "median of per-round paired ratios",
            "per_round_speedups": per_round,
            "speedup_unpaired": fused_tput / naive_tput,
            "naive_output_throughput_tok_s": naive_tput,
            "fused_output_throughput_tok_s": fused_tput,
            "naive_wall_time_s": naive_wall,
            "fused_wall_time_s": fused_wall,
        },
        "token_agreement": agreement,
        "config": vars(args),
    }, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
