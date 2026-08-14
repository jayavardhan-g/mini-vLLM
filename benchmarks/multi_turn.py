"""Phase 6 result: prefix-cache hit rate on a genuinely multi-turn workload.

The Phase 4 numbers (62.7% / 79.1%) came from the CPU oracle, and from a
workload where many *concurrent* requests shared one long head. Both facts
limit what they demonstrate: the oracle replaces the model with a hash chain,
and concurrent sharing is not what "multi-turn" means. This script measures the
real thing on the GPU — conversations that grow, where turn N+1's prompt is
turn N's prompt plus the model's own generated reply plus a new question.

That shape is where a prefix cache stops being an optimisation and becomes the
reason the request is affordable at all: by turn 4 almost the entire prompt has
already been through the model, and without a cache every token of it is
prefilled again.

**Three things this script does deliberately.**

*Conversations do not share prefixes with each other.* Each gets its own system
prompt tail and topic sequence, so every hit measured here is a conversation
reusing its own earlier turns. Mixed with cross-request sharing the hit rate
would be unattributable.

*The two arms are handed byte-identical prompts.* A throwaway materialisation
pass drives the conversations once and records the exact prompt token ids per
turn; both the cache-on and cache-off arms then replay those. Letting each arm
generate its own replies would let a single bfloat16 near-tie send the two arms
down different conversations, and the comparison would quietly stop being a
comparison.

*The arms alternate within a round.* Same reason as every other benchmark here
— the README records absolute throughput drifting ~1.5x with other users' jobs
on this box, so unpaired numbers measure the neighbours as much as the code.

The cache-off arm is the control that makes the hit rate mean something. A hit
rate with no control is a counter; a hit rate next to the wall time it saved is
a result.

Example:
    python benchmarks/multi_turn.py --conversations 8 --turns 4 --repeats 3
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

from mini_vllm.constants import DEFAULT_BLOCK_SIZE, DEFAULT_MODEL  # noqa: E402
from mini_vllm.engine import ContinuousBatchingEngine  # noqa: E402
from mini_vllm.model import PagedLlama  # noqa: E402
from mini_vllm.runtime import configure_torch_runtime  # noqa: E402
from mini_vllm.scheduler import SchedulerConfig  # noqa: E402
from mini_vllm.workloads import multi_turn_conversations  # noqa: E402


def make_engine(model, num_blocks, device, enable_prefix_cache: bool):
    return ContinuousBatchingEngine(
        model,
        num_blocks=num_blocks,
        block_size=DEFAULT_BLOCK_SIZE,
        device=device,
        scheduler_config=SchedulerConfig(max_num_seqs=64, max_num_batched_tokens=8192),
        enable_prefix_cache=enable_prefix_cache,
    )


def serve_turn(engine, prompts: list[list[int]], max_new_tokens: int, turn: int):
    """Submit one turn for every conversation and run it to completion."""
    for i, prompt in enumerate(prompts):
        engine.add_request(f"t{turn}-c{i}", prompt, max_new_tokens)

    torch.cuda.synchronize()
    start = time.perf_counter()
    finished = []
    while engine.scheduler.has_unfinished_requests():
        finished.extend(engine.step())
    torch.cuda.synchronize()
    wall = time.perf_counter() - start

    # Requests can finish in any order; the caller needs them per conversation.
    by_id = {r.request_id: r for r in finished}
    outputs = [list(by_id[f"t{turn}-c{i}"].output_token_ids) for i in range(len(prompts))]
    return outputs, wall


def _snapshot(stats):
    if stats is None:
        return None
    return {
        "total_query_tokens": stats.total_query_tokens,
        "cached_tokens_reused": stats.cached_tokens_reused,
        "num_queries": stats.num_queries,
        "num_hits": stats.num_hits,
    }


def _delta_hit_rate(before, after) -> dict:
    """Per-turn hit rate, from the difference between two cumulative snapshots.

    The counters are cumulative over the engine's life, so a running total would
    smear turn 1's guaranteed miss across every later turn and hide the shape
    that matters — the hit rate climbing with conversation depth.
    """
    queried = after["total_query_tokens"] - before["total_query_tokens"]
    reused = after["cached_tokens_reused"] - before["cached_tokens_reused"]
    queries = after["num_queries"] - before["num_queries"]
    hits = after["num_hits"] - before["num_hits"]
    return {
        "query_tokens": queried,
        "tokens_reused": reused,
        "token_hit_rate": reused / queried if queried else 0.0,
        "requests": queries,
        "requests_with_a_hit": hits,
    }


def materialise(model, tokenizer, args) -> list[list[list[int]]]:
    """Drive the conversations once to fix the exact prompt of every turn.

    Discarded except for the prompts. Its only job is to remove the model's own
    output from the list of things that can differ between the two arms.
    """
    conversations = multi_turn_conversations(
        num_conversations=args.conversations, turns=args.turns, seed=args.seed
    )
    engine = make_engine(model, args.num_blocks, args.device, enable_prefix_cache=True)
    turn_prompts = []

    for turn in range(args.turns):
        prompts = [
            tokenizer(c.prompt_for_turn(turn))["input_ids"] for c in conversations
        ]
        turn_prompts.append(prompts)
        outputs, _ = serve_turn(engine, prompts, args.max_new_tokens, turn)
        for conversation, output in zip(conversations, outputs):
            conversation.record_turn(turn, tokenizer.decode(output))

    lengths = [len(p) for prompts in turn_prompts for p in prompts]
    print(f"  materialised {args.turns} turns x {args.conversations} conversations; "
          f"prompt lengths {min(lengths)}-{max(lengths)} tokens")
    return turn_prompts


def run_arm(model, turn_prompts, args, enable_prefix_cache: bool) -> dict:
    """Replay every turn against one engine, with the cache on or off."""
    engine = make_engine(model, args.num_blocks, args.device, enable_prefix_cache)
    per_turn = []
    total_wall = 0.0

    for turn, prompts in enumerate(turn_prompts):
        before = _snapshot(engine.cache_stats)
        _, wall = serve_turn(engine, prompts, args.max_new_tokens, turn)
        after = _snapshot(engine.cache_stats)
        total_wall += wall

        entry = {"turn": turn + 1, "wall_s": wall}
        if before is not None:
            entry.update(_delta_hit_rate(before, after))
        per_turn.append(entry)

    result = {
        "prefix_cache": enable_prefix_cache,
        "wall_s": total_wall,
        "per_turn": per_turn,
        "num_preemptions": engine.stats.num_preemptions,
        "num_iterations": engine.stats.num_iterations,
    }
    if engine.cache_stats is not None:
        result["overall_token_hit_rate"] = engine.cache_stats.hit_rate
        result["overall_request_hit_rate"] = engine.cache_stats.request_hit_rate
        result["num_evictions"] = engine.cache_stats.num_evictions
    return result


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--conversations", type=int, default=8)
    p.add_argument("--turns", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--num-blocks", type=int, default=4096)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=3,
                   help="paired on/off rounds; the median speedup is reported")
    p.add_argument("--output", default="results/multi_turn.json")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; this benchmark requires a GPU.")

    configure_torch_runtime()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = PagedLlama.from_pretrained(args.model, device=args.device)

    print(f"materialising {args.conversations} conversations x {args.turns} turns ...",
          flush=True)
    turn_prompts = materialise(model, tokenizer, args)

    speedups, on_runs, off_runs = [], [], []
    for r in range(args.repeats):
        on_first = r % 2 == 0
        if on_first:
            on = run_arm(model, turn_prompts, args, True)
            off = run_arm(model, turn_prompts, args, False)
        else:
            off = run_arm(model, turn_prompts, args, False)
            on = run_arm(model, turn_prompts, args, True)

        speedup = off["wall_s"] / on["wall_s"]
        speedups.append(speedup)
        on_runs.append(on)
        off_runs.append(off)
        print(f"  round {r + 1}/{args.repeats}  cache-off {off['wall_s']:6.2f}s"
              f"  cache-on {on['wall_s']:6.2f}s  {speedup:5.2f}x"
              f"  (hit rate {on['overall_token_hit_rate']:.1%})"
              f"  ({'on first' if on_first else 'off first'})", flush=True)

    median_speedup = statistics.median(speedups)
    idx = min(range(len(speedups)), key=lambda i: abs(speedups[i] - median_speedup))
    representative = on_runs[idx]

    print("\n=== prefix cache on a multi-turn workload ===")
    print(f"  {args.conversations} conversations x {args.turns} turns, "
          f"{args.repeats} paired rounds")
    print("\n  turn   prompt tok   reused   hit rate   wall")
    for entry in representative["per_turn"]:
        print(f"  {entry['turn']:>4}   {entry['query_tokens']:>10}"
              f"   {entry['tokens_reused']:>6}   {entry['token_hit_rate']:>7.1%}"
              f"   {entry['wall_s']:>5.2f}s")
    print(f"\n  overall token hit rate   {representative['overall_token_hit_rate']:.1%}")
    print(f"  overall request hit rate {representative['overall_request_hit_rate']:.1%}")
    print(f"  evictions                {representative['num_evictions']}")
    print(f"  wall time vs cache off   {median_speedup:.2f}x faster "
          f"(rounds {min(speedups):.2f}-{max(speedups):.2f})")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "config": vars(args),
        "speedups": speedups,
        "median_speedup": median_speedup,
        "representative_round": idx,
        "cache_on": on_runs[idx],
        "cache_off": off_runs[idx],
    }, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
