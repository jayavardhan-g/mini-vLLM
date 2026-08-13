"""Phase 1 result: KV fragmentation, naive padding vs paged allocation.

Runs both allocation strategies over the same tokenized workload the Phase 0
baseline used, and reports how many allocated KV slots hold no token.

  naive   every sequence in a batch is padded to the batch's longest prompt,
          and KV is allocated across that padded length for the whole batch.
          Waste grows with how uneven the batch is.

  paged   each sequence takes whole blocks from a shared pool. Only its final
          block can be partial, so waste is bounded by block_size - 1 tokens
          per sequence no matter how long the sequence is.

No GPU or model weights needed — this is an allocation-accounting question, so
it only needs the tokenizer. Run it with the same --num-requests/--batch-size
as the baseline for a like-for-like comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from transformers import AutoTokenizer  # noqa: E402

from mini_vllm.block_allocator import BlockAllocator  # noqa: E402
from mini_vllm.block_table import BlockTable  # noqa: E402
from mini_vllm.constants import DEFAULT_BLOCK_SIZE, DEFAULT_MODEL  # noqa: E402
from mini_vllm.kv_cache import KVCacheConfig  # noqa: E402
from mini_vllm.workloads import WORKLOADS  # noqa: E402


def naive_waste(prompt_lens: list[int], gen: int, batch_size: int) -> tuple[int, int]:
    """(allocated_slots, useful_slots) under pad-to-longest static batching."""
    allocated = useful = 0
    for start in range(0, len(prompt_lens), batch_size):
        batch = prompt_lens[start : start + batch_size]
        padded = max(batch)
        allocated += len(batch) * (padded + gen)
        useful += sum(p + gen for p in batch)
    return allocated, useful


def paged_waste(
    prompt_lens: list[int], gen: int, block_size: int
) -> tuple[int, int, int]:
    """(allocated_slots, useful_slots, peak_blocks) under paged allocation.

    Every sequence is resident at once, which is the harder case for the pool
    and the regime continuous batching aims for.
    """
    total_tokens = sum(p + gen for p in prompt_lens)
    # Pool sized generously; we are measuring waste, not exhaustion.
    allocator = BlockAllocator(num_blocks=(total_tokens // block_size + len(prompt_lens) + 8))
    tables = []
    for p in prompt_lens:
        t = BlockTable(allocator, block_size)
        t.append_tokens(p)          # prefill
        for _ in range(gen):        # decode, one token at a time
            t.append_tokens(1)
        tables.append(t)

    allocated = sum(t.capacity for t in tables)
    useful = sum(t.num_tokens for t in tables)
    peak = allocator.num_allocated_blocks
    for t in tables:
        t.free()
    assert allocator.num_free_blocks == allocator.num_blocks, "leaked blocks"
    return allocated, useful, peak


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--num-requests", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default="results/fragmentation.json")
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    kv = KVCacheConfig.from_model_config(
        type("C", (), {  # minimal stand-in; only shape fields are read
            "num_hidden_layers": 16, "hidden_size": 2048,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 64,
        }),
        block_size=args.block_size,
    )

    report = {"model": args.model, "block_size": args.block_size,
              "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens,
              "kv_bytes_per_token": kv.bytes_per_token, "workloads": {}}

    for name, factory in WORKLOADS.items():
        reqs = factory(num_requests=args.num_requests,
                       max_new_tokens=args.max_new_tokens, seed=args.seed)
        lens = [len(tokenizer(r.prompt)["input_ids"]) for r in reqs]

        n_alloc, n_useful = naive_waste(lens, args.max_new_tokens, args.batch_size)
        p_alloc, p_useful, peak = paged_waste(lens, args.max_new_tokens, args.block_size)

        naive_frac = 1 - n_useful / n_alloc
        paged_frac = 1 - p_useful / p_alloc
        saved_gb = (n_alloc - p_alloc) * kv.bytes_per_token / 1024**3

        report["workloads"][name] = {
            "num_requests": len(lens),
            "prompt_tokens": sum(lens),
            "naive_allocated_slots": n_alloc,
            "naive_waste_frac": naive_frac,
            "paged_allocated_slots": p_alloc,
            "paged_waste_frac": paged_frac,
            "paged_peak_blocks": peak,
            "slots_saved": n_alloc - p_alloc,
            "kv_gb_saved": saved_gb,
        }

        print(f"\n=== {name} ({len(lens)} requests, {sum(lens)} prompt tokens) ===")
        print(f"  naive (pad to longest in batch of {args.batch_size}):")
        print(f"    allocated {n_alloc:>8} slots   waste {naive_frac*100:5.1f}%")
        print(f"  paged (block_size={args.block_size}):")
        print(f"    allocated {p_alloc:>8} slots   waste {paged_frac*100:5.1f}%"
              f"   peak {peak} blocks")
        arrow = f"  -> fragmentation {naive_frac*100:.1f}% -> {paged_frac*100:.1f}%"
        if paged_frac < naive_frac:
            print(f"{arrow}  ({naive_frac/max(paged_frac, 1e-9):.1f}x better), "
                  f"{n_alloc - p_alloc} slots saved")
        else:
            # Expected when prompts are near-uniform: padding wastes little, and
            # block rounding costs more than it saves. Paging's win comes from
            # length *variance*; this workload's win comes from Phase 4 sharing.
            print(f"{arrow}  (WORSE by {p_alloc - n_alloc} slots — prompts are "
                  f"near-uniform, so there is no padding waste to recover)")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
