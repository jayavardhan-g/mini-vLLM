"""Correctness of the fused Triton decode kernel against the naive reference.

The bar for Phase 5 is that the kernel reproduces `paged_attention.py` on the
same cache. That reference is itself checked against a dense unpaged reference
in `test_paged_attention.py`, so the chain runs kernel -> naive gather -> dense
attention, with no step comparing something only against itself.

Every test here fragments the pool deliberately. Blocks allocated back to back
make correct indirection and off-by-one indirection produce identical answers,
so a test on a contiguous layout would pass for a kernel that ignores the block
table entirely — which is precisely the bug worth fearing.

Three failure modes get their own tests because each produces plausible output
rather than a crash:

* reading the wrong KV head under GQA (`test_gqa_mapping_*`),
* attending to the stale tail of a partly-filled final block
  (`test_stale_tail_*`), which a zero-filled fresh cache would hide,
* tiles that straddle block boundaries (`test_block_size_*`), which alignment
  between the tile width and the block size would hide.

The cache dtype is float32 unless a test says otherwise. Both paths reduce in
float32, so the residual difference is reduction *order* — real but tiny — and
a tight tolerance still distinguishes it from an indexing bug, which moves
whole vectors rather than their last few bits.
"""

from __future__ import annotations

import pytest
import torch

from mini_vllm.block_allocator import BlockAllocator
from mini_vllm.block_table import BlockTable
from mini_vllm.kv_cache import KVCacheConfig, PagedKVCache
from mini_vllm.paged_attention import paged_attention, write_kv_to_cache

pytest.importorskip("triton")

from mini_vllm.paged_attention_triton import (  # noqa: E402
    build_decode_metadata,
    can_use_decode_kernel,
    paged_attention_decode,
)

pytestmark = pytest.mark.gpu

DEVICE = "cuda"


def make_cache(num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float32):
    config = KVCacheConfig(
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=block_size,
        dtype=dtype,
    )
    return PagedKVCache(config, num_blocks=num_blocks, device=DEVICE)


def build_sequences(cache, context_lens, block_size, num_kv_heads, head_dim, seed=0):
    """Allocate fragmented block tables and fill them with random KV.

    Fragmentation is forced twice over, because the allocator will otherwise
    hand out a contiguous run and a contiguous run makes correct indirection
    indistinguishable from ignoring the block table altogether — verified by
    mutation: with the block-table load replaced by the logical index, the
    single-sequence cases still passed until this was added.

    1. Every other block is held out of the pool, so even one sequence on its
       own gets a strided, descending set of block ids. The decoy pool carries
       slack beyond what the sequences need so that no sequence can be handed
       block 0 — at block 0 the logical and physical indices coincide, and a
       kernel ignoring the block table would read exactly the right data.
    2. Sequences are grown one token at a time in round-robin order, so
       consecutive logical blocks of the same sequence land far apart.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    allocator = BlockAllocator(cache.num_blocks)

    blocks_needed = sum(
        (ctx + block_size - 1) // block_size for ctx in context_lens
    )
    decoy_count = min(2 * blocks_needed + 8, cache.num_blocks)
    decoys = [allocator.allocate() for _ in range(decoy_count)]
    held = decoys[1::2]
    for block_id in decoys[::2]:
        allocator.free(block_id)

    tables = [BlockTable(allocator, block_size) for _ in context_lens]

    remaining = list(context_lens)
    while any(remaining):
        for i, left in enumerate(remaining):
            if left:
                tables[i].append_tokens(1)
                remaining[i] -= 1

    for block_id in held:
        allocator.free(block_id)

    for table, ctx_len in zip(tables, context_lens):
        k = torch.randn(ctx_len, num_kv_heads, head_dim, generator=generator)
        v = torch.randn(ctx_len, num_kv_heads, head_dim, generator=generator)
        slots = torch.tensor(table.slot_mapping(), dtype=torch.long)
        write_kv_to_cache(cache, 0, slots, k.to(DEVICE), v.to(DEVICE))

    return tables


def run_both(cache, tables, context_lens, num_q_heads, head_dim, seed=1, dtype=None):
    """Run kernel and reference on identical inputs. Returns (fused, reference)."""
    dtype = dtype or cache.config.dtype
    generator = torch.Generator(device="cpu").manual_seed(seed)
    query = torch.randn(
        len(context_lens), num_q_heads, head_dim, generator=generator
    ).to(DEVICE, dtype)

    block_tables = [t.block_ids for t in tables]
    meta = build_decode_metadata(block_tables, context_lens, DEVICE)

    fused = paged_attention_decode(query, cache, 0, meta)
    reference = paged_attention(
        query, cache, 0, block_tables, [1] * len(context_lens), context_lens
    )
    return fused, reference


def assert_matches(fused, reference, rtol=1e-5, atol=1e-5):
    torch.testing.assert_close(fused, reference, rtol=rtol, atol=atol)


class TestMatchesReference:
    @pytest.mark.parametrize(
        "context_lens",
        [
            [1],                       # first decode step after a 1-token prompt
            [16],                      # exactly one full block
            [17],                      # one token into a second block
            [5, 33, 64, 129],          # ragged, spanning the 128-wide tile
            [300, 7, 151],             # long contexts beside a very short one
        ],
    )
    def test_fragmented_layouts(self, context_lens):
        cache = make_cache(num_blocks=256, block_size=16, num_kv_heads=2, head_dim=64)
        tables = build_sequences(cache, context_lens, 16, 2, 64)
        fused, reference = run_both(cache, tables, context_lens, num_q_heads=2, head_dim=64)
        assert_matches(fused, reference)

    @pytest.mark.parametrize("context_lens", [[64], [64, 64, 64], [300, 7, 151]])
    def test_blocks_are_actually_scattered(self, context_lens):
        """Guards the guard: on a contiguous layout these tests prove little.

        The single-sequence case is here because it is the one that silently
        regressed — the allocator hands out a contiguous run to a lone sequence
        unless the pool is fragmented first.
        """
        cache = make_cache(num_blocks=256, block_size=16, num_kv_heads=2, head_dim=64)
        tables = build_sequences(cache, context_lens, 16, 2, 64)

        multi_block = [t for t in tables if len(t.block_ids) > 1]
        assert multi_block, "no sequence spans two blocks; nothing to scatter"
        for table in multi_block:
            ids = table.block_ids
            gaps = [b - a for a, b in zip(ids, ids[1:])]
            assert any(gap != 1 for gap in gaps), f"blocks were contiguous: {ids}"

        # A single-block sequence cannot be scattered, but it must still not sit
        # at block 0, or "ignore the block table" would read the right data.
        for table in tables:
            assert table.block_ids[0] != 0, "sequence starts at block 0"


class TestGQA:
    @pytest.mark.parametrize("num_q_heads,num_kv_heads", [(8, 2), (32, 8), (4, 4)])
    def test_gqa_mapping_matches_reference(self, num_q_heads, num_kv_heads):
        """Query head h must read KV head h // group_size, not h % num_kv_heads.

        The wrong mapping still returns finite, sensibly-scaled output, so only
        a comparison against the reference catches it.
        """
        cache = make_cache(num_blocks=128, block_size=16,
                           num_kv_heads=num_kv_heads, head_dim=64)
        context_lens = [40, 96]
        tables = build_sequences(cache, context_lens, 16, num_kv_heads, 64)
        fused, reference = run_both(cache, tables, context_lens, num_q_heads, 64)
        assert_matches(fused, reference)


class TestStaleTailSlots:
    """A partly-filled final block must not leak its unwritten slots.

    A fresh cache is zeros, and zero keys score 0 rather than something extreme,
    so this bug hides completely unless the tail is poisoned first. These tests
    write large values into the slots past `context_len` — exactly what a real
    server sees when a block is reused by a later sequence.
    """

    @pytest.mark.parametrize("context_len", [1, 9, 17, 33, 130])
    def test_poisoned_tail_is_ignored(self, context_len):
        block_size = 16
        cache = make_cache(num_blocks=64, block_size=block_size,
                           num_kv_heads=2, head_dim=64)
        tables = build_sequences(cache, [context_len], block_size, 2, 64)

        # Poison every slot the sequence owns but has not filled. The slots are
        # addressed directly rather than through `BlockTable.slot_index`, which
        # by design refuses positions past the sequence's length — those are
        # exactly the positions under test here.
        table = tables[0]
        block_ids = table.block_ids
        owned = len(block_ids) * block_size
        if owned > context_len:
            k_flat, v_flat = cache.k_flat(0), cache.v_flat(0)
            stale = torch.tensor(
                [
                    block_ids[p // block_size] * block_size + p % block_size
                    for p in range(context_len, owned)
                ],
                dtype=torch.long,
                device=DEVICE,
            )
            k_flat[stale] = 50.0
            v_flat[stale] = -50.0

        fused, reference = run_both(cache, tables, [context_len], num_q_heads=2, head_dim=64)
        assert_matches(fused, reference)
        assert fused.abs().max().item() < 10.0, "stale tail values leaked into the output"


class TestBlockSizes:
    @pytest.mark.parametrize("block_size", [1, 4, 6, 16, 32])
    def test_block_size_independence(self, block_size):
        """Including sizes that are not powers of two and do not divide the tile.

        The kernel resolves the indirection per token rather than per block, so
        a tile may straddle any number of block boundaries. A block size of 6
        against a 128-wide tile is the case an aligned implementation gets wrong.
        """
        cache = make_cache(num_blocks=512, block_size=block_size,
                           num_kv_heads=2, head_dim=64)
        context_lens = [37, 200]
        tables = build_sequences(cache, context_lens, block_size, 2, 64)
        fused, reference = run_both(cache, tables, context_lens, num_q_heads=4, head_dim=64)
        assert_matches(fused, reference)


class TestDtypes:
    def test_bfloat16_matches_reference(self):
        """Looser tolerance, and deliberately so: bf16 has ~3 decimal digits.

        Both paths compute in float32 and store bf16, so the tolerance covers
        the final rounding, not the arithmetic.
        """
        cache = make_cache(num_blocks=128, block_size=16, num_kv_heads=8,
                           head_dim=64, dtype=torch.bfloat16)
        context_lens = [64, 129, 12]
        tables = build_sequences(cache, context_lens, 16, 8, 64)
        fused, reference = run_both(cache, tables, context_lens, num_q_heads=32, head_dim=64)
        assert_matches(fused, reference, rtol=2e-2, atol=2e-2)


class TestDispatchGuards:
    def test_rejects_mixed_prefill_batch(self):
        assert not can_use_decode_kernel([1, 5, 1], torch.device("cuda"))

    def test_accepts_pure_decode(self):
        assert can_use_decode_kernel([1, 1, 1], torch.device("cuda"))

    def test_rejects_cpu(self):
        assert not can_use_decode_kernel([1, 1], torch.device("cpu"))

    def test_rejects_empty(self):
        assert not can_use_decode_kernel([], torch.device("cuda"))

    def test_rejects_non_decode_query_shape(self):
        cache = make_cache(num_blocks=32, block_size=16, num_kv_heads=2, head_dim=64)
        tables = build_sequences(cache, [8], 16, 2, 64)
        meta = build_decode_metadata([tables[0].block_ids], [8], DEVICE)
        query = torch.randn(2, 2, 64, device=DEVICE)
        with pytest.raises(ValueError, match="metadata has 1"):
            paged_attention_decode(query, cache, 0, meta)

    def test_metadata_rejects_ragged_inputs(self):
        with pytest.raises(ValueError, match="block tables"):
            build_decode_metadata([[0], [1]], [4], DEVICE)
