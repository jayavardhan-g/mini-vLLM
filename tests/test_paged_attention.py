"""Correctness of attention over scattered blocks.

The load-bearing test is `test_scattered_blocks_match_dense`: it deliberately
fragments the pool so a sequence's blocks are non-adjacent and in a shuffled
order, then checks the paged result against a dense reference computed on the
same data. Contiguous blocks would let an off-by-one in the indirection pass
unnoticed, which is the single most likely bug in this phase.

Tolerances are tight (exact or near-exact) rather than loose, because both
paths end in the same `attention_scores` call: any real difference is an
indexing bug, not float noise. Loose tolerances here would defeat the purpose.
"""

from __future__ import annotations

import pytest
import torch

from mini_vllm.block_allocator import BlockAllocator
from mini_vllm.block_table import BlockTable
from mini_vllm.kv_cache import KVCacheConfig, PagedKVCache
from mini_vllm.paged_attention import (
    _repeat_kv_heads,
    causal_mask,
    dense_attention_reference,
    gather_kv,
    paged_attention,
    write_kv_to_cache,
)

BS = 4  # block size; small so block boundaries land inside the test sequences


def make_cache(num_blocks=16, num_kv_heads=2, head_dim=8, num_layers=2,
               dtype=torch.float32, device="cpu"):
    config = KVCacheConfig(num_layers=num_layers, num_kv_heads=num_kv_heads,
                           head_dim=head_dim, block_size=BS, dtype=dtype)
    return PagedKVCache(config, num_blocks=num_blocks, device=device)


def fill_sequence(cache, layer, table, num_tokens, generator, num_kv_heads=2, head_dim=8):
    """Append tokens to a block table and write random KV into their slots."""
    table.append_tokens(num_tokens)
    k = torch.randn(num_tokens, num_kv_heads, head_dim, generator=generator)
    v = torch.randn(num_tokens, num_kv_heads, head_dim, generator=generator)
    slots = torch.tensor(table.slot_mapping()[-num_tokens:], dtype=torch.long)
    write_kv_to_cache(cache, layer, slots, k, v)
    return k, v


class TestWriteAndGather:
    def test_roundtrip_contiguous(self):
        cache = make_cache()
        allocator = BlockAllocator(16)
        table = BlockTable(allocator, BS)
        g = torch.Generator().manual_seed(0)
        k, v = fill_sequence(cache, 0, table, 10, g)

        gk, gv = gather_kv(cache, 0, table.block_ids, table.num_tokens)
        torch.testing.assert_close(gk, k)
        torch.testing.assert_close(gv, v)

    def test_roundtrip_with_fragmented_pool(self):
        """The blocks a sequence gets are non-adjacent; order must still hold."""
        cache = make_cache()
        allocator = BlockAllocator(16)
        taken = allocator.allocate_many(16)
        for b in taken[::2]:
            allocator.free(b)  # free every other block

        table = BlockTable(allocator, BS)
        g = torch.Generator().manual_seed(1)
        k, v = fill_sequence(cache, 0, table, 3 * BS, g)
        # The layout must actually be non-contiguous or this test proves nothing.
        assert any(b - a != 1 for a, b in zip(table.block_ids, table.block_ids[1:]))

        gk, _ = gather_kv(cache, 0, table.block_ids, table.num_tokens)
        torch.testing.assert_close(gk, k)

    def test_gather_truncates_partial_final_block(self):
        cache = make_cache()
        table = BlockTable(BlockAllocator(16), BS)
        g = torch.Generator().manual_seed(2)
        fill_sequence(cache, 0, table, BS + 1, g)
        gk, _ = gather_kv(cache, 0, table.block_ids, BS + 1)
        assert gk.shape[0] == BS + 1  # not 2 * BS

    def test_layers_are_independent(self):
        cache = make_cache(num_layers=2)
        table = BlockTable(BlockAllocator(16), BS)
        g = torch.Generator().manual_seed(3)
        k0, _ = fill_sequence(cache, 0, table, 5, g)
        gk1, _ = gather_kv(cache, 1, table.block_ids, 5)
        assert torch.all(gk1 == 0)  # layer 1 untouched

    def test_write_rejects_mismatched_slots(self):
        cache = make_cache()
        k = torch.randn(4, 2, 8)
        with pytest.raises(ValueError):
            write_kv_to_cache(cache, 0, torch.tensor([0, 1]), k, k)

    def test_gather_beyond_block_table_raises(self):
        cache = make_cache()
        table = BlockTable(BlockAllocator(16), BS)
        table.append_tokens(BS)
        with pytest.raises(ValueError):
            gather_kv(cache, 0, table.block_ids, 100)


class TestGQAHeadMapping:
    def test_repeat_interleave_grouping(self):
        """Query head h must read KV head h // group_size, not h % num_kv_heads."""
        x = torch.arange(2 * 2 * 1).float().reshape(2, 2, 1)  # [seq, kv_heads, dim]
        out = _repeat_kv_heads(x, num_q_heads=4)
        assert out.shape == (2, 4, 1)
        # kv head 0 -> q heads 0,1 ; kv head 1 -> q heads 2,3
        torch.testing.assert_close(out[:, 0], x[:, 0])
        torch.testing.assert_close(out[:, 1], x[:, 0])
        torch.testing.assert_close(out[:, 2], x[:, 1])
        torch.testing.assert_close(out[:, 3], x[:, 1])

    def test_identity_when_no_gqa(self):
        x = torch.randn(3, 4, 8)
        torch.testing.assert_close(_repeat_kv_heads(x, 4), x)

    def test_non_divisible_raises(self):
        with pytest.raises(ValueError):
            _repeat_kv_heads(torch.randn(2, 3, 4), num_q_heads=8)

    def test_llama_32_1b_ratio(self):
        """The real model: 32 query heads over 8 KV heads."""
        x = torch.randn(5, 8, 64)
        out = _repeat_kv_heads(x, 32)
        assert out.shape == (5, 32, 64)
        for q_head in range(32):
            torch.testing.assert_close(out[:, q_head], x[:, q_head // 4])


class TestCausalMask:
    def test_prefill_is_lower_triangular(self):
        m = causal_mask(4, 4, "cpu")
        torch.testing.assert_close(m, torch.tril(torch.ones(4, 4, dtype=torch.bool)))

    def test_decode_step_sees_full_history(self):
        """query_len 1 at context 10: masking on query index would allow only 1."""
        m = causal_mask(1, 10, "cpu")
        assert m.shape == (1, 10)
        assert m.all()

    def test_chunked_prefill_uses_absolute_positions(self):
        """3 new tokens onto a context of 8: they sit at positions 5,6,7."""
        m = causal_mask(3, 8, "cpu")
        assert m[0].sum() == 6  # position 5 attends to keys 0..5
        assert m[1].sum() == 7
        assert m[2].sum() == 8

    def test_query_longer_than_context_raises(self):
        with pytest.raises(ValueError):
            causal_mask(5, 3, "cpu")


class TestPagedMatchesDense:
    """The core Phase 2 claim, at tensor level."""

    def _setup(self, seed, num_tokens, num_q_heads=4, num_kv_heads=2, head_dim=8,
               fragment=False):
        cache = make_cache(num_blocks=32, num_kv_heads=num_kv_heads, head_dim=head_dim)
        allocator = BlockAllocator(32)
        if fragment:
            taken = allocator.allocate_many(32)
            for b in taken[::2]:
                allocator.free(b)
        table = BlockTable(allocator, BS)
        g = torch.Generator().manual_seed(seed)
        k, v = fill_sequence(cache, 0, table, num_tokens, g,
                             num_kv_heads=num_kv_heads, head_dim=head_dim)
        return cache, table, k, v, g

    def test_prefill_matches_dense(self):
        cache, table, k, v, g = self._setup(10, 10)
        q = torch.randn(10, 4, 8, generator=g)
        paged = paged_attention(q, cache, 0, [table.block_ids], [10], [10])
        dense = dense_attention_reference(q, k, v)
        torch.testing.assert_close(paged, dense)

    def test_scattered_blocks_match_dense(self):
        """Non-contiguous physical layout must not change the result at all."""
        cache, table, k, v, g = self._setup(11, 5 * BS, fragment=True)
        blocks = table.block_ids
        assert len(set(blocks)) == len(blocks)
        # Confirm the layout really is non-contiguous, else the test is vacuous.
        assert any(b - a != 1 for a, b in zip(blocks, blocks[1:]))

        q = torch.randn(5 * BS, 4, 8, generator=g)
        paged = paged_attention(q, cache, 0, [blocks], [5 * BS], [5 * BS])
        dense = dense_attention_reference(q, k, v)
        torch.testing.assert_close(paged, dense)

    def test_decode_step_matches_dense(self):
        """One new query token attending to a long existing context."""
        cache, table, k, v, g = self._setup(12, 17, fragment=True)
        q = torch.randn(1, 4, 8, generator=g)
        paged = paged_attention(q, cache, 0, [table.block_ids], [1], [17])
        dense = dense_attention_reference(q, k, v)
        torch.testing.assert_close(paged, dense)

    @pytest.mark.parametrize("num_tokens", [1, BS - 1, BS, BS + 1, 3 * BS, 3 * BS + 2])
    def test_block_boundary_lengths(self, num_tokens):
        """Lengths either side of a block boundary are where indexing breaks."""
        cache, table, k, v, g = self._setup(20 + num_tokens, num_tokens, fragment=True)
        q = torch.randn(num_tokens, 4, 8, generator=g)
        paged = paged_attention(q, cache, 0, [table.block_ids],
                                [num_tokens], [num_tokens])
        dense = dense_attention_reference(q, k, v)
        torch.testing.assert_close(paged, dense)

    def test_llama_shape_matches_dense(self):
        """Real GQA ratio: 32 query heads, 8 KV heads, head_dim 64."""
        cache, table, k, v, g = self._setup(
            99, 37, num_q_heads=32, num_kv_heads=8, head_dim=64, fragment=True
        )
        q = torch.randn(37, 32, 64, generator=g)
        paged = paged_attention(q, cache, 0, [table.block_ids], [37], [37])
        dense = dense_attention_reference(q, k, v)
        torch.testing.assert_close(paged, dense)


class TestBatched:
    def test_ragged_batch_matches_per_sequence_dense(self):
        """Mixed prefill/decode in one call: the Phase 3 continuous-batching shape."""
        cache = make_cache(num_blocks=64)
        allocator = BlockAllocator(64)
        g = torch.Generator().manual_seed(7)

        lengths = [9, 1, 20, 4]
        tables, kvs = [], []
        for n in lengths:
            t = BlockTable(allocator, BS)
            kvs.append(fill_sequence(cache, 0, t, n, g))
            tables.append(t)

        # Sequence 0 prefills all 9; the rest contribute one decode token each.
        query_lens = [9, 1, 1, 1]
        context_lens = lengths
        q = torch.randn(sum(query_lens), 4, 8, generator=g)

        paged = paged_attention(q, cache, 0, [t.block_ids for t in tables],
                                query_lens, context_lens)

        expected, offset = [], 0
        for (k, v), q_len, ctx_len in zip(kvs, query_lens, context_lens):
            qi = q[offset : offset + q_len]
            offset += q_len
            expected.append(dense_attention_reference(qi, k[:ctx_len], v[:ctx_len]))
        torch.testing.assert_close(paged, torch.cat(expected, dim=0))

    def test_sequences_do_not_leak_into_each_other(self):
        """Two sequences with identical queries but different KV must differ."""
        cache = make_cache(num_blocks=32)
        allocator = BlockAllocator(32)
        g = torch.Generator().manual_seed(8)
        t0, t1 = BlockTable(allocator, BS), BlockTable(allocator, BS)
        fill_sequence(cache, 0, t0, 6, g)
        fill_sequence(cache, 0, t1, 6, g)

        q_one = torch.randn(1, 4, 8, generator=g)
        q = torch.cat([q_one, q_one], dim=0)
        out = paged_attention(q, cache, 0, [t0.block_ids, t1.block_ids], [1, 1], [6, 6])
        assert not torch.allclose(out[0], out[1])

    def test_empty_batch(self):
        cache = make_cache()
        out = paged_attention(torch.zeros(0, 4, 8), cache, 0, [], [], [])
        assert out.shape == (0, 4, 8)

    def test_ragged_input_lengths_raise(self):
        cache = make_cache()
        with pytest.raises(ValueError):
            paged_attention(torch.randn(3, 4, 8), cache, 0, [[0]], [3], [3, 3])

    def test_query_length_mismatch_raises(self):
        cache = make_cache()
        with pytest.raises(ValueError):
            paged_attention(torch.randn(3, 4, 8), cache, 0, [[0]], [2], [2])


class TestAgainstTorchSDPA:
    """Cross-check the dense reference itself against PyTorch's SDPA.

    The paged-vs-dense tests would all pass if `attention_scores` were wrong in
    the same way twice, since both paths share it. This anchors the shared math
    to an independent implementation.
    """

    def test_matches_sdpa_prefill(self):
        g = torch.Generator().manual_seed(31)
        q = torch.randn(12, 4, 16, generator=g)
        k = torch.randn(12, 4, 16, generator=g)
        v = torch.randn(12, 4, 16, generator=g)

        ours = dense_attention_reference(q, k, v)
        sdpa = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            is_causal=True,
        )
        torch.testing.assert_close(ours, sdpa.squeeze(0).transpose(0, 1),
                                   rtol=1e-5, atol=1e-5)

    def test_matches_sdpa_decode(self):
        g = torch.Generator().manual_seed(32)
        q = torch.randn(1, 4, 16, generator=g)
        k = torch.randn(9, 4, 16, generator=g)
        v = torch.randn(9, 4, 16, generator=g)

        ours = dense_attention_reference(q, k, v)
        # is_causal with query_len 1 would mask everything but the first key,
        # so the decode case needs an explicit all-true mask.
        sdpa = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            attn_mask=torch.ones(1, 9, dtype=torch.bool),
        )
        torch.testing.assert_close(ours, sdpa.squeeze(0).transpose(0, 1),
                                   rtol=1e-5, atol=1e-5)

    def test_matches_sdpa_with_gqa(self):
        g = torch.Generator().manual_seed(33)
        q = torch.randn(7, 8, 16, generator=g)
        k = torch.randn(7, 2, 16, generator=g)
        v = torch.randn(7, 2, 16, generator=g)

        ours = dense_attention_reference(q, k, v)
        k_exp = k.repeat_interleave(4, dim=1)
        v_exp = v.repeat_interleave(4, dim=1)
        sdpa = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k_exp.transpose(0, 1).unsqueeze(0),
            v_exp.transpose(0, 1).unsqueeze(0),
            is_causal=True,
        )
        torch.testing.assert_close(ours, sdpa.squeeze(0).transpose(0, 1),
                                   rtol=1e-5, atol=1e-5)
