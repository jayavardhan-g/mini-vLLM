"""Radix prefix cache: matching, reference counting, and eviction.

The one property that must never break:

    a block referenced by any live sequence is never evicted

Getting this wrong does not crash. The pool hands the block to another request,
whose writes land in memory the first sequence is still attending over, and the
model produces wrong output with no error anywhere. So the tests below attack
it directly rather than only testing the happy path.

No GPU, no model — the cache is pure bookkeeping over the allocator.
"""

from __future__ import annotations

import pytest

from mini_vllm.block_allocator import BlockAllocator
from mini_vllm.block_table import BlockTable
from mini_vllm.prefix_cache import RadixPrefixCache

BS = 4


@pytest.fixture
def allocator() -> BlockAllocator:
    return BlockAllocator(num_blocks=64)


@pytest.fixture
def cache(allocator) -> RadixPrefixCache:
    return RadixPrefixCache(allocator, block_size=BS)


def seq(*values: int) -> list[int]:
    """Token ids, one distinct value per position."""
    return list(values)


def cache_sequence(cache, allocator, tokens: list[int]) -> BlockTable:
    """Allocate blocks for `tokens`, insert into the cache, release the table."""
    table = BlockTable(allocator, BS)
    table.append_tokens(len(tokens))
    cache.insert(tokens, table.block_ids)
    table.free()
    return table


class TestMatching:
    def test_empty_cache_misses(self, cache):
        assert not cache.match(list(range(8))).is_hit

    def test_exact_prefix_hits(self, cache, allocator):
        tokens = list(range(8))  # two full blocks
        cache_sequence(cache, allocator, tokens)
        match = cache.match(tokens)
        assert match.num_blocks == 2
        assert match.num_tokens == 8

    def test_partial_prefix_matches_shared_part(self, cache, allocator):
        cache_sequence(cache, allocator, list(range(12)))
        # Same first two blocks, different third.
        query = list(range(8)) + [99, 98, 97, 96]
        match = cache.match(query)
        assert match.num_blocks == 2
        assert match.num_tokens == 8

    def test_divergence_inside_a_block_stops_the_match(self, cache, allocator):
        """Blocks are atomic: one differing token invalidates the whole block."""
        cache_sequence(cache, allocator, list(range(8)))
        query = list(range(4)) + [4, 5, 6, 999]  # block 2 differs in one token
        assert cache.match(query).num_blocks == 1

    def test_trailing_partial_block_not_matched(self, cache, allocator):
        """Its KV is not final, so sharing it would hand out stale contents."""
        cache_sequence(cache, allocator, list(range(10)))  # 2 full + 2 spare
        match = cache.match(list(range(10)))
        assert match.num_tokens == 8

    def test_shorter_query_than_block_misses(self, cache, allocator):
        cache_sequence(cache, allocator, list(range(8)))
        assert not cache.match([0, 1]).is_hit

    def test_branching_prefixes(self, cache, allocator):
        """Two sequences sharing a head must share blocks and diverge after."""
        shared = list(range(4))
        cache_sequence(cache, allocator, shared + [10, 11, 12, 13])
        cache_sequence(cache, allocator, shared + [20, 21, 22, 23])
        a = cache.match(shared + [10, 11, 12, 13])
        b = cache.match(shared + [20, 21, 22, 23])
        assert a.num_blocks == 2 and b.num_blocks == 2
        assert a.block_ids[0] == b.block_ids[0]   # shared head block
        assert a.block_ids[1] != b.block_ids[1]   # divergent tails


class TestInsertion:
    def test_insert_takes_a_reference(self, cache, allocator):
        """Without the tree's own reference the block dies on release."""
        table = BlockTable(allocator, BS)
        table.append_tokens(8)
        blocks = table.block_ids
        cache.insert(list(range(8)), blocks)
        assert all(allocator.ref_count(b) == 2 for b in blocks)  # table + tree
        table.free()
        assert all(allocator.ref_count(b) == 1 for b in blocks)  # tree only
        cache.check_invariants()

    def test_reinsert_does_not_duplicate(self, cache, allocator):
        tokens = list(range(8))
        cache_sequence(cache, allocator, tokens)
        before = cache.stats.num_blocks_cached
        first = cache.match(tokens).block_ids
        cache_sequence(cache, allocator, tokens)
        assert cache.stats.num_blocks_cached == before
        # Identity is preserved so other sequences' matches stay valid.
        assert cache.match(tokens).block_ids == first
        cache.check_invariants()

    def test_only_full_blocks_inserted(self, cache, allocator):
        table = BlockTable(allocator, BS)
        table.append_tokens(6)
        assert cache.insert(list(range(6)), table.block_ids) == 1

    def test_insert_beyond_supplied_blocks_stops(self, cache, allocator):
        """Four blocks' worth of tokens but only one block: cache just the one."""
        block = allocator.allocate()
        assert cache.insert(list(range(16)), [block]) == 1
        assert cache.stats.num_blocks_cached == 1
        cache.check_invariants()


class TestReferenceCounting:
    """The safety property, attacked directly."""

    def test_acquire_adds_a_reference_per_user(self, cache, allocator):
        tokens = list(range(8))
        cache_sequence(cache, allocator, tokens)
        match = cache.match(tokens)
        cache.acquire(match)
        assert all(allocator.ref_count(b) == 2 for b in match.block_ids)
        cache.acquire(cache.match(tokens))
        assert all(allocator.ref_count(b) == 3 for b in match.block_ids)

    def test_in_use_block_is_never_evicted(self, cache, allocator):
        """The invariant the whole design exists to guarantee."""
        tokens = list(range(8))
        cache_sequence(cache, allocator, tokens)
        match = cache.match(tokens)
        cache.acquire(match)  # a live sequence now holds these

        assert cache.evict(10) == 0, "evicted a block that was still in use"
        for block in match.block_ids:
            assert allocator.ref_count(block) >= 2
        assert cache.match(tokens).num_blocks == 2  # still cached
        cache.check_invariants()

    def test_block_becomes_evictable_after_release(self, cache, allocator):
        tokens = list(range(8))
        cache_sequence(cache, allocator, tokens)
        match = cache.match(tokens)
        cache.acquire(match)
        assert cache.num_evictable_blocks == 0

        for block in match.block_ids:
            allocator.free(block)  # the sequence finishes
        assert cache.num_evictable_blocks > 0
        cache.check_invariants()

    def test_partial_use_protects_only_used_blocks(self, cache, allocator):
        """A sequence sharing part of a path must not pin the whole path."""
        cache_sequence(cache, allocator, list(range(12)))
        # Acquire only the first block's worth.
        head = cache.match(list(range(4)) + [0, 0, 0, 0])
        assert head.num_blocks == 1
        cache.acquire(head)
        # The tail leaf is unreferenced and must be reclaimable.
        assert cache.evict(1) == 1
        cache.check_invariants()


class TestEviction:
    def test_evicts_least_recently_used(self, cache, allocator):
        cache_sequence(cache, allocator, [1, 1, 1, 1])
        cache_sequence(cache, allocator, [2, 2, 2, 2])
        cache_sequence(cache, allocator, [3, 3, 3, 3])
        cache.match([2, 2, 2, 2])  # touch does not update; acquire does
        cache.acquire(cache.match([2, 2, 2, 2]))
        for b in cache.match([2, 2, 2, 2]).block_ids:
            allocator.free(b)

        assert cache.evict(1) == 1
        # The freshly re-acquired path must have survived.
        assert cache.match([2, 2, 2, 2]).is_hit
        cache.check_invariants()

    def test_evicts_leaves_not_interior_nodes(self, cache, allocator):
        """Freeing an interior node would orphan its children — a leak."""
        cache_sequence(cache, allocator, list(range(12)))  # a 3-deep chain
        head = cache.match(list(range(4)) + [0, 0, 0, 0]).block_ids[0]
        cache.evict(1)
        # The head block must still be allocated and reachable.
        assert allocator.ref_count(head) >= 1
        cache.check_invariants()

    def test_repeated_eviction_unwinds_a_chain(self, cache, allocator):
        cache_sequence(cache, allocator, list(range(12)))
        assert cache.evict(3) == 3
        assert cache.stats.num_blocks_cached == 0
        cache.check_invariants()

    def test_evict_returns_what_it_could_free(self, cache, allocator):
        cache_sequence(cache, allocator, list(range(8)))
        assert cache.evict(99) == 2  # only two were cached

    def test_evict_zero_or_negative_is_noop(self, cache, allocator):
        cache_sequence(cache, allocator, list(range(8)))
        assert cache.evict(0) == 0
        assert cache.evict(-5) == 0

    def test_eviction_returns_blocks_to_the_pool(self, cache, allocator):
        free_before = allocator.num_free_blocks
        cache_sequence(cache, allocator, list(range(8)))
        assert allocator.num_free_blocks == free_before - 2
        cache.evict(2)
        assert allocator.num_free_blocks == free_before
        allocator.check_invariants()

    def test_clear_releases_everything(self, cache, allocator):
        free_before = allocator.num_free_blocks
        cache_sequence(cache, allocator, list(range(12)))
        cache.clear()
        assert allocator.num_free_blocks == free_before
        assert not cache.match(list(range(12))).is_hit
        allocator.check_invariants()


class TestStats:
    def test_token_weighted_hit_rate(self, cache, allocator):
        cache_sequence(cache, allocator, list(range(8)))
        cache.match(list(range(8)))          # 8 of 8 reused
        cache.match([50, 51, 52, 53])        # 0 of 4
        assert cache.stats.num_queries == 2
        assert cache.stats.num_hits == 1
        assert cache.stats.cached_tokens_reused == 8
        assert cache.stats.total_query_tokens == 12
        assert cache.stats.hit_rate == pytest.approx(8 / 12)
        assert cache.stats.request_hit_rate == pytest.approx(0.5)

    def test_hit_rate_of_empty_cache(self, cache):
        assert cache.stats.hit_rate == 0.0
        assert cache.stats.request_hit_rate == 0.0

    def test_match_can_skip_stats(self, cache, allocator):
        cache_sequence(cache, allocator, list(range(8)))
        cache.match(list(range(8)), record_stats=False)
        assert cache.stats.num_queries == 0


class TestStress:
    def test_many_sequences_no_leak_no_corruption(self):
        """Random insert/acquire/release/evict, checking invariants throughout."""
        import random

        rng = random.Random(7)
        allocator = BlockAllocator(num_blocks=48)
        cache = RadixPrefixCache(allocator, block_size=BS)
        shared_head = [1, 2, 3, 4]
        held: list[list[int]] = []

        for step in range(400):
            action = rng.random()
            if action < 0.4:
                tokens = shared_head + [rng.randrange(20) for _ in range(BS)]
                match = cache.match(tokens)
                if match.is_hit:
                    cache.acquire(match)
                    held.append(list(match.block_ids))
                table = BlockTable(allocator, BS)
                try:
                    table.append_tokens(len(tokens))
                except Exception:
                    cache.evict(4)
                    continue
                cache.insert(tokens, table.block_ids)
                table.free()
            elif action < 0.7 and held:
                for block in held.pop(rng.randrange(len(held))):
                    allocator.free(block)
            else:
                cache.evict(rng.randint(1, 3))

            cache.check_invariants()
            allocator.check_invariants()

        for blocks in held:
            for block in blocks:
                allocator.free(block)
        cache.clear()
        assert allocator.num_free_blocks == allocator.num_blocks, "blocks leaked"
        allocator.check_invariants()
