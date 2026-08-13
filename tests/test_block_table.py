"""Tests for the per-sequence logical -> physical mapping.

Two properties carry the most weight:

* **Address translation is correct even when blocks are scattered.** A table
  whose physical blocks happen to be contiguous would pass a naive test while
  hiding an indexing bug, so the tests here deliberately force non-contiguous
  layouts.
* **A failed append changes nothing.** The Phase 3 scheduler retries after
  freeing memory, so a half-extended sequence would corrupt state at exactly
  the moment the system is under pressure.
"""

from __future__ import annotations

import pytest

from mini_vllm.block_allocator import BlockAllocator, OutOfBlocksError
from mini_vllm.block_table import BlockTable
from mini_vllm.constants import DEFAULT_BLOCK_SIZE

BS = 4  # small block size keeps boundary cases explicit in these tests


@pytest.fixture
def allocator() -> BlockAllocator:
    return BlockAllocator(num_blocks=16)


@pytest.fixture
def table(allocator) -> BlockTable:
    return BlockTable(allocator, block_size=BS)


class TestConstruction:
    def test_starts_empty(self, table):
        assert table.num_tokens == 0
        assert table.num_blocks == 0
        assert table.capacity == 0
        assert table.num_wasted_slots == 0
        assert len(table) == 0

    @pytest.mark.parametrize("bad", [0, -4])
    def test_rejects_non_positive_block_size(self, allocator, bad):
        with pytest.raises(ValueError):
            BlockTable(allocator, block_size=bad)


class TestGrowth:
    @pytest.mark.parametrize(
        "tokens,expected_blocks",
        [(1, 1), (BS - 1, 1), (BS, 1), (BS + 1, 2), (2 * BS, 2), (2 * BS + 1, 3)],
    )
    def test_block_count_rounds_up(self, table, tokens, expected_blocks):
        table.append_tokens(tokens)
        assert table.num_blocks == expected_blocks
        assert table.num_tokens == tokens

    def test_partial_block_is_reused_before_allocating(self, table):
        table.append_tokens(1)
        assert table.num_blocks == 1
        new = table.append_tokens(BS - 1)  # exactly fills the first block
        assert new == []
        assert table.num_blocks == 1

    def test_incremental_appends_match_bulk(self, allocator):
        """Decode appends one token at a time; must land identically to prefill."""
        one_by_one = BlockTable(allocator, BS)
        for _ in range(10):
            one_by_one.append_tokens(1)
        bulk = BlockTable(BlockAllocator(16), BS)
        bulk.append_tokens(10)
        assert one_by_one.num_blocks == bulk.num_blocks
        assert one_by_one.num_tokens == bulk.num_tokens

    def test_append_zero_is_noop(self, table):
        table.append_tokens(5)
        before = table.block_ids
        assert table.append_tokens(0) == []
        assert table.block_ids == before

    def test_negative_append_raises(self, table):
        with pytest.raises(ValueError):
            table.append_tokens(-1)

    def test_returns_newly_allocated_blocks(self, table):
        assert len(table.append_tokens(BS)) == 1
        assert len(table.append_tokens(2 * BS)) == 2

    def test_blocks_needed_for_does_not_mutate(self, table):
        table.append_tokens(3)
        before = (table.num_tokens, table.num_blocks)
        assert table.blocks_needed_for(1) == 0  # fits in current block
        assert table.blocks_needed_for(2) == 1
        assert (table.num_tokens, table.num_blocks) == before


class TestFragmentation:
    def test_waste_is_zero_on_exact_fit(self, table):
        table.append_tokens(2 * BS)
        assert table.num_wasted_slots == 0

    def test_waste_below_block_size(self, table):
        table.append_tokens(2 * BS + 1)
        assert table.capacity == 3 * BS
        assert table.num_wasted_slots == BS - 1

    @pytest.mark.parametrize("n", range(1, 40))
    def test_waste_always_bounded_by_block_size(self, allocator, n):
        """The property that beats the baseline: waste is O(block), not O(length)."""
        t = BlockTable(allocator, BS)
        t.append_tokens(n)
        assert 0 <= t.num_wasted_slots < BS


class TestAddressTranslation:
    def test_maps_positions_within_first_block(self, table):
        table.append_tokens(BS)
        block = table.block_ids[0]
        for pos in range(BS):
            assert table.locate(pos) == (block, pos)

    def test_maps_across_block_boundary(self, table):
        table.append_tokens(BS + 2)
        b0, b1 = table.block_ids
        assert table.locate(BS - 1) == (b0, BS - 1)
        assert table.locate(BS) == (b1, 0)
        assert table.locate(BS + 1) == (b1, 1)

    def test_translation_correct_with_scattered_blocks(self, allocator):
        """Force a non-contiguous physical layout and re-check every position.

        Contiguous blocks would let an off-by-one in the indirection pass.
        """
        # Fragment the pool: take everything, free alternate blocks.
        everything = allocator.allocate_many(16)
        for b in everything[::2]:
            allocator.free(b)

        table = BlockTable(allocator, BS)
        table.append_tokens(3 * BS)
        blocks = table.block_ids
        assert len(set(blocks)) == 3
        # Not contiguous, so a linear-walk bug cannot hide.
        assert blocks != list(range(blocks[0], blocks[0] + 3))

        for pos in range(3 * BS):
            expected_block = blocks[pos // BS]
            assert table.locate(pos) == (expected_block, pos % BS)

    @pytest.mark.parametrize("bad", [-1, 5, 99])
    def test_out_of_range_position_raises(self, table, bad):
        table.append_tokens(5)
        with pytest.raises(IndexError):
            table.locate(bad)

    def test_locate_on_empty_table_raises(self, table):
        with pytest.raises(IndexError):
            table.locate(0)

    def test_position_at_capacity_but_beyond_tokens_raises(self, table):
        """Slots exist in the last block but hold no token yet."""
        table.append_tokens(BS + 1)
        assert table.capacity == 2 * BS
        with pytest.raises(IndexError):
            table.locate(BS + 1)


class TestSlotMapping:
    def test_slot_index_formula(self, table):
        table.append_tokens(BS + 1)
        for pos in range(BS + 1):
            block, offset = table.locate(pos)
            assert table.slot_index(pos) == block * BS + offset

    def test_slot_mapping_covers_every_token(self, table):
        table.append_tokens(2 * BS + 3)
        mapping = table.slot_mapping()
        assert len(mapping) == 2 * BS + 3
        assert mapping == [table.slot_index(p) for p in range(len(mapping))]

    def test_slots_are_unique(self, allocator):
        """Two logical positions sharing a physical slot would corrupt KV."""
        table = BlockTable(allocator, BS)
        table.append_tokens(4 * BS)
        mapping = table.slot_mapping()
        assert len(set(mapping)) == len(mapping)

    def test_empty_table_has_empty_mapping(self, table):
        assert table.slot_mapping() == []


class TestExhaustion:
    def test_append_beyond_pool_raises(self, allocator):
        table = BlockTable(allocator, BS)
        with pytest.raises(OutOfBlocksError):
            table.append_tokens(17 * BS)  # pool holds 16 blocks

    def test_failed_append_leaves_table_untouched(self, allocator):
        """The scheduler retries after freeing; a half-grown table would corrupt."""
        table = BlockTable(allocator, BS)
        table.append_tokens(2 * BS)
        before_tokens, before_blocks = table.num_tokens, table.block_ids
        free_before = allocator.num_free_blocks

        with pytest.raises(OutOfBlocksError):
            table.append_tokens(100 * BS)

        assert table.num_tokens == before_tokens
        assert table.block_ids == before_blocks
        assert allocator.num_free_blocks == free_before
        allocator.check_invariants()

    def test_retry_succeeds_after_freeing(self, allocator):
        blocker = BlockTable(allocator, BS)
        blocker.append_tokens(16 * BS)  # take the whole pool

        table = BlockTable(allocator, BS)
        with pytest.raises(OutOfBlocksError):
            table.append_tokens(BS)

        blocker.free()
        table.append_tokens(BS)  # now succeeds
        assert table.num_tokens == BS
        allocator.check_invariants()


class TestTeardown:
    def test_free_returns_blocks(self, allocator):
        table = BlockTable(allocator, BS)
        table.append_tokens(3 * BS)
        assert allocator.num_free_blocks == 13
        table.free()
        assert allocator.num_free_blocks == 16
        assert table.num_tokens == 0
        assert table.num_blocks == 0
        allocator.check_invariants()

    def test_free_is_idempotent(self, allocator):
        """Torn down on completion and again on shutdown must not double free."""
        table = BlockTable(allocator, BS)
        table.append_tokens(BS)
        table.free()
        table.free()
        assert allocator.num_free_blocks == 16
        allocator.check_invariants()

    def test_free_on_empty_table(self, table):
        table.free()
        assert table.num_tokens == 0

    def test_reusable_after_free(self, allocator):
        table = BlockTable(allocator, BS)
        table.append_tokens(2 * BS)
        table.free()
        table.append_tokens(BS)
        assert table.num_tokens == BS
        assert table.num_blocks == 1
        allocator.check_invariants()

    def test_many_sequences_share_pool_without_leaking(self, allocator):
        for _ in range(100):
            tables = [BlockTable(allocator, BS) for _ in range(4)]
            for t in tables:
                t.append_tokens(BS)
            for t in tables:
                t.free()
            assert allocator.num_free_blocks == 16
        allocator.check_invariants()


class TestProjectDefaults:
    def test_default_block_size_is_16(self):
        assert DEFAULT_BLOCK_SIZE == 16

    def test_realistic_sequence_fragmentation_beats_baseline(self):
        """Baseline padding waste was 16.8%; paging must do far better."""
        allocator = BlockAllocator(num_blocks=4096)
        lengths = [15, 47, 101, 133, 139, 88, 200, 31]
        tables = []
        for n in lengths:
            t = BlockTable(allocator, DEFAULT_BLOCK_SIZE)
            t.append_tokens(n)
            tables.append(t)
        wasted = sum(t.num_wasted_slots for t in tables)
        capacity = sum(t.capacity for t in tables)
        assert wasted / capacity < 0.10
