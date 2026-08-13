"""Tests for the physical block pool.

The invariant every test leans on:

    a block is in the free list  <=>  its reference count is 0

If that breaks, two sequences can end up writing the same KV memory, which
would surface much later as silently wrong model output rather than a crash.
`check_invariants()` is called after mutating operations for that reason.
"""

from __future__ import annotations

import random

import pytest

from mini_vllm.block_allocator import BlockAllocator, OutOfBlocksError


@pytest.fixture
def alloc() -> BlockAllocator:
    return BlockAllocator(num_blocks=8)


class TestConstruction:
    def test_starts_fully_free(self, alloc):
        assert alloc.num_blocks == 8
        assert alloc.num_free_blocks == 8
        assert alloc.num_allocated_blocks == 0
        assert all(alloc.ref_count(i) == 0 for i in range(8))
        alloc.check_invariants()

    @pytest.mark.parametrize("bad", [0, -1])
    def test_rejects_non_positive_pool(self, bad):
        with pytest.raises(ValueError):
            BlockAllocator(bad)


class TestAllocateFree:
    def test_allocate_marks_block_used(self, alloc):
        b = alloc.allocate()
        assert alloc.ref_count(b) == 1
        assert alloc.num_free_blocks == 7
        assert alloc.num_allocated_blocks == 1
        alloc.check_invariants()

    def test_allocations_are_distinct(self, alloc):
        """The core no-double-allocation property."""
        blocks = [alloc.allocate() for _ in range(8)]
        assert len(set(blocks)) == 8
        assert alloc.num_free_blocks == 0
        alloc.check_invariants()

    def test_free_returns_block_to_pool(self, alloc):
        b = alloc.allocate()
        assert alloc.free(b) == 0
        assert alloc.ref_count(b) == 0
        assert alloc.num_free_blocks == 8
        alloc.check_invariants()

    def test_freed_block_can_be_reallocated(self, alloc):
        first = alloc.allocate()
        alloc.free(first)
        assert alloc.allocate() == first  # LIFO reuse
        alloc.check_invariants()

    def test_exhaustion_raises(self, alloc):
        for _ in range(8):
            alloc.allocate()
        with pytest.raises(OutOfBlocksError):
            alloc.allocate()
        alloc.check_invariants()

    def test_double_free_raises(self, alloc):
        b = alloc.allocate()
        alloc.free(b)
        with pytest.raises(ValueError, match="double free"):
            alloc.free(b)
        alloc.check_invariants()

    def test_free_of_never_allocated_block_raises(self, alloc):
        with pytest.raises(ValueError, match="double free"):
            alloc.free(3)

    @pytest.mark.parametrize("bad", [-1, 8, 99])
    def test_out_of_range_id_raises(self, alloc, bad):
        with pytest.raises(IndexError):
            alloc.ref_count(bad)

    def test_non_int_id_raises(self, alloc):
        with pytest.raises(TypeError):
            alloc.ref_count("0")


class TestAllocateMany:
    def test_allocates_requested_count(self, alloc):
        blocks = alloc.allocate_many(3)
        assert len(set(blocks)) == 3
        assert alloc.num_free_blocks == 5
        alloc.check_invariants()

    def test_zero_is_a_noop(self, alloc):
        assert alloc.allocate_many(0) == []
        assert alloc.num_free_blocks == 8

    def test_negative_raises(self, alloc):
        with pytest.raises(ValueError):
            alloc.allocate_many(-1)

    def test_is_all_or_nothing(self, alloc):
        """A partial allocation would leak blocks the caller never learns about."""
        alloc.allocate_many(6)
        with pytest.raises(OutOfBlocksError):
            alloc.allocate_many(3)  # only 2 free
        assert alloc.num_free_blocks == 2  # nothing was taken
        alloc.check_invariants()

    def test_exact_fit_succeeds(self, alloc):
        alloc.allocate_many(8)
        assert alloc.num_free_blocks == 0
        alloc.check_invariants()


class TestRefCounting:
    def test_incref_delays_return_to_pool(self, alloc):
        """A shared block must survive until the last referent releases it."""
        b = alloc.allocate()
        assert alloc.incref(b) == 2
        assert alloc.free(b) == 1
        assert alloc.num_free_blocks == 7  # still held
        assert alloc.free(b) == 0
        assert alloc.num_free_blocks == 8  # now released
        alloc.check_invariants()

    def test_incref_of_free_block_raises(self, alloc):
        """Would resurrect a block that the free list simultaneously owns."""
        with pytest.raises(ValueError, match="free"):
            alloc.incref(0)

    def test_shared_block_is_never_handed_out_twice(self, alloc):
        held = alloc.allocate()
        alloc.incref(held)
        others = alloc.allocate_many(alloc.num_free_blocks)
        assert held not in others
        alloc.check_invariants()

    def test_many_references(self, alloc):
        b = alloc.allocate()
        for _ in range(20):
            alloc.incref(b)
        assert alloc.ref_count(b) == 21
        for _ in range(20):
            alloc.free(b)
        assert alloc.ref_count(b) == 1
        assert alloc.num_free_blocks == 7
        alloc.free(b)
        alloc.check_invariants()


class TestFreeMany:
    def test_frees_all(self, alloc):
        blocks = alloc.allocate_many(4)
        alloc.free_many(blocks)
        assert alloc.num_free_blocks == 8
        alloc.check_invariants()

    def test_validates_before_mutating(self, alloc):
        """A bad id late in the list must not leave the pool half-updated."""
        blocks = alloc.allocate_many(3)
        with pytest.raises(ValueError):
            alloc.free_many(blocks + [7])  # 7 was never allocated
        assert alloc.num_free_blocks == 5  # nothing freed
        assert all(alloc.ref_count(b) == 1 for b in blocks)
        alloc.check_invariants()

    def test_rejects_duplicate_ids_beyond_refcount(self, alloc):
        b = alloc.allocate()
        with pytest.raises(ValueError):
            alloc.free_many([b, b])  # only one reference exists
        alloc.check_invariants()


class TestStress:
    """Randomised allocate/incref/free, asserting no leaks and no corruption."""

    def test_random_operations_preserve_invariants(self):
        rng = random.Random(1234)
        alloc = BlockAllocator(num_blocks=32)
        held: list[int] = []

        for _ in range(5000):
            op = rng.random()
            if op < 0.45:
                try:
                    held.append(alloc.allocate())
                except OutOfBlocksError:
                    assert alloc.num_free_blocks == 0
            elif op < 0.60 and held:
                b = rng.choice(held)
                alloc.incref(b)
                held.append(b)  # one entry per outstanding reference
            elif op < 0.95 and held:
                b = held.pop(rng.randrange(len(held)))
                alloc.free(b)
            else:
                n = rng.randint(0, 5)
                try:
                    held.extend(alloc.allocate_many(n))
                except OutOfBlocksError:
                    assert n > alloc.num_free_blocks
            alloc.check_invariants()
            # Outstanding references must always equal the sum of ref counts.
            assert len(held) == sum(alloc.ref_count(i) for i in range(32))

        for b in held:
            alloc.free(b)
        assert alloc.num_free_blocks == 32, "blocks leaked after releasing everything"
        alloc.check_invariants()

    def test_repeated_full_cycles_do_not_leak(self):
        """Exhaust and drain the pool many times; free count must return to full."""
        alloc = BlockAllocator(num_blocks=16)
        for _ in range(200):
            blocks = alloc.allocate_many(16)
            assert alloc.num_free_blocks == 0
            alloc.free_many(blocks)
            assert alloc.num_free_blocks == 16
        alloc.check_invariants()
