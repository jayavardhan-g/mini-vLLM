"""Physical block pool for the paged KV cache.

The allocator owns a fixed pool of equally-sized physical blocks and hands out
integer block ids. It knows nothing about tokens, sequences, or tensors — it is
the moral equivalent of an OS physical-frame allocator, and the mapping from a
sequence's logical positions onto these ids lives in `BlockTable`.

Blocks are reference counted from the outset. Phase 1 never shares a block, so
every count is 0 or 1 here, but the mechanism is what Phase 4's radix-tree
prefix cache needs: when two sequences share a prefix they point at the *same*
physical blocks, and a block must not return to the pool while any sequence
still references it. Retrofitting that later would mean auditing every call
site for use-after-free, which is exactly the bug class that is hardest to find
by testing.

The central invariant, asserted throughout the tests:

    a block is in the free list  <=>  its reference count is 0

Policy that deliberately lives elsewhere: *which* block to evict when the pool
is exhausted (Phase 4), and what to do about it (Phase 3 preemption). This
class only reports that it is out of blocks, by raising.
"""

from __future__ import annotations


class OutOfBlocksError(RuntimeError):
    """Raised when the pool cannot satisfy an allocation.

    Callers are expected to catch this: the Phase 3 scheduler turns it into an
    admission-control decision (defer the request) or a preemption, rather than
    letting it kill the server.
    """


class BlockAllocator:
    """A fixed pool of reference-counted physical blocks."""

    def __init__(self, num_blocks: int) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        self._num_blocks = num_blocks
        self._ref_counts = [0] * num_blocks
        # LIFO: the most recently freed block is reused first, which keeps a
        # working set hot rather than cycling through the whole pool.
        self._free_blocks = list(reversed(range(num_blocks)))

    # -- introspection -----------------------------------------------------

    @property
    def num_blocks(self) -> int:
        """Total blocks in the pool, free or not."""
        return self._num_blocks

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)

    @property
    def num_allocated_blocks(self) -> int:
        return self._num_blocks - len(self._free_blocks)

    def ref_count(self, block_id: int) -> int:
        self._check_id(block_id)
        return self._ref_counts[block_id]

    # -- allocation --------------------------------------------------------

    def allocate(self) -> int:
        """Take one block from the pool with a reference count of 1."""
        if not self._free_blocks:
            raise OutOfBlocksError(
                f"no free blocks ({self._num_blocks} total, all allocated)"
            )
        block_id = self._free_blocks.pop()
        self._ref_counts[block_id] = 1
        return block_id

    def allocate_many(self, count: int) -> list[int]:
        """Take `count` blocks, all or nothing.

        All-or-nothing matters: a partial allocation that then raises would
        leak every block taken before the failure, and the caller — mid-way
        through extending a sequence — has no clean way to know what to undo.
        """
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        if count > len(self._free_blocks):
            raise OutOfBlocksError(
                f"requested {count} blocks, only {len(self._free_blocks)} free "
                f"({self._num_blocks} total)"
            )
        return [self.allocate() for _ in range(count)]

    def incref(self, block_id: int) -> int:
        """Add a reference to an already-allocated block. Returns the new count.

        This is how Phase 4 will attach a second sequence to a shared prefix
        block. Increffing a free block is a bug — it would resurrect a block
        that is simultaneously claimed by the free list.
        """
        self._check_id(block_id)
        if self._ref_counts[block_id] == 0:
            raise ValueError(
                f"block {block_id} is free; cannot add a reference to it"
            )
        self._ref_counts[block_id] += 1
        return self._ref_counts[block_id]

    def free(self, block_id: int) -> int:
        """Drop one reference. Returns the new count; returns to pool at zero."""
        self._check_id(block_id)
        if self._ref_counts[block_id] == 0:
            raise ValueError(f"block {block_id} is already free (double free)")
        self._ref_counts[block_id] -= 1
        if self._ref_counts[block_id] == 0:
            self._free_blocks.append(block_id)
        return self._ref_counts[block_id]

    def free_many(self, block_ids: list[int]) -> None:
        """Drop one reference from each of `block_ids`.

        Validates every id before mutating anything, so a bad id in the middle
        of the list cannot leave the pool half-updated.
        """
        for block_id in block_ids:
            self._check_id(block_id)
            if self._ref_counts[block_id] == 0:
                raise ValueError(f"block {block_id} is already free (double free)")
        for block_id in block_ids:
            self.free(block_id)

    # -- internals ---------------------------------------------------------

    def _check_id(self, block_id: int) -> None:
        if not isinstance(block_id, int) or isinstance(block_id, bool):
            raise TypeError(f"block id must be an int, got {type(block_id).__name__}")
        if not 0 <= block_id < self._num_blocks:
            raise IndexError(
                f"block id {block_id} out of range [0, {self._num_blocks})"
            )

    def check_invariants(self) -> None:
        """Assert the pool is internally consistent.

        Exposed rather than kept private so tests can call it after every step
        of a randomised stress run, which is where allocator bugs actually
        surface.
        """
        free = self._free_blocks
        if len(set(free)) != len(free):
            raise AssertionError("free list contains duplicate block ids")
        for block_id in free:
            if self._ref_counts[block_id] != 0:
                raise AssertionError(
                    f"block {block_id} is in the free list with "
                    f"ref_count={self._ref_counts[block_id]}"
                )
        zero_count = {i for i, rc in enumerate(self._ref_counts) if rc == 0}
        if zero_count != set(free):
            leaked = zero_count - set(free)
            raise AssertionError(
                f"blocks with ref_count 0 are missing from the free list: "
                f"{sorted(leaked)}"
            )
        if any(rc < 0 for rc in self._ref_counts):
            raise AssertionError("negative reference count")

    def __repr__(self) -> str:
        return (
            f"BlockAllocator(num_blocks={self._num_blocks}, "
            f"free={self.num_free_blocks}, allocated={self.num_allocated_blocks})"
        )
