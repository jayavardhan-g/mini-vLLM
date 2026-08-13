"""Per-sequence logical -> physical block mapping.

A sequence sees its KV cache as a flat run of token positions 0..n-1. Physically
those tokens live in scattered, non-contiguous blocks drawn from the shared
pool. `BlockTable` is the translation between the two, and it is the direct
analogue of an OS page table: logical position -> (physical block, offset).

    logical tokens   0 1 2 3 | 4 5 6 7 | 8 9
                     block 0   block 1   block 2   (logical)
                        |         |         |
                        v         v         v
    physical blocks    #17       #4        #23     (scattered in the pool)

This scattering is the whole point, and it is what makes the Phase 2/5
attention kernel harder than dense attention: the kernel cannot walk the KV
cache linearly, it has to gather each block through this indirection.

Only the last block of a sequence is ever partially filled, so internal
fragmentation is bounded by `block_size - 1` tokens per sequence regardless of
how long the sequence is — which is the property that makes paging beat the
baseline's pad-to-longest-in-batch approach.
"""

from __future__ import annotations

from .block_allocator import BlockAllocator


class BlockTable:
    """Maps one sequence's logical token positions onto physical blocks."""

    def __init__(self, allocator: BlockAllocator, block_size: int) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self._allocator = allocator
        self._block_size = block_size
        self._block_ids: list[int] = []
        self._num_tokens = 0

    # -- introspection -----------------------------------------------------

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def num_tokens(self) -> int:
        """Logical tokens currently held."""
        return self._num_tokens

    @property
    def num_blocks(self) -> int:
        return len(self._block_ids)

    @property
    def block_ids(self) -> list[int]:
        """Physical block ids in logical order (a copy; callers must not mutate)."""
        return list(self._block_ids)

    @property
    def capacity(self) -> int:
        """Token slots currently allocated, including unused slots in the last block."""
        return len(self._block_ids) * self._block_size

    @property
    def num_wasted_slots(self) -> int:
        """Allocated-but-unused slots: the project's internal fragmentation metric.

        Always < block_size, because only the final block can be partial.
        """
        return self.capacity - self._num_tokens

    # -- growth ------------------------------------------------------------

    def blocks_needed_for(self, num_new_tokens: int) -> int:
        """How many *additional* blocks appending `num_new_tokens` would take.

        The scheduler needs this to decide admission without mutating anything.
        """
        if num_new_tokens < 0:
            raise ValueError(f"num_new_tokens must be non-negative, got {num_new_tokens}")
        total = self._num_tokens + num_new_tokens
        blocks_after = (total + self._block_size - 1) // self._block_size
        return max(0, blocks_after - len(self._block_ids))

    def adopt_blocks(self, block_ids: list[int], num_tokens: int) -> None:
        """Seed an empty table with blocks whose KV is already valid.

        Used by the prefix cache: the caller has already taken a reference to
        each block, so this only records them. The tokens they cover count as
        computed, which is what lets a request skip prefilling a shared prefix.

        Requires a whole number of full blocks, because a partially filled
        block's KV is not final and must not be shared.
        """
        if self._block_ids or self._num_tokens:
            raise ValueError("adopt_blocks requires an empty block table")
        if num_tokens != len(block_ids) * self._block_size:
            raise ValueError(
                f"{len(block_ids)} blocks cover "
                f"{len(block_ids) * self._block_size} tokens, not {num_tokens}"
            )
        self._block_ids = list(block_ids)
        self._num_tokens = num_tokens

    def append_tokens(self, num_new_tokens: int) -> list[int]:
        """Extend the sequence by `num_new_tokens`, allocating blocks as needed.

        Returns the newly allocated block ids (empty when the tokens fit in the
        current last block). Raises `OutOfBlocksError` without changing any
        state if the pool cannot satisfy the request — the caller's sequence is
        left exactly as it was, so a failed append is safe to retry after the
        scheduler frees memory.
        """
        if num_new_tokens < 0:
            raise ValueError(f"num_new_tokens must be non-negative, got {num_new_tokens}")
        if num_new_tokens == 0:
            return []
        needed = self.blocks_needed_for(num_new_tokens)
        # all-or-nothing; raises before we touch _num_tokens
        new_blocks = self._allocator.allocate_many(needed)
        self._block_ids.extend(new_blocks)
        self._num_tokens += num_new_tokens
        return new_blocks

    # -- address translation ----------------------------------------------

    def locate(self, position: int) -> tuple[int, int]:
        """Translate a logical token position to (physical_block_id, offset)."""
        if not 0 <= position < self._num_tokens:
            raise IndexError(
                f"position {position} out of range [0, {self._num_tokens})"
            )
        logical_block, offset = divmod(position, self._block_size)
        return self._block_ids[logical_block], offset

    def slot_index(self, position: int) -> int:
        """Flat physical slot index for a logical position.

        Slots are numbered `block_id * block_size + offset`, which is the
        addressing the Phase 2 gather and the Phase 5 Triton kernel use to
        index the KV cache as one flat array.
        """
        block_id, offset = self.locate(position)
        return block_id * self._block_size + offset

    def slot_mapping(self) -> list[int]:
        """Flat slot index for every logical position, in order.

        This is the per-sequence half of what gets handed to the attention
        kernel so it can find scattered KV without walking memory linearly.
        """
        return [self.slot_index(p) for p in range(self._num_tokens)]

    # -- teardown ----------------------------------------------------------

    def free(self) -> None:
        """Release every block back to the pool. Idempotent.

        Idempotent on purpose: a sequence can be torn down by the scheduler on
        completion and again on server shutdown, and the second call must not
        be a double free.
        """
        if not self._block_ids:
            self._num_tokens = 0
            return
        self._allocator.free_many(self._block_ids)
        self._block_ids = []
        self._num_tokens = 0

    def __len__(self) -> int:
        return self._num_tokens

    def __repr__(self) -> str:
        return (
            f"BlockTable(num_tokens={self._num_tokens}, "
            f"blocks={self._block_ids}, wasted={self.num_wasted_slots})"
        )
