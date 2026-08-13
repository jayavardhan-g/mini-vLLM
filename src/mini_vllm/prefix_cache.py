"""Radix-tree prefix cache over KV blocks.

Two requests that share a 500-token system prompt compute identical KV for
those 500 tokens. Without a cache each pays the full prefill; with one, the
second reuses the first's blocks and prefills only what differs.

The tree is keyed on *blocks*, not individual tokens. Each node owns one
physical block and is identified by that block's exact token contents, so a
path from the root spells out a token prefix:

    root
     +-- (block A tokens) -> node, block 17
          +-- (block B tokens) -> node, block 4      <- request 1 diverges here
          +-- (block B' tokens) -> node, block 23    <- request 2 diverges here

Only *complete* blocks are cached. A partially filled block still accumulates
tokens, so its KV is not final and caching it would hand out contents that are
about to change.

## Why reference counting is not optional

A cached block can be in use by several live sequences at once. If eviction
freed it while any of them still needed it, the pool would hand that block to
another request, whose writes would silently corrupt the first sequences' KV —
producing wrong output with no crash and no obvious symptom. So:

* inserting into the tree takes **one** reference (the tree's own),
* every sequence that reuses a block takes **another**,
* eviction is only ever considered for blocks whose count is exactly 1, meaning
  the tree is the sole holder.

That makes the safety property structural rather than something eviction has to
remember to check.

## Eviction policy

LRU over unreferenced **leaves**. Leaves only, because evicting an interior
node would orphan the path to its children — those blocks would still be
allocated but unreachable, which is a leak. LRU because the shared system
prompt this cache exists to exploit is, by construction, the most frequently
re-touched path in the tree.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .block_allocator import BlockAllocator


@dataclass
class RadixNode:
    """One cached block, and the tree structure around it."""

    token_ids: tuple[int, ...]
    block_id: int | None = None
    parent: "RadixNode | None" = None
    children: dict[tuple[int, ...], "RadixNode"] = field(default_factory=dict)
    last_accessed: float = field(default_factory=time.monotonic)

    @property
    def is_root(self) -> bool:
        return self.parent is None

    @property
    def is_leaf(self) -> bool:
        return not self.children

    def touch(self, now: float | None = None) -> None:
        self.last_accessed = now if now is not None else time.monotonic()


@dataclass
class PrefixMatch:
    """Result of looking a token sequence up in the cache."""

    block_ids: list[int]
    num_tokens: int
    nodes: list[RadixNode]

    @property
    def num_blocks(self) -> int:
        return len(self.block_ids)

    @property
    def is_hit(self) -> bool:
        return bool(self.block_ids)


@dataclass
class PrefixCacheStats:
    """Counters backing the hit-rate number the project has to demonstrate."""

    num_queries: int = 0
    num_hits: int = 0
    total_query_tokens: int = 0
    cached_tokens_reused: int = 0
    num_insertions: int = 0
    num_evictions: int = 0
    num_blocks_cached: int = 0

    @property
    def hit_rate(self) -> float:
        """Fraction of queried prompt tokens served from cache.

        Token-weighted rather than per-request: a request that reuses 500 of
        600 tokens and one that reuses 16 are not the same event, and only the
        token measure tracks the compute actually saved.
        """
        if not self.total_query_tokens:
            return 0.0
        return self.cached_tokens_reused / self.total_query_tokens

    @property
    def request_hit_rate(self) -> float:
        """Fraction of queries that matched at least one block."""
        return self.num_hits / self.num_queries if self.num_queries else 0.0


class RadixPrefixCache:
    """Block-granular prefix cache with reference-counted LRU eviction."""

    def __init__(self, allocator: BlockAllocator, block_size: int) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.allocator = allocator
        self.block_size = block_size
        self.root = RadixNode(token_ids=())
        self.stats = PrefixCacheStats()
        #: Every node holding a block, for eviction scanning.
        self._nodes: dict[int, RadixNode] = {}

    # -- lookup ------------------------------------------------------------

    def _blocks_of(self, token_ids: list[int]) -> list[tuple[int, ...]]:
        """Split into complete blocks; the trailing partial block is dropped."""
        full = len(token_ids) // self.block_size
        return [
            tuple(token_ids[i * self.block_size : (i + 1) * self.block_size])
            for i in range(full)
        ]

    def match(self, token_ids: list[int], record_stats: bool = True) -> PrefixMatch:
        """Find the longest cached prefix of `token_ids`.

        Does **not** take references — call `acquire` for that. Splitting the
        two lets the scheduler ask "how much would this save?" without
        committing, which is what admission control needs.
        """
        if record_stats:
            self.stats.num_queries += 1
            self.stats.total_query_tokens += len(token_ids)

        node = self.root
        block_ids: list[int] = []
        nodes: list[RadixNode] = []
        for chunk in self._blocks_of(token_ids):
            child = node.children.get(chunk)
            if child is None or child.block_id is None:
                break
            node = child
            block_ids.append(child.block_id)
            nodes.append(child)

        if record_stats and block_ids:
            self.stats.num_hits += 1
            self.stats.cached_tokens_reused += len(block_ids) * self.block_size

        return PrefixMatch(
            block_ids=block_ids,
            num_tokens=len(block_ids) * self.block_size,
            nodes=nodes,
        )

    def record_query(self, num_query_tokens: int, match: PrefixMatch) -> None:
        """Count one lookup that the caller actually acted on.

        Kept separate from `match` for the same reason `acquire` is: admission
        control has to ask "how much would this save?" before it knows whether
        the request can run at all. A request deferred for want of blocks would
        otherwise be counted as a fresh query on every iteration it spends
        waiting, diluting the hit rate with re-asks rather than requests.
        """
        self.stats.num_queries += 1
        self.stats.total_query_tokens += num_query_tokens
        if match.is_hit:
            self.stats.num_hits += 1
            self.stats.cached_tokens_reused += match.num_tokens

    def acquire(self, match: PrefixMatch, now: float | None = None) -> list[int]:
        """Take a reference to every block in `match`, and mark it recently used.

        The caller owns these references and must release them when its
        sequence ends, exactly as it would for blocks it allocated itself.
        """
        now = now if now is not None else time.monotonic()
        for node, block_id in zip(match.nodes, match.block_ids):
            self.allocator.incref(block_id)
            node.touch(now)
            # Ancestors are equally hot: reusing a path implies traversing it.
            parent = node.parent
            while parent is not None and not parent.is_root:
                parent.touch(now)
                parent = parent.parent
        return list(match.block_ids)

    # -- insertion ---------------------------------------------------------

    def insert(
        self, token_ids: list[int], block_ids: list[int], now: float | None = None
    ) -> int:
        """Cache the blocks of a finished (or advanced) sequence.

        `block_ids` must be the sequence's physical blocks in logical order.
        Only complete blocks are inserted. Returns how many blocks were newly
        cached; blocks already present are left alone rather than duplicated,
        and the existing entry keeps its identity so other sequences' matches
        stay valid.
        """
        now = now if now is not None else time.monotonic()
        chunks = self._blocks_of(token_ids)
        node = self.root
        newly_cached = 0

        for index, chunk in enumerate(chunks):
            if index >= len(block_ids):
                break
            child = node.children.get(chunk)
            if child is None:
                child = RadixNode(token_ids=chunk, block_id=block_ids[index], parent=node)
                node.children[chunk] = child
                # The tree's own reference: this is what keeps the block alive
                # after the inserting sequence releases it.
                self.allocator.incref(block_ids[index])
                self._nodes[id(child)] = child
                newly_cached += 1
                self.stats.num_insertions += 1
                self.stats.num_blocks_cached += 1
            child.touch(now)
            node = child

        return newly_cached

    # -- eviction ----------------------------------------------------------

    def _evictable_leaves(self) -> list[RadixNode]:
        """Leaves whose block only the tree holds.

        Interior nodes are excluded structurally: freeing one would leave its
        descendants allocated but unreachable from the root.
        """
        return [
            node
            for node in self._nodes.values()
            if node.is_leaf
            and node.block_id is not None
            and self.allocator.ref_count(node.block_id) == 1
        ]

    @property
    def num_evictable_blocks(self) -> int:
        return len(self._evictable_leaves())

    def evict(self, num_blocks: int) -> int:
        """Reclaim up to `num_blocks` cached blocks, least recently used first.

        Returns how many were actually freed, which may be fewer than asked:
        blocks in use by live sequences are never candidates, and that is the
        invariant the whole design exists to guarantee.

        Evicting a leaf can expose its parent as a new leaf, so this re-scans
        between rounds rather than taking a single snapshot.
        """
        if num_blocks <= 0:
            return 0
        freed = 0
        while freed < num_blocks:
            candidates = self._evictable_leaves()
            if not candidates:
                break
            candidates.sort(key=lambda n: n.last_accessed)
            for node in candidates:
                if freed >= num_blocks:
                    break
                self._remove(node)
                freed += 1
        return freed

    def _remove(self, node: RadixNode) -> None:
        """Detach a leaf and drop the tree's reference to its block."""
        if node.parent is not None:
            node.parent.children.pop(node.token_ids, None)
        self._nodes.pop(id(node), None)
        if node.block_id is not None:
            self.allocator.free(node.block_id)
        self.stats.num_evictions += 1
        self.stats.num_blocks_cached -= 1
        node.parent = None

    def clear(self) -> None:
        """Drop the whole cache, releasing every reference the tree holds."""
        for node in list(self._nodes.values()):
            if node.block_id is not None:
                self.allocator.free(node.block_id)
        self._nodes.clear()
        self.root = RadixNode(token_ids=())
        self.stats.num_blocks_cached = 0

    # -- diagnostics -------------------------------------------------------

    def check_invariants(self) -> None:
        """Assert the tree is internally consistent, for tests to call often."""
        seen_blocks = set()
        for node in self._nodes.values():
            if node.block_id is None:
                raise AssertionError("cached node without a block")
            if node.block_id in seen_blocks:
                raise AssertionError(
                    f"block {node.block_id} is cached at two nodes; eviction of "
                    f"one would free memory the other still points at"
                )
            seen_blocks.add(node.block_id)
            if self.allocator.ref_count(node.block_id) < 1:
                raise AssertionError(
                    f"cached block {node.block_id} has ref_count "
                    f"{self.allocator.ref_count(node.block_id)}; the tree's own "
                    f"reference is missing, so it can be handed to another request"
                )
            # Every cached node must be reachable from the root.
            walker, depth = node, 0
            while walker.parent is not None:
                if walker.token_ids not in walker.parent.children:
                    raise AssertionError("node is detached from its parent")
                walker = walker.parent
                depth += 1
                if depth > 10_000:
                    raise AssertionError("cycle in radix tree")
            if walker is not self.root:
                raise AssertionError("node does not descend from the root")

    def __repr__(self) -> str:
        return (
            f"RadixPrefixCache(blocks={self.stats.num_blocks_cached}, "
            f"evictable={self.num_evictable_blocks}, "
            f"hit_rate={self.stats.hit_rate:.1%})"
        )
