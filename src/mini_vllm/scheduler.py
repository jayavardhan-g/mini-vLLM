"""Continuous-batching scheduler.

The baseline runs *static* batches: a batch is formed, and it is not done until
its slowest member is done. A request that finishes in 10 tokens sits idle
holding memory while a 500-token neighbour finishes, and no new request can
start until the whole batch drains.

This scheduler works at the granularity of a single forward pass instead. Every
iteration it re-decides what runs: finished requests leave immediately, new
ones join as soon as blocks are free, and a prefill can ride along in the same
pass as other sequences' decode steps — which the ragged token layout from
Phase 2 makes possible.

What makes this different from a generic OS scheduler, and the thing worth
being able to explain: **admission is coupled to memory layout.** A request is
not runnable because a core is idle; it is runnable because the block pool can
supply the blocks its KV will need. The scheduler asks the allocator that
question directly, every iteration.

Deliberately kept free of torch, like the allocator. Scheduling bugs are policy
bugs, and policy is far easier to test exhaustively when a test does not need a
GPU or model weights.

Policy decisions taken here:

* **Preemption is by recompute.** A victim's blocks are freed and it returns to
  the waiting queue to be prefilled again from scratch. Simpler to make correct
  than swapping to host memory, and it composes with Phase 4: a recomputed
  sequence will often find its prefix still in the cache, so most of the
  "wasted" prefill disappears.
* **Prefills are not chunked.** A prefill runs in one iteration, bounded by a
  per-iteration token budget. One very long prompt can therefore delay decodes
  in that iteration; that shows up as a tail-latency spike in Phase 6.
* **Victims are chosen most-recent-first**, so the oldest requests keep making
  progress and FCFS order is preserved under pressure.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum

from .block_allocator import BlockAllocator, OutOfBlocksError
from .block_table import BlockTable
from .constants import DEFAULT_BLOCK_SIZE
from .prefix_cache import RadixPrefixCache


class RequestTooLargeError(ValueError):
    """A request can never fit in the pool, even running completely alone.

    Raised at submission rather than discovered during scheduling. Without this
    check such a request waits forever: every iteration finds too few blocks,
    nothing can be preempted to help, and the scheduler spins making no
    progress while reporting unfinished work. Failing loudly at the door is the
    difference between a clear error and an apparent hang.
    """


class RequestStatus(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Request:
    """One request, tracked across iterations.

    `num_computed_tokens` is the number of leading tokens whose KV is already
    in the cache. It is what makes preemption-by-recompute simple: dropping the
    KV means setting it back to 0, after which the request naturally re-enters
    as a prefill of everything it has accumulated so far — prompt *and* tokens
    generated before it was preempted. Re-prefilling that whole context and
    sampling from the last position yields exactly the token the request would
    have produced had it never been preempted.
    """

    request_id: str
    prompt_token_ids: list[int]
    max_new_tokens: int
    arrival: float = field(default_factory=time.perf_counter)
    output_token_ids: list[int] = field(default_factory=list)
    status: RequestStatus = RequestStatus.WAITING
    table: BlockTable | None = None
    num_computed_tokens: int = 0
    num_cached_tokens: int = 0
    num_preemptions: int = 0
    first_token_time: float | None = None
    finish_time: float | None = None

    @property
    def all_token_ids(self) -> list[int]:
        """Prompt plus everything generated so far."""
        return self.prompt_token_ids + self.output_token_ids

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def num_uncomputed_tokens(self) -> int:
        """Tokens still needing a forward pass to have their KV written."""
        return self.num_tokens - self.num_computed_tokens

    @property
    def is_prefill(self) -> bool:
        """True when this request needs more than a single token computed."""
        return self.num_uncomputed_tokens > 1

    @property
    def is_finished(self) -> bool:
        return self.status is RequestStatus.FINISHED


@dataclass
class ScheduledRequest:
    """A request selected to run this iteration, with its flattened inputs.

    The scheduler builds these because it owns the block tables; the engine
    just concatenates them into tensors.
    """

    request: Request
    token_ids: list[int]
    positions: list[int]
    slot_mapping: list[int]

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def is_prefill(self) -> bool:
        return len(self.token_ids) > 1


@dataclass
class SchedulerOutput:
    """What to run this iteration."""

    scheduled: list[ScheduledRequest] = field(default_factory=list)
    preempted: list[Request] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.scheduled

    @property
    def num_batched_tokens(self) -> int:
        return sum(s.num_tokens for s in self.scheduled)

    @property
    def num_prefills(self) -> int:
        return sum(1 for s in self.scheduled if s.is_prefill)

    @property
    def num_decodes(self) -> int:
        return sum(1 for s in self.scheduled if not s.is_prefill)


@dataclass
class SchedulerConfig:
    """Limits governing one iteration.

    `watermark` reserves a slice of the pool so a newly admitted request does
    not immediately force a preemption. Admitting right up to the last free
    block causes thrash: the new arrival takes the remaining blocks, the next
    decode step finds none, and something gets preempted straight away.
    """

    max_num_seqs: int = 256
    max_num_batched_tokens: int = 8192
    watermark: float = 0.01

    def __post_init__(self) -> None:
        if self.max_num_seqs <= 0:
            raise ValueError(f"max_num_seqs must be positive, got {self.max_num_seqs}")
        if self.max_num_batched_tokens <= 0:
            raise ValueError(
                f"max_num_batched_tokens must be positive, got {self.max_num_batched_tokens}"
            )
        if not 0 <= self.watermark < 1:
            raise ValueError(f"watermark must be in [0, 1), got {self.watermark}")


@dataclass
class SchedulerStats:
    """Counters for the Phase 6 write-up."""

    num_iterations: int = 0
    num_preemptions: int = 0
    num_finished: int = 0
    total_batched_tokens: int = 0
    total_prefill_tokens: int = 0
    total_decode_tokens: int = 0
    max_running: int = 0
    total_cached_tokens_reused: int = 0
    num_cache_evictions: int = 0


class Scheduler:
    """Decides what runs each iteration, coupled to block availability."""

    def __init__(
        self,
        allocator: BlockAllocator,
        block_size: int = DEFAULT_BLOCK_SIZE,
        config: SchedulerConfig | None = None,
        eos_token_id: int | None = None,
        prefix_cache: "RadixPrefixCache | None" = None,
    ) -> None:
        self.allocator = allocator
        self.block_size = block_size
        self.config = config or SchedulerConfig()
        self.eos_token_id = eos_token_id
        self.prefix_cache = prefix_cache

        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.finished: list[Request] = []
        self.stats = SchedulerStats()

    # -- queue management --------------------------------------------------

    @property
    def watermark_blocks(self) -> int:
        return int(self.config.watermark * self.allocator.num_blocks)

    def max_blocks_needed(self, request: Request) -> int:
        """Blocks the request will need at its longest, prompt plus full output."""
        total = len(request.prompt_token_ids) + request.max_new_tokens
        return (total + self.block_size - 1) // self.block_size

    def add_request(self, request: Request) -> None:
        """Queue a request, rejecting one that could never fit.

        This is the admission control the phase is about: capacity is measured
        in blocks, so whether a request can *ever* run is a question about the
        pool, not about how busy the server is.
        """
        capacity = self.allocator.num_blocks - self.watermark_blocks
        needed = self.max_blocks_needed(request)
        if needed > capacity:
            raise RequestTooLargeError(
                f"request {request.request_id!r} needs up to {needed} blocks "
                f"({len(request.prompt_token_ids)} prompt + {request.max_new_tokens} "
                f"output tokens at block_size {self.block_size}), but only "
                f"{capacity} are usable ({self.allocator.num_blocks} total, "
                f"{self.watermark_blocks} reserved by watermark)"
            )
        request.status = RequestStatus.WAITING
        self.waiting.append(request)

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting or self.running)

    # -- the scheduling step ----------------------------------------------

    def schedule(self) -> SchedulerOutput:
        """Choose this iteration's work.

        Running sequences are served before new admissions: a decode step needs
        at most one block, whereas admitting a new prefill can need hundreds, so
        letting arrivals win would starve sequences that are nearly done.
        """
        output = SchedulerOutput()
        budget = self.config.max_num_batched_tokens

        budget = self._schedule_running(output, budget)
        self._schedule_waiting(output, budget)
        assert not (set(id(r) for r in output.preempted) &
                    set(id(s.request) for s in output.scheduled)), \
            "a request was both preempted and scheduled in one iteration"

        self.stats.num_iterations += 1
        self.stats.total_batched_tokens += output.num_batched_tokens
        self.stats.max_running = max(self.stats.max_running, len(self.running))
        for s in output.scheduled:
            if s.is_prefill:
                self.stats.total_prefill_tokens += s.num_tokens
            else:
                self.stats.total_decode_tokens += s.num_tokens
        return output

    def _schedule_running(self, output: SchedulerOutput, budget: int) -> int:
        """Extend running sequences by one token each, preempting if needed."""
        index = 0
        while index < len(self.running):
            request = self.running[index]
            num_new = request.num_uncomputed_tokens
            if num_new > budget:
                break

            # A decode needs a new block only when crossing a block boundary.
            needed = request.table.blocks_needed_for(num_new)
            if self.allocator.num_free_blocks < needed:
                # Cached blocks are unused by definition; preemption discards
                # work a live request already did. Always prefer the former.
                self._evict_for(needed)
            while self.allocator.num_free_blocks < needed:
                victim = self._pick_victim(protect_index=index)
                if victim is None:
                    # Nothing left to take from: this request must itself yield.
                    self._preempt(request)
                    output.preempted.append(request)
                    break
                self._preempt(victim)
                output.preempted.append(victim)
            else:
                # Loop exited without preempting this request: it can run.
                output.scheduled.append(self._prepare(request))
                budget -= num_new
                index += 1
                continue

            # `request` was preempted; it has been removed from self.running,
            # so index now points at the next request.
        return budget

    def _schedule_waiting(self, output: SchedulerOutput, budget: int) -> None:
        """Admit new requests while blocks and budget allow."""
        preempted_now = {id(r) for r in output.preempted}
        while self.waiting:
            if len(self.running) >= self.config.max_num_seqs:
                break
            request = self.waiting[0]
            # Re-admitting a request preempted moments ago would undo the
            # preemption and thrash. It becomes eligible again next iteration.
            if id(request) in preempted_now:
                break
            num_tokens = request.num_uncomputed_tokens
            if num_tokens > budget:
                break  # FCFS: do not skip ahead to a smaller request

            table = request.table or BlockTable(self.allocator, self.block_size)
            reused = self._reuse_cached_prefix(request, table)
            num_tokens = request.num_uncomputed_tokens
            if num_tokens > budget and reused == 0:
                break

            needed = table.blocks_needed_for(num_tokens)
            if self.allocator.num_free_blocks - needed < self.watermark_blocks:
                # Reclaiming cached blocks is cheaper than preempting a live
                # request, so try it before giving up on this admission.
                self._evict_for(needed)
                if self.allocator.num_free_blocks - needed < self.watermark_blocks:
                    break

            self.waiting.pop(0)
            request.table = table
            request.status = RequestStatus.RUNNING
            self.running.append(request)
            output.scheduled.append(self._prepare(request))
            budget -= num_tokens

    def _reuse_cached_prefix(self, request: Request, table: BlockTable) -> int:
        """Seed `table` from the prefix cache. Returns tokens reused.

        Only applies to a request that has computed nothing yet — a fresh
        arrival, or one that was preempted and had its KV dropped. The last
        token is excluded from the lookup on purpose: a request whose entire
        context is cached would otherwise have nothing left to run, and the
        forward pass needs at least one token to produce logits from.
        """
        if self.prefix_cache is None or request.num_computed_tokens or table.num_blocks:
            return 0
        candidate = request.all_token_ids[:-1]
        if len(candidate) < self.block_size:
            return 0

        match = self.prefix_cache.match(candidate)
        if not match.is_hit:
            return 0

        self.prefix_cache.acquire(match)
        table.adopt_blocks(match.block_ids, match.num_tokens)
        request.num_computed_tokens = match.num_tokens
        request.num_cached_tokens = match.num_tokens
        self.stats.total_cached_tokens_reused += match.num_tokens
        return match.num_tokens

    def _evict_for(self, num_blocks: int) -> int:
        """Reclaim cached blocks to make room. Returns how many were freed."""
        if self.prefix_cache is None:
            return 0
        deficit = num_blocks - (self.allocator.num_free_blocks - self.watermark_blocks)
        if deficit <= 0:
            return 0
        freed = self.prefix_cache.evict(deficit)
        self.stats.num_cache_evictions += freed
        return freed

    def _prepare(self, request: Request) -> ScheduledRequest:
        """Grow the block table and build this iteration's flat inputs."""
        num_new = request.num_uncomputed_tokens
        request.table.append_tokens(num_new)
        start = request.num_computed_tokens
        all_ids = request.all_token_ids
        return ScheduledRequest(
            request=request,
            token_ids=all_ids[start : start + num_new],
            positions=list(range(start, start + num_new)),
            slot_mapping=[
                request.table.slot_index(p) for p in range(start, start + num_new)
            ],
        )

    # -- preemption --------------------------------------------------------

    def _pick_victim(self, protect_index: int) -> Request | None:
        """Most recently admitted running request, so FCFS order survives.

        Returns None when the only candidate is the request being scheduled,
        in which case the caller preempts that request instead.
        """
        if len(self.running) - 1 > protect_index:
            return self.running[-1]
        return None

    def _preempt(self, request: Request) -> None:
        """Drop the request's KV and return it to the queue.

        Recompute rather than swap: its blocks go straight back to the pool and
        `num_computed_tokens` resets, so the request re-enters as a prefill of
        prompt plus whatever it had already generated.
        """
        request.table.free()
        request.num_computed_tokens = 0
        request.status = RequestStatus.WAITING
        request.num_preemptions += 1
        self.running.remove(request)
        self.waiting.insert(0, request)  # keep it ahead of later arrivals
        self.stats.num_preemptions += 1

    # -- post-forward update ----------------------------------------------

    def update(
        self,
        output: SchedulerOutput,
        sampled_token_ids: list[int],
        now: float | None = None,
    ) -> list[Request]:
        """Record the forward pass's results. Returns requests that just finished.

        `sampled_token_ids` must be in the same order as `output.scheduled`.
        """
        if len(sampled_token_ids) != len(output.scheduled):
            raise ValueError(
                f"got {len(sampled_token_ids)} sampled tokens for "
                f"{len(output.scheduled)} scheduled requests"
            )
        now = now if now is not None else time.perf_counter()
        just_finished: list[Request] = []

        for scheduled, token_id in zip(output.scheduled, sampled_token_ids):
            request = scheduled.request
            # Everything handed to the model this iteration now has KV.
            request.num_computed_tokens = request.num_tokens

            if request.first_token_time is None:
                request.first_token_time = now
            request.output_token_ids.append(int(token_id))

            hit_limit = len(request.output_token_ids) >= request.max_new_tokens
            hit_eos = self.eos_token_id is not None and token_id == self.eos_token_id
            if hit_limit or hit_eos:
                self._finish(request, now)
                just_finished.append(request)

        self.stats.num_finished += len(just_finished)
        return just_finished

    def _finish(self, request: Request, now: float) -> None:
        request.status = RequestStatus.FINISHED
        request.finish_time = now
        if request.table is not None:
            # Insert *before* freeing: insertion takes the tree's own reference,
            # so the blocks survive the release below instead of being handed
            # straight back to the pool.
            if self.prefix_cache is not None:
                # Only tokens whose KV was actually written may be cached.
                # `update` sets num_computed_tokens *before* appending the token
                # it just sampled, so at this point exactly one trailing token
                # has no KV in the cache. Publishing the full token list would
                # key a block on a token whose KV slot was never filled, and a
                # later request matching that block would read uninitialised
                # memory as if it were valid KV -- reusing correctly and
                # producing a completely wrong continuation.
                computed = request.num_computed_tokens
                self.prefix_cache.insert(
                    request.all_token_ids[:computed], request.table.block_ids
                )
            request.table.free()  # blocks go back immediately, not at batch end
        if request in self.running:
            self.running.remove(request)
        self.finished.append(request)

    def abort(self, request_id: str) -> bool:
        """Drop a request wherever it sits. Returns True if it was found."""
        for queue in (self.running, self.waiting):
            for request in list(queue):
                if request.request_id == request_id:
                    if request.table is not None:
                        request.table.free()
                    queue.remove(request)
                    request.status = RequestStatus.FINISHED
                    return True
        return False
