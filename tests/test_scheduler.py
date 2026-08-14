"""Scheduler policy tests.

No GPU, no model: the scheduler is pure policy over the block allocator, which
is exactly why it was kept free of torch. That makes it cheap to test the cases
that matter and hard to test in an end-to-end run — memory exhaustion,
preemption, and starvation under pressure.

The properties worth defending:

* **Admission is coupled to blocks, not to a slot count.** A request runs
  because the pool can supply its KV.
* **Preemption never corrupts or leaks.** A victim's blocks return to the pool,
  and re-running it later reproduces what it would have produced anyway.
* **FCFS survives pressure.** The oldest request must keep progressing;
  preempting it to admit a newcomer would starve it.
"""

from __future__ import annotations

import pytest

from mini_vllm.block_allocator import BlockAllocator
from mini_vllm.scheduler import (
    Request,
    RequestStatus,
    RequestTooLargeError,
    Scheduler,
    SchedulerConfig,
)

BS = 4


def make_scheduler(num_blocks=16, block_size=BS, **config_kwargs) -> Scheduler:
    config = SchedulerConfig(**{"watermark": 0.0, **config_kwargs})
    return Scheduler(BlockAllocator(num_blocks), block_size=block_size, config=config)


def make_request(rid="r0", prompt_len=4, max_new_tokens=4) -> Request:
    return Request(
        request_id=rid,
        prompt_token_ids=list(range(100, 100 + prompt_len)),
        max_new_tokens=max_new_tokens,
    )


def run_iteration(scheduler, token=7):
    """Schedule, then feed back one sampled token per scheduled request."""
    output = scheduler.schedule()
    scheduler.update(output, [token] * len(output.scheduled))
    return output


class TestConfig:
    @pytest.mark.parametrize("kwargs", [
        {"max_num_seqs": 0}, {"max_num_batched_tokens": 0}, {"watermark": 1.0},
        {"watermark": -0.1},
    ])
    def test_rejects_invalid(self, kwargs):
        with pytest.raises(ValueError):
            SchedulerConfig(**kwargs)


class TestAdmission:
    def test_admits_waiting_request(self):
        s = make_scheduler()
        s.add_request(make_request(prompt_len=6))
        out = s.schedule()
        assert len(out.scheduled) == 1
        assert out.scheduled[0].num_tokens == 6
        assert out.scheduled[0].is_prefill
        assert len(s.running) == 1

    def test_prefill_inputs_are_correct(self):
        s = make_scheduler()
        req = make_request(prompt_len=5)
        s.add_request(req)
        scheduled = s.schedule().scheduled[0]
        assert scheduled.token_ids == req.prompt_token_ids
        assert scheduled.positions == [0, 1, 2, 3, 4]
        assert len(scheduled.slot_mapping) == 5
        assert len(set(scheduled.slot_mapping)) == 5

    def test_admission_blocked_by_pool_not_seat_count(self):
        """The defining property: memory decides, not a slot limit."""
        s = make_scheduler(num_blocks=5, max_num_seqs=100)
        s.add_request(make_request("a", prompt_len=BS * 3))  # 3 of 5 blocks
        s.add_request(make_request("b", prompt_len=BS * 3))  # only 2 left
        out = s.schedule()
        assert len(out.scheduled) == 1
        assert len(s.waiting) == 1

    def test_watermark_reserves_headroom(self):
        """Reserved blocks keep an admission from instantly causing preemption.

        The watermark only bites once the pool is partly used: on an empty pool
        anything that passes `add_request` also passes the scheduling check, by
        construction of the same bound.
        """
        s = Scheduler(BlockAllocator(10), block_size=BS,
                      config=SchedulerConfig(watermark=0.2))  # reserves 2
        s.add_request(make_request("a", prompt_len=BS * 4))   # takes 4, leaves 6
        s.add_request(make_request("b", prompt_len=BS * 5))   # would leave 1 < 2
        out = s.schedule()
        assert [sch.request.request_id for sch in out.scheduled] == ["a"]
        assert [r.request_id for r in s.waiting] == ["b"]

    def test_token_budget_limits_batch(self):
        s = make_scheduler(num_blocks=64, max_num_batched_tokens=10)
        s.add_request(make_request("a", prompt_len=8))
        s.add_request(make_request("b", prompt_len=8))
        out = s.schedule()
        assert out.num_batched_tokens <= 10
        assert len(out.scheduled) == 1

    def test_max_num_seqs_limits_concurrency(self):
        s = make_scheduler(num_blocks=64, max_num_seqs=2)
        for i in range(4):
            s.add_request(make_request(str(i), prompt_len=BS))
        assert len(s.schedule().scheduled) == 2

    def test_rejects_request_that_can_never_fit(self):
        """Without this the scheduler spins forever reporting unfinished work.

        Regression: a request needing more blocks than the pool holds was
        accepted, then failed admission every iteration with nothing to preempt
        to help it — an apparent hang rather than an error.
        """
        s = make_scheduler(num_blocks=4)  # 16 token slots at block_size 4
        with pytest.raises(RequestTooLargeError, match="needs up to"):
            s.add_request(make_request("huge", prompt_len=8, max_new_tokens=40))
        assert not s.waiting

    def test_accepts_request_that_exactly_fits(self):
        s = make_scheduler(num_blocks=4)
        s.add_request(make_request("exact", prompt_len=8, max_new_tokens=8))
        assert len(s.waiting) == 1

    def test_watermark_counts_against_capacity(self):
        """Reserved blocks are not usable, so admission must account for them."""
        s = Scheduler(BlockAllocator(10), block_size=BS,
                      config=SchedulerConfig(watermark=0.5))
        with pytest.raises(RequestTooLargeError):
            s.add_request(make_request("big", prompt_len=20, max_new_tokens=4))

    def test_rejects_prompt_larger_than_the_token_budget(self):
        """Prefills are not chunked, so such a prompt can never be scheduled.

        Regression, and the same apparent-hang class as the block check above:
        it was accepted and then waited forever with a completely free pool,
        because `_schedule_waiting` breaks on the budget every iteration and no
        preemption can lower a *prompt's* length.
        """
        s = make_scheduler(num_blocks=64, max_num_batched_tokens=32)
        with pytest.raises(RequestTooLargeError, match="never be scheduled"):
            s.add_request(make_request("wordy", prompt_len=100, max_new_tokens=1))
        assert not s.waiting

    def test_accepts_prompt_that_exactly_fills_the_budget(self):
        """The boundary is a real one: at the limit it still runs in one pass."""
        s = make_scheduler(num_blocks=64, max_num_batched_tokens=32)
        s.add_request(make_request("exact", prompt_len=32, max_new_tokens=1))
        assert len(s.schedule().scheduled) == 1

    def test_fcfs_does_not_skip_ahead(self):
        """A big request at the head must not be leapfrogged by a small one.

        The budget is consumed by an *admitted* request rather than by an
        unschedulable one: a prompt larger than the whole budget is now rejected
        at submission, so it can no longer be used to set this scene.
        """
        s = make_scheduler(num_blocks=64, max_num_batched_tokens=24)
        s.add_request(make_request("first", prompt_len=20))
        s.add_request(make_request("big", prompt_len=20))
        s.add_request(make_request("small", prompt_len=2))
        out = s.schedule()
        assert [sch.request.request_id for sch in out.scheduled] == ["first"]
        assert [r.request_id for r in s.waiting] == ["big", "small"]


class TestDecode:
    def test_second_iteration_is_a_decode(self):
        s = make_scheduler()
        s.add_request(make_request(prompt_len=5, max_new_tokens=4))
        run_iteration(s)
        out = s.schedule()
        assert len(out.scheduled) == 1
        assert not out.scheduled[0].is_prefill
        assert out.scheduled[0].num_tokens == 1
        assert out.num_decodes == 1

    def test_decode_position_continues_sequence(self):
        s = make_scheduler()
        s.add_request(make_request(prompt_len=5, max_new_tokens=4))
        run_iteration(s)
        scheduled = s.schedule().scheduled[0]
        assert scheduled.positions == [5]  # not 0

    def test_decode_allocates_only_at_block_boundary(self):
        s = make_scheduler(num_blocks=16)
        s.add_request(make_request(prompt_len=BS, max_new_tokens=8))
        run_iteration(s)  # prefill fills block 0 exactly
        before = s.allocator.num_free_blocks
        s.schedule()  # first decode must open a new block
        assert s.allocator.num_free_blocks == before - 1

    def test_prefill_and_decode_share_an_iteration(self):
        """Continuous batching's point: no waiting for a batch boundary."""
        s = make_scheduler(num_blocks=64)
        s.add_request(make_request("a", prompt_len=6, max_new_tokens=6))
        run_iteration(s)
        s.add_request(make_request("b", prompt_len=6, max_new_tokens=6))
        out = s.schedule()
        assert out.num_decodes == 1 and out.num_prefills == 1


class TestCompletion:
    def test_finishes_at_max_new_tokens(self):
        s = make_scheduler()
        req = make_request(prompt_len=4, max_new_tokens=3)
        s.add_request(req)
        for _ in range(3):
            run_iteration(s)
        assert req.is_finished
        assert len(req.output_token_ids) == 3
        assert not s.has_unfinished_requests()

    def test_blocks_returned_immediately_on_finish(self):
        """Not at a batch boundary: that is the memory win over static batching."""
        s = make_scheduler()
        free_before = s.allocator.num_free_blocks
        s.add_request(make_request(max_new_tokens=2))
        run_iteration(s)
        assert s.allocator.num_free_blocks < free_before
        run_iteration(s)
        assert s.allocator.num_free_blocks == free_before

    def test_eos_finishes_request(self):
        s = make_scheduler(num_blocks=64)
        s.eos_token_id = 42
        req = make_request(max_new_tokens=100)
        s.add_request(req)
        run_iteration(s, token=42)
        assert req.is_finished
        assert req.output_token_ids == [42]

    def test_short_request_leaves_while_long_one_continues(self):
        s = make_scheduler(num_blocks=64)
        short = make_request("short", prompt_len=4, max_new_tokens=1)
        long = make_request("long", prompt_len=4, max_new_tokens=5)
        s.add_request(short)
        s.add_request(long)
        run_iteration(s)
        assert short.is_finished and not long.is_finished
        assert [r.request_id for r in s.running] == ["long"]

    def test_update_rejects_mismatched_sample_count(self):
        s = make_scheduler()
        s.add_request(make_request())
        out = s.schedule()
        with pytest.raises(ValueError):
            s.update(out, [1, 2, 3])


class TestPreemption:
    def _fill_pool(self, num_blocks=8, max_new_tokens=4):
        """Two requests that together exhaust the pool but each fit alone.

        That is the regime preemption exists for. If either could not fit
        alone, admission control rejects it instead (see TestAdmission), so the
        pool is sized to hold one comfortably and both only just.

        Prompts are a whole number of blocks (16 tokens = 4 blocks each, 8
        total), so after prefill the pool is exactly full and the very next
        decode must cross a block boundary — forcing preemption on iteration
        two rather than after a long warmup.
        """
        s = make_scheduler(num_blocks=num_blocks, max_num_batched_tokens=1000)
        a = make_request("a", prompt_len=BS * 4, max_new_tokens=max_new_tokens)
        b = make_request("b", prompt_len=BS * 4, max_new_tokens=max_new_tokens)
        s.add_request(a)
        s.add_request(b)
        run_iteration(s)
        return s, a, b

    def test_preempts_when_pool_exhausted(self):
        s, a, b = self._fill_pool()
        # Pool is full; the next decode needs a block that does not exist.
        out = s.schedule()
        assert out.preempted, "expected a preemption when the pool is exhausted"

    def test_victim_is_most_recent_so_fcfs_survives(self):
        """Preempting the oldest request would starve it indefinitely."""
        s, a, b = self._fill_pool()
        out = s.schedule()
        assert out.preempted[0].request_id == "b"
        assert any(sch.request.request_id == "a" for sch in out.scheduled)

    def test_preemption_returns_blocks(self):
        s, a, b = self._fill_pool()
        s.schedule()
        s.allocator.check_invariants()
        assert b.table.num_blocks == 0

    def test_preempted_request_requeues_and_resets(self):
        s, a, b = self._fill_pool()
        s.schedule()
        assert b.status is RequestStatus.WAITING
        assert b.num_computed_tokens == 0
        assert b.num_preemptions == 1
        assert b in s.waiting

    def test_preempted_request_keeps_generated_tokens(self):
        """Recompute must re-prefill prompt *and* what was already generated."""
        s, a, b = self._fill_pool()
        generated = list(b.output_token_ids)
        assert generated, "b should have generated at least one token"
        s.schedule()
        assert b.output_token_ids == generated
        # It re-enters needing KV for everything accumulated so far.
        assert b.num_uncomputed_tokens == len(b.prompt_token_ids) + len(generated)

    def test_preempted_request_is_not_readmitted_same_iteration(self):
        s, a, b = self._fill_pool()
        out = s.schedule()
        scheduled_ids = {sch.request.request_id for sch in out.scheduled}
        assert "b" not in scheduled_ids

    def test_preempted_request_eventually_completes(self):
        """The real test: pressure must not lose or corrupt a request.

        Each request tops out at 7 blocks (8 prompt + 20 output at block 4), so
        an 8-block pool holds one but never both — forcing repeated preemption
        while keeping every request individually satisfiable.
        """
        s, a, b = self._fill_pool(max_new_tokens=8)
        for _ in range(400):
            if not s.has_unfinished_requests():
                break
            run_iteration(s)
        assert a.is_finished and b.is_finished
        assert len(a.output_token_ids) == 8
        assert len(b.output_token_ids) == 8
        assert s.stats.num_preemptions > 0
        s.allocator.check_invariants()

    def test_no_block_leak_after_pressure(self):
        s, a, b = self._fill_pool(max_new_tokens=8)
        free_before = s.allocator.num_blocks
        for _ in range(400):
            if not s.has_unfinished_requests():
                break
            run_iteration(s)
        assert s.allocator.num_free_blocks == free_before
        s.allocator.check_invariants()


class TestStress:
    def test_many_requests_all_complete_without_leaks(self):
        s = make_scheduler(num_blocks=24, max_num_seqs=8, max_num_batched_tokens=64)
        requests = [
            make_request(f"r{i}", prompt_len=2 + (i * 5) % 17, max_new_tokens=1 + i % 7)
            for i in range(30)
        ]
        for r in requests:
            s.add_request(r)

        for _ in range(5000):
            if not s.has_unfinished_requests():
                break
            run_iteration(s)

        assert all(r.is_finished for r in requests), "some request never finished"
        for r in requests:
            assert len(r.output_token_ids) == r.max_new_tokens
        assert s.allocator.num_free_blocks == s.allocator.num_blocks
        s.allocator.check_invariants()

    def test_pathologically_small_pool_still_completes(self):
        """Heavy preemption, but progress must still be monotonic."""
        s = make_scheduler(num_blocks=4, max_num_seqs=8, max_num_batched_tokens=64)
        requests = [make_request(f"r{i}", prompt_len=4, max_new_tokens=5)
                    for i in range(4)]
        for r in requests:
            s.add_request(r)
        for _ in range(5000):
            if not s.has_unfinished_requests():
                break
            run_iteration(s)
        assert all(r.is_finished for r in requests)
        assert s.stats.num_preemptions > 0
        s.allocator.check_invariants()

    def test_requests_arriving_mid_flight(self):
        """Continuous batching's other half: joining without a batch boundary."""
        s = make_scheduler(num_blocks=32, max_num_seqs=4)
        arrived = []
        for step in range(60):
            if step % 5 == 0 and len(arrived) < 10:
                r = make_request(f"late{len(arrived)}", prompt_len=4, max_new_tokens=3)
                s.add_request(r)
                arrived.append(r)
            if s.has_unfinished_requests():
                run_iteration(s)
        for _ in range(500):
            if not s.has_unfinished_requests():
                break
            run_iteration(s)
        assert all(r.is_finished for r in arrived)
        s.allocator.check_invariants()


class TestAbort:
    def test_abort_running_frees_blocks(self):
        s = make_scheduler()
        s.add_request(make_request("a"))
        run_iteration(s)
        free_mid = s.allocator.num_free_blocks
        assert s.abort("a") is True
        assert s.allocator.num_free_blocks > free_mid
        assert not s.has_unfinished_requests()

    def test_abort_waiting(self):
        s = make_scheduler()
        s.add_request(make_request("a"))
        assert s.abort("a") is True
        assert not s.waiting

    def test_abort_unknown_returns_false(self):
        assert make_scheduler().abort("nope") is False


class TestStats:
    def test_counts_tokens_by_kind(self):
        s = make_scheduler(num_blocks=64)
        s.add_request(make_request(prompt_len=6, max_new_tokens=3))
        run_iteration(s)
        run_iteration(s)
        assert s.stats.total_prefill_tokens == 6
        assert s.stats.total_decode_tokens == 1
        assert s.stats.num_iterations == 2
