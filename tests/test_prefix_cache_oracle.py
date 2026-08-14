"""Prefix-cache correctness against an exact oracle, with no model and no GPU.

The engine tests in `test_prefix_cache_engine.py` need weights and a card, take
minutes, and answer in bfloat16 — where a wrong answer and a rounding
difference look alike. That is the wrong instrument for a memory-addressing
bug. These tests replace the model with arithmetic that has no tolerance at
all, while driving the *real* scheduler, block table, allocator and radix tree.

Each token's KV is one integer: a hash chain over its entire prefix,

    h(-1) = SEED,   h(p) = mix(h(p-1), token_p)

The "model" gets h(start-1) by reading the paged cache *through the block
table* — which is exactly the read a prefix-cache hit is supposed to make
valid. So if the cache ever hands back blocks that do not match the tokens they
are keyed on, the chain read is wrong, every value after it is wrong, and the
sampled tokens diverge from a plain-Python reference. Exactly, and immediately.

`ChainEngine.step` mirrors `ContinuousBatchingEngine.step`; only the model is
swapped out. What is under test is everything between the scheduler and the
slot mapping, which is where paged-memory bugs actually live.
"""

from __future__ import annotations

import random

import pytest

from mini_vllm.block_allocator import BlockAllocator
from mini_vllm.block_table import BlockTable
from mini_vllm.prefix_cache import RadixPrefixCache
from mini_vllm.scheduler import Request, Scheduler, SchedulerConfig

MOD = (1 << 40) - 87
SEED = 123456789
VOCAB = 512


def mix(prev: int, token: int) -> int:
    return (prev * 1103515245 + token * 12345 + 7) % MOD


def chain(token_ids) -> list[int]:
    """h(0), h(1), ... for a token sequence."""
    out, h = [], SEED
    for token in token_ids:
        h = mix(h, int(token))
        out.append(h)
    return out


def reference(prompt: list[int], max_new: int) -> list[int]:
    """Ground truth: no paging, no cache, no scheduler — just the chain."""
    h = SEED
    for token in prompt:
        h = mix(h, token)
    out = []
    for _ in range(max_new):
        out.append(h % VOCAB)
        h = mix(h, out[-1])
    return out


class ChainEngine:
    """`ContinuousBatchingEngine` with the model replaced by exact arithmetic."""

    def __init__(self, num_blocks, block_size, enable_cache=True, config=None):
        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks)
        self.prefix_cache = (
            RadixPrefixCache(self.allocator, block_size) if enable_cache else None
        )
        self.scheduler = Scheduler(
            self.allocator,
            block_size=block_size,
            config=config,
            prefix_cache=self.prefix_cache,
        )
        self.slots: list[int | None] = [None] * (num_blocks * block_size)

    def read(self, block_ids: list[int], position: int) -> int | None:
        """Logical position -> physical slot, the same translation the kernel does."""
        block = block_ids[position // self.block_size]
        return self.slots[block * self.block_size + position % self.block_size]

    def add(self, request_id: str, prompt: list[int], max_new: int) -> Request:
        request = Request(request_id, list(prompt), max_new)
        self.scheduler.add_request(request)
        return request

    def step(self) -> list[Request]:
        output = self.scheduler.schedule()
        if output.is_empty:
            if self.scheduler.waiting:
                raise AssertionError(
                    "scheduler admitted nothing while requests wait: "
                    f"{[r.request_id for r in self.scheduler.waiting]} queued, "
                    f"{self.allocator.num_free_blocks} blocks free"
                )
            return []

        sampled = []
        for scheduled in output.scheduled:
            request = scheduled.request
            context_len = request.num_tokens
            start = context_len - scheduled.num_tokens
            assert scheduled.positions == list(range(start, context_len)), (
                f"{request.request_id}: positions {scheduled.positions} are not "
                f"the absolute range [{start}, {context_len})"
            )
            blocks = request.table.block_ids
            if start == 0:
                h = SEED
            else:
                h = self.read(blocks, start - 1)
                assert h is not None, (
                    f"{request.request_id}: position {start - 1} was handed to the "
                    f"model as already-computed, but its KV slot was never written"
                )
            for token, slot in zip(scheduled.token_ids, scheduled.slot_mapping):
                h = mix(h, token)
                self.slots[slot] = h
            sampled.append(h % VOCAB)

        finished = self.scheduler.update(output, sampled)
        self.audit()
        return finished

    def audit(self) -> None:
        """Every live sequence's cached KV must match its own token chain.

        Checked after every iteration rather than only at the end: a sequence
        reading a foreign block is wrong the moment it happens, and the step it
        happens on is the useful thing to know.
        """
        for request in self.scheduler.running:
            computed = request.num_computed_tokens
            if not computed or request.table is None:
                continue
            expected = chain(request.all_token_ids[:computed])
            for position in range(computed):
                got = self.read(request.table.block_ids, position)
                assert got == expected[position], (
                    f"{request.request_id}: KV at logical position {position} of "
                    f"{computed} belongs to a different token prefix (block "
                    f"{request.table.block_ids[position // self.block_size]}, "
                    f"offset {position % self.block_size}, "
                    f"cached_tokens={request.num_cached_tokens}, "
                    f"preemptions={request.num_preemptions})"
                )

    def run(self, max_iterations: int = 2000) -> dict[str, list[int]]:
        outputs: dict[str, list[int]] = {}
        iterations = 0
        while self.scheduler.has_unfinished_requests():
            iterations += 1
            assert iterations <= max_iterations, "scheduler made no progress"
            for request in self.step():
                outputs[request.request_id] = list(request.output_token_ids)
        self.allocator.check_invariants()
        if self.prefix_cache is not None:
            self.prefix_cache.check_invariants()
        self.assert_no_stranded_blocks()
        return outputs

    def assert_no_stranded_blocks(self) -> None:
        """Every block is free or held by the tree; nothing is lost in between.

        Once the cache became the default, "no leak" stopped meaning "the pool
        is full again" — the cache legitimately retains blocks after a request
        finishes. A block that is *neither* free nor cached is the real failure:
        allocated, unreachable, never coming back.

        Asserted here so every oracle test and every sweep seed checks it, which
        is what makes it cheap enough to be worth having. The equivalent check
        on the engine needs a GPU and minutes; this one costs nothing.
        """
        cached = self.prefix_cache.stats.num_blocks_cached if self.prefix_cache else 0
        free = self.allocator.num_free_blocks
        total = self.allocator.num_blocks
        assert free + cached == total, (
            f"pool leak: {free} free + {cached} cached != {total} total, "
            f"so {total - free - cached} block(s) are stranded"
        )


class TestAdmissionIsAtomic:
    """A request that fails admission must be left exactly as it was found.

    This is the bug that kept Phase 4 disabled. `_reuse_cached_prefix` took
    block references and set `num_computed_tokens` *before* the watermark check
    that could still refuse the request. A refused request then carried a
    computed-token count its block table did not hold, and its next admission
    built a fresh table whose logical positions addressed entirely different
    blocks.
    """

    def _cache_a_prefix(self, engine, tokens):
        """Put `tokens` in the tree the way a finished request would."""
        blocks = engine.allocator.allocate_many(len(tokens) // engine.block_size)
        engine.prefix_cache.insert(tokens, blocks)
        engine.allocator.free_many(blocks)  # the tree's reference is what remains
        return blocks

    def test_refused_admission_does_not_touch_the_request(self):
        block_size = 4
        engine = ChainEngine(
            num_blocks=8,
            block_size=block_size,
            config=SchedulerConfig(watermark=0.0),
        )
        prefix = list(range(8))
        cached_blocks = self._cache_a_prefix(engine, prefix)

        # Pin most of the pool with a live request, so the pool cannot satisfy
        # the newcomer and eviction cannot close the gap either.
        hog = engine.add("hog", list(range(100, 118)), max_new=8)
        engine.step()
        assert hog.status.value == "running"

        # Matches the cached prefix, but there is nowhere near enough room.
        request = engine.add("blocked", prefix + list(range(50, 56)), max_new=1)
        engine.scheduler.schedule()

        assert request in engine.scheduler.waiting, "expected admission to be refused"
        assert request.num_computed_tokens == 0, (
            "a refused request kept a computed-token count with no block table "
            "behind it; its next admission would address the wrong blocks"
        )
        assert request.num_cached_tokens == 0
        assert request.table is None or request.table.num_blocks == 0
        # Eviction may legitimately have dropped these to 0; what must never
        # happen is a *rise*, which would mean the refused request took a
        # reference it will never release, pinning the block forever.
        for block in cached_blocks:
            assert engine.allocator.ref_count(block) <= 1, (
                f"block {block} is referenced twice after admission was refused: "
                f"the request kept a reference, so the block can never be evicted"
            )
        engine.allocator.check_invariants()
        engine.prefix_cache.check_invariants()

    def test_refused_then_admitted_produces_correct_tokens(self):
        """The consequence the state assertions above are standing in for."""
        block_size = 4
        engine = ChainEngine(
            num_blocks=8,
            block_size=block_size,
            config=SchedulerConfig(watermark=0.0),
        )
        prefix = list(range(8))
        self._cache_a_prefix(engine, prefix)

        engine.add("hog", list(range(100, 118)), max_new=8)
        engine.step()
        blocked_prompt = prefix + list(range(50, 56))
        engine.add("blocked", blocked_prompt, max_new=4)

        outputs = engine.run()
        assert outputs["blocked"] == reference(blocked_prompt, 4)

        # And nothing was stranded on the way: once the tree lets go, the pool
        # must come back whole. A leaked reference would show up here as a
        # block that is neither free nor owned by anyone.
        engine.prefix_cache.clear()
        assert engine.allocator.num_free_blocks == engine.allocator.num_blocks


class TestSchedulerAlwaysProgresses:
    def test_cache_pressure_does_not_wedge_admission(self):
        """Eviction must keep going until the request fits, or stop for good.

        This guards a hazard created by matching the cache *before* committing
        to the admission. Because the match is no longer pinned when eviction
        runs, eviction can reclaim the very prefix the pending request matched,
        which *raises* the blocks it needs — freeing one block can cost it two.
        A single evict-then-recheck pass then gives up, and with nothing running
        to preempt, the scheduler admits nothing while requests wait forever.
        """
        block_size = 4
        engine = ChainEngine(
            num_blocks=16,
            block_size=block_size,
            config=SchedulerConfig(max_num_seqs=2, watermark=0.0),
        )
        shared = [random.Random(0).randrange(VOCAB) for _ in range(24)]
        prompts = {
            f"r{i}": shared + [900 + i, 901 + i, 902 + i] for i in range(5)
        }
        # Two rounds, so the second finds a full cache and a nearly full pool.
        for round_index in range(2):
            for name, prompt in prompts.items():
                engine.add(f"{round_index}-{name}", prompt, max_new=6)
            outputs = engine.run()
            for name, prompt in prompts.items():
                assert outputs[f"{round_index}-{name}"] == reference(prompt, 6)
        assert engine.prefix_cache.stats.cached_tokens_reused > 0, "cache never hit"


class TestBlocksArePublishedWhileRunning:
    """Blocks enter the tree as they fill, not when the request finishes.

    Publishing only at completion made the cache useless for the workload it
    exists for. Continuous batching admits queued requests as fast as blocks
    allow, so a group sharing a prefix is normally all in flight long before the
    first of them finishes — and every one of them prefills the shared prefix
    from scratch. Measured on a shared-prefix workload, the hit rate was exactly
    zero.
    """

    def test_only_full_blocks_are_published(self):
        """A partial block's contents are not final, so its key is a lie.

        Caching one would let a later request match it and read slots that were
        never written — a hit that looks perfect and continues from nothing.
        """
        block_size = 4
        engine = ChainEngine(
            num_blocks=64, block_size=block_size, config=SchedulerConfig(watermark=0.0)
        )
        # max_new well above 1, so this asserts about a request that is still
        # running. Letting it finish would go through `_finish`, which published
        # on completion long before this change and would prove nothing.
        request = engine.add("a", list(range(14)), max_new=5)  # 3 full blocks + 2
        engine.step()
        assert request.status.value == "running"
        assert engine.prefix_cache.stats.num_blocks_cached == 3, (
            "expected the 3 complete blocks and not the partial 4th"
        )

    def test_a_running_requests_prefix_is_reusable(self):
        """The point of the change: the publisher is still live when reuse happens."""
        block_size = 4
        engine = ChainEngine(
            num_blocks=64,
            block_size=block_size,
            # A budget of 16 fits one 14-token prefill, so `b` arrives an
            # iteration after `a` — but while `a` is still generating.
            config=SchedulerConfig(max_num_batched_tokens=16, watermark=0.0),
        )
        shared = list(range(12))
        a_prompt, b_prompt = shared + [90, 91], shared + [92, 93]
        a = engine.add("a", a_prompt, max_new=20)
        b = engine.add("b", b_prompt, max_new=4)

        engine.step()
        assert b.status.value == "waiting", "the token budget should hold `b` back"
        assert engine.prefix_cache.stats.num_blocks_cached == 3

        engine.step()
        assert a.status.value == "running", (
            "the publisher must still be live — reuse from a *finished* request "
            "already worked and is not what this asserts"
        )
        assert b.num_cached_tokens == 12, (
            f"`b` reused {b.num_cached_tokens} tokens of `a`'s 3 published blocks"
        )

        outputs = engine.run()
        assert outputs["a"] == reference(a_prompt, 20)
        assert outputs["b"] == reference(b_prompt, 4)


class TestDuplicatePrefillsAreStaggered:
    """Requests sharing an *uncached* prefix are not admitted in one iteration.

    Publishing mid-flight is necessary but not sufficient. Submit N requests
    with a shared prefix at once into a pool big enough for all of them and
    continuous batching admits every one in the first iteration, before any KV
    exists — so each still prefills the prefix independently and the hit rate is
    still zero. Letting the second point at the first's blocks immediately is
    not an option: they are in the same forward pass, so it would be reading
    slots the other is writing in the same kernel launch. Deferring by one
    iteration is the sound version.
    """

    def test_a_shared_uncached_prefix_admits_one_request_at_a_time(self):
        block_size = 4
        engine = ChainEngine(
            num_blocks=256, block_size=block_size, config=SchedulerConfig(watermark=0.0)
        )
        shared = list(range(20))
        prompts = {f"r{i}": shared + [80 + i, 81 + i] for i in range(4)}
        for name, prompt in prompts.items():
            engine.add(name, prompt, max_new=4)

        engine.step()
        assert len(engine.scheduler.running) == 1, (
            "all four share an uncached prefix; admitting them together makes "
            "each prefill it independently, which is the gap this closes"
        )
        engine.step()
        assert len(engine.scheduler.running) == 4, (
            "the prefix is published now, so the rest should go in together"
        )

        outputs = engine.run()
        for name, prompt in prompts.items():
            assert outputs[name] == reference(prompt, 4), f"{name} diverged"
        assert engine.prefix_cache.stats.num_hits == 3, (
            "the three deferred requests should each have hit the prefix they "
            "were deferred for"
        )

    def test_unrelated_requests_are_still_admitted_together(self):
        """Deferral must key on the shared prefix, not merely on concurrency."""
        engine = ChainEngine(
            num_blocks=256, block_size=4, config=SchedulerConfig(watermark=0.0)
        )
        for i in range(4):
            engine.add(f"r{i}", [100 * i + j for j in range(20)], max_new=4)
        engine.step()
        assert len(engine.scheduler.running) == 4, (
            "these prompts share nothing; holding them back would be pure latency"
        )

    def test_deferral_is_for_one_iteration_only(self):
        """`pending` lives for a single iteration, so nothing can starve.

        A deferred request meets an empty set next time and is admitted whether
        or not the prefix it waited on actually materialised — which matters,
        because the publisher may have been preempted or evicted meanwhile.
        """
        block_size = 4
        engine = ChainEngine(
            num_blocks=256, block_size=block_size, config=SchedulerConfig(watermark=0.0)
        )
        shared = list(range(20))
        engine.add("first", shared + [80, 81], max_new=1)
        engine.add("second", shared + [82, 83], max_new=1)

        engine.step()
        assert len(engine.scheduler.waiting) == 1
        engine.step()
        assert not engine.scheduler.waiting, "the deferred request must go in next"


class TestCacheDoesNotChangeOutput:
    """A cache that returns wrong blocks still looks like a fast cache."""

    @staticmethod
    def _workload(seed, block_size):
        rng = random.Random(seed)
        heads = [
            [rng.randrange(VOCAB) for _ in range(rng.randint(1, 5 * block_size))]
            for _ in range(rng.choice([1, 2, 3]))
        ]
        return [
            heads[i % len(heads)]
            + [rng.randrange(VOCAB) for _ in range(rng.randint(1, 2 * block_size))]
            for i in range(rng.randint(1, 8))
        ]

    @pytest.mark.parametrize("seed", range(60))
    def test_matches_the_uncached_path_exactly(self, seed):
        rng = random.Random(seed * 7919)
        block_size = rng.choice([4, 8, 16])
        num_blocks = rng.choice([16, 32, 64, 256])
        max_new = rng.randint(1, 12)
        rounds = rng.randint(2, 4)
        prompts = self._workload(seed, block_size)

        longest = max(len(p) for p in prompts) + max_new
        if longest > (num_blocks - int(0.01 * num_blocks)) * block_size:
            pytest.skip("request cannot fit the pool even alone; rejected by design")
        config = SchedulerConfig(
            max_num_seqs=rng.choice([1, 2, 8, 256]),
            max_num_batched_tokens=max(longest, rng.choice([16, 64, 8192])),
        )

        engines = {
            enabled: ChainEngine(num_blocks, block_size, enabled, config)
            for enabled in (False, True)
        }
        for round_index in range(rounds):
            results = {}
            for enabled, engine in engines.items():
                for i, prompt in enumerate(prompts):
                    engine.add(f"r{round_index}-{i}", prompt, max_new)
                results[enabled] = engine.run()
            for i, prompt in enumerate(prompts):
                key = f"r{round_index}-{i}"
                expected = reference(prompt, max_new)
                assert results[False][key] == expected, "uncached path is wrong"
                assert results[True][key] == expected, (
                    f"seed {seed} round {round_index} request {i}: the cache "
                    f"changed the output"
                )

    def test_the_sweep_actually_exercises_the_cache(self):
        """A green sweep proves nothing if the cache never ran."""
        block_size = 8
        prompts = self._workload(3, block_size)
        engine = ChainEngine(32, block_size, enable_cache=True)
        for round_index in range(3):
            for i, prompt in enumerate(prompts):
                engine.add(f"r{round_index}-{i}", prompt, 6)
            engine.run()
        stats = engine.prefix_cache.stats
        assert stats.num_hits > 0
        assert stats.cached_tokens_reused > 0
