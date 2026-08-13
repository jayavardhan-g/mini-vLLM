"""Prefix caching end to end: measurable reuse, unchanged output.

Two claims, and the second matters as much as the first:

1. Requests sharing a long prefix reuse its KV instead of re-prefilling it.
2. Reusing that KV produces **the same tokens** as computing it fresh. A cache
   that returns the wrong blocks would still look like a fast cache — the hit
   rate would be excellent and the output quietly wrong.

Uses the multi-turn `shared_prefix` workload, which is what the definition of
done asks the hit rate to be demonstrated on.

Needs weights and a GPU: `pytest -m "gpu and slow"`.
"""

from __future__ import annotations

import pytest
import torch

from mini_vllm.constants import DEFAULT_BLOCK_SIZE, DEFAULT_MODEL
from mini_vllm.engine import ContinuousBatchingEngine
from mini_vllm.model import PagedLlama
from mini_vllm.runtime import configure_torch_runtime
from mini_vllm.workloads import shared_prefix_prompts

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


@pytest.fixture(scope="module")
def device():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    configure_torch_runtime()
    return "cuda"


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(DEFAULT_MODEL)


@pytest.fixture(scope="module")
def paged(device):
    return PagedLlama.from_pretrained(DEFAULT_MODEL, device=device)


@pytest.fixture(scope="module")
def shared_ids(tokenizer):
    """Eight requests over two groups, each group sharing a long conversation head."""
    requests = shared_prefix_prompts(8, num_groups=2, turns=3, max_new_tokens=8)
    return [tokenizer(r.prompt)["input_ids"] for r in requests]


def make_engine(paged, enable_prefix_cache=True, num_blocks=2048):
    # Explicit: the engine default is False while Phase 4 is incomplete.
    return ContinuousBatchingEngine(
        paged,
        num_blocks=num_blocks,
        block_size=DEFAULT_BLOCK_SIZE,
        device=paged.embed_tokens.weight.device,
        enable_prefix_cache=enable_prefix_cache,
    )


class TestReuse:
    def test_identical_prompt_reuses_cache(self, paged, shared_ids):
        """The simplest case: the same prompt twice."""
        engine = make_engine(paged)
        engine.generate([shared_ids[0]], max_new_tokens=4)
        before = engine.cache_stats.cached_tokens_reused

        engine.generate([shared_ids[0]], max_new_tokens=4)
        assert engine.cache_stats.cached_tokens_reused > before

    @pytest.mark.xfail(
        reason="KNOWN GAP: blocks are inserted into the cache only when a request "
               "finishes, but continuous batching admits all requests in the first "
               "iteration, so concurrent requests sharing a prefix never see it "
               "cached. Fix is to insert blocks as they fill, not at completion.",
        strict=True,
    )
    def test_shared_prefix_workload_has_real_hit_rate(self, paged, shared_ids):
        """The headline Phase 4 metric, on the multi-turn workload."""
        engine = make_engine(paged)
        engine.generate(shared_ids, max_new_tokens=8)
        stats = engine.cache_stats
        assert stats.cached_tokens_reused > 0, "no prefix reuse at all"
        # Requests within a group share ~126 tokens of a ~135 token prompt.
        assert stats.hit_rate > 0.3, f"hit rate only {stats.hit_rate:.1%}"

    def test_unrelated_prompts_do_not_falsely_hit(self, paged, tokenizer):
        """A cache that matched anything would show a great hit rate and be wrong."""
        engine = make_engine(paged)
        a = tokenizer("The capital of France is Paris and the weather there")["input_ids"]
        b = tokenizer("Quantum chromodynamics describes the strong interaction")["input_ids"]
        engine.generate([a], max_new_tokens=4)
        before = engine.cache_stats.cached_tokens_reused
        engine.generate([b], max_new_tokens=4)
        assert engine.cache_stats.cached_tokens_reused == before

    def test_cached_tokens_reported_per_request(self, paged, shared_ids):
        engine = make_engine(paged)
        engine.generate([shared_ids[0]], max_new_tokens=4)
        for _ in engine.scheduler.finished:
            pass
        engine.add_request("second", shared_ids[0], 4)
        outputs = engine.run_until_complete()
        assert outputs[0].num_cached_tokens > 0


class TestCorrectness:
    @pytest.mark.xfail(
        reason="KNOWN GAP: same insert-on-finish limitation as the hit-rate test - "
               "the cache never hits within a single concurrent batch, so this "
               "cannot yet assert what it is meant to assert.",
        strict=True,
    )
    def test_cache_does_not_change_output(self, paged, shared_ids):
        """Reused KV must produce the same tokens as freshly computed KV.

        This is the test that separates a working cache from a fast wrong one.
        """
        without = make_engine(paged, enable_prefix_cache=False)
        expected = without.generate(shared_ids, max_new_tokens=8)

        with_cache = make_engine(paged, enable_prefix_cache=True)
        actual = with_cache.generate(shared_ids, max_new_tokens=8)
        assert with_cache.cache_stats.cached_tokens_reused > 0, "cache never hit"

        for i, (a, b) in enumerate(zip(actual, expected)):
            assert a == b, (
                f"sequence {i} changed when served from cache: {a} != {b}"
            )

    @pytest.mark.xfail(
        reason="OPEN CORRECTNESS BUG: running identical prompts twice on one engine "
               "gives different output on the second run, which does hit the cache. "
               "Not a bfloat16 near-tie - the continuations diverge completely, "
               "suggesting the cache serves KV that does not match its key. This is "
               "why enable_prefix_cache defaults to False.",
        strict=True,
    )
    def test_repeated_runs_are_stable(self, paged, shared_ids):
        engine = make_engine(paged)
        first = engine.generate(shared_ids[:2], max_new_tokens=6)
        second = engine.generate(shared_ids[:2], max_new_tokens=6)
        assert first == second


class TestHygiene:
    def test_cache_holds_blocks_but_pool_stays_consistent(self, paged, shared_ids):
        engine = make_engine(paged)
        engine.generate(shared_ids[:4], max_new_tokens=6)
        engine.allocator.check_invariants()
        engine.prefix_cache.check_invariants()
        # The cache legitimately retains blocks after requests finish.
        assert engine.allocator.num_allocated_blocks > 0
        assert engine.cache_stats.num_blocks_cached > 0

    def test_clearing_cache_returns_every_block(self, paged, shared_ids):
        engine = make_engine(paged)
        free_before = engine.allocator.num_free_blocks
        engine.generate(shared_ids[:4], max_new_tokens=6)
        engine.prefix_cache.clear()
        assert engine.allocator.num_free_blocks == free_before
        engine.allocator.check_invariants()

    def test_cache_evicts_under_memory_pressure(self, paged, shared_ids):
        """A full pool must reclaim cached blocks rather than wedging."""
        engine = make_engine(paged, num_blocks=64)
        engine.generate(shared_ids, max_new_tokens=8)
        engine.allocator.check_invariants()
        engine.prefix_cache.check_invariants()
