"""End-to-end continuous batching.

Phase 3 changes *when* work runs, never *what* it computes. So the tests here
are equality tests against a known-good reference rather than performance
checks, and the load-bearing one is
`test_preemption_does_not_change_output`: a request preempted mid-generation
has its KV thrown away and is re-prefilled from scratch, and it must still emit
exactly the tokens it would have produced untouched. If recompute-preemption
were subtly wrong — dropping generated tokens, restarting from the prompt,
misplacing positions — that is the test that catches it.

Needs weights and a GPU: `pytest -m "gpu and slow"`.
"""

from __future__ import annotations

import pytest
import torch

from greedy_compare import assert_greedy_agrees

from mini_vllm.constants import DEFAULT_BLOCK_SIZE, DEFAULT_MODEL
from mini_vllm.engine import ContinuousBatchingEngine
from mini_vllm.model import PagedLlama, PagedRunner
from mini_vllm.runtime import configure_torch_runtime
from mini_vllm.scheduler import SchedulerConfig

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

PROMPTS = [
    "The capital of France is Paris, and the capital of Germany is",
    "Once upon a time",
    "A paged memory system maps logical addresses onto physical frames because",
    "List three reasons why",
]


@pytest.fixture(scope="module")
def device():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    configure_torch_runtime()
    return "cuda"


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


@pytest.fixture(scope="module")
def paged(device):
    return PagedLlama.from_pretrained(DEFAULT_MODEL, device=device)


@pytest.fixture(scope="module")
def prompt_ids(tokenizer):
    return [tokenizer(p)["input_ids"] for p in PROMPTS]


def paged_logits_fn(paged):
    """Next-token logits from our own paged model, for an arbitrary context.

    Used as the arbiter when two of our runs disagree: it answers "how close
    was that call?" so a near-tie can be told apart from a real divergence.
    """
    from mini_vllm.block_table import BlockTable

    device = paged.embed_tokens.weight.device

    def fn(context: list[int]):
        engine = make_engine(paged, num_blocks=512)
        table = BlockTable(engine.allocator, DEFAULT_BLOCK_SIZE)
        table.append_tokens(len(context))
        with torch.inference_mode():
            return paged(
                input_ids=torch.tensor(context, device=device),
                positions=torch.arange(len(context), device=device),
                cache=engine.cache,
                slot_mapping=torch.tensor(table.slot_mapping(), device=device),
                block_tables=[table.block_ids],
                query_lens=[len(context)],
                context_lens=[len(context)],
                logits_indices=torch.tensor([len(context) - 1], device=device),
            )[0]

    return fn


def make_engine(paged, num_blocks=1024, **config_kwargs):
    return ContinuousBatchingEngine(
        paged,
        num_blocks=num_blocks,
        block_size=DEFAULT_BLOCK_SIZE,
        device=paged.embed_tokens.weight.device,
        scheduler_config=SchedulerConfig(**config_kwargs) if config_kwargs else None,
    )


class TestMatchesStaticBatching:
    def test_single_request(self, paged, prompt_ids):
        engine = make_engine(paged)
        runner = PagedRunner(paged, num_blocks=1024,
                             device=paged.embed_tokens.weight.device)
        ours = engine.generate([prompt_ids[0]], max_new_tokens=16)
        reference = runner.generate([prompt_ids[0]], max_new_tokens=16)
        assert ours == reference

    def test_batch_matches_static_runner(self, paged, prompt_ids):
        """Continuous batching must not perturb any sequence's output."""
        engine = make_engine(paged)
        runner = PagedRunner(paged, num_blocks=1024,
                             device=paged.embed_tokens.weight.device)
        ours = engine.generate(prompt_ids, max_new_tokens=16)
        reference = runner.generate(prompt_ids, max_new_tokens=16)
        for i, (a, b) in enumerate(zip(ours, reference)):
            assert a == b, f"sequence {i} diverged"

    def test_matches_hf_greedy(self, paged, tokenizer, prompt_ids):
        """Greedy agreement with HF, tolerating genuine bfloat16 near-ties.

        Exact equality is not assertable in general: with logits around 20 and
        bfloat16 arithmetic, the top two candidates are often closer together
        than the deviation between two orderings of the same computation, so
        the argmax can flip on which is itself a coin toss. `assert_greedy_agrees`
        fails on confident disagreement and accepts only measured near-ties.
        """
        engine = make_engine(paged)
        ours = engine.generate(prompt_ids[:2], max_new_tokens=12)
        device = paged.embed_tokens.weight.device

        def hf_logits(context: list[int]):
            with torch.inference_mode():
                return paged.hf(torch.tensor([context], device=device)).logits[0, -1]

        for i, (prompt, got) in enumerate(zip(PROMPTS[:2], ours)):
            ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
            with torch.inference_mode():
                out = paged.hf.generate(
                    ids, max_new_tokens=12, min_new_tokens=12, do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            assert_greedy_agrees(
                got,
                out[0, ids.shape[1]:].tolist(),
                hf_logits,
                ids[0].tolist(),
                label=f"prompt {i}",
            )


class TestPreemption:
    def test_preemption_actually_happens(self, paged, prompt_ids):
        """Guard the tests below: a pool too large would exercise nothing."""
        engine = make_engine(paged, num_blocks=6, max_num_batched_tokens=4096)
        engine.generate(prompt_ids, max_new_tokens=24)
        assert engine.stats.num_preemptions > 0, "pool was not small enough to preempt"

    def test_preemption_does_not_change_output(self, paged, prompt_ids):
        """The core Phase 3 correctness claim.

        Recompute-preemption discards a request's KV and re-prefills prompt
        plus everything generated so far. Sampling from the last position of
        that re-prefill must reproduce the same next token.

        Compared tie-aware rather than by exact equality, and for a concrete
        reason: preemption *changes the accumulation order*. An untouched
        request builds its KV one decode step at a time, while a preempted one
        rebuilds the same KV in a single bulk prefill. Those are arithmetically
        equivalent but not bitwise identical in bfloat16, so a genuine near-tie
        can resolve either way. What must never happen is the output changing
        where the model was confident — that would mean recompute lost or
        misplaced state.
        """
        roomy = make_engine(paged, num_blocks=1024)
        expected = roomy.generate(prompt_ids, max_new_tokens=24)
        assert roomy.stats.num_preemptions == 0

        cramped = make_engine(paged, num_blocks=6, max_num_batched_tokens=4096)
        actual = cramped.generate(prompt_ids, max_new_tokens=24)
        assert cramped.stats.num_preemptions > 0

        logits_fn = paged_logits_fn(paged)
        for i, (a, b) in enumerate(zip(actual, expected)):
            assert_greedy_agrees(
                a, b, logits_fn, prompt_ids[i],
                label=f"sequence {i} under {cramped.stats.num_preemptions} preemptions",
            )

    def test_severe_pressure_still_completes(self, paged, prompt_ids):
        engine = make_engine(paged, num_blocks=4, max_num_batched_tokens=4096)
        outputs = engine.generate(prompt_ids, max_new_tokens=16)
        assert all(len(o) == 16 for o in outputs)
        engine.allocator.check_invariants()


def assert_pool_fully_recoverable(engine, total):
    """No block is stranded: each is either free or held by the prefix cache.

    "No leak" stopped meaning "the pool is full again" when the cache became
    the default. The cache *retains* blocks after a request finishes — that is
    the entire point of it, and those blocks are not lost: the tree holds one
    reference and hands them to the next request that shares the prefix.

    So the invariant is checked in two parts, which together are strictly
    stronger than the old equality:

    * every block is accounted for as free-or-cached, so a block that is
      neither — allocated, unreachable, never coming back — still fails;
    * clearing the cache returns every one of them, so the tree cannot be
      quietly holding a reference it will never release.
    """
    cached = engine.cache_stats.num_blocks_cached if engine.cache_stats else 0
    free = engine.allocator.num_free_blocks
    assert free + cached == total, (
        f"{free} free + {cached} cached != {total} total: "
        f"{total - free - cached} block(s) stranded"
    )
    if engine.prefix_cache is not None:
        engine.prefix_cache.check_invariants()
        engine.prefix_cache.clear()
        assert engine.allocator.num_free_blocks == total, (
            "the cache did not release every block it held"
        )
    engine.allocator.check_invariants()


class TestPoolHygiene:
    def test_no_leak_after_completion(self, paged, prompt_ids):
        engine = make_engine(paged, num_blocks=256)
        engine.generate(prompt_ids, max_new_tokens=8)
        assert_pool_fully_recoverable(engine, 256)

    def test_no_leak_under_preemption(self, paged, prompt_ids):
        engine = make_engine(paged, num_blocks=6, max_num_batched_tokens=4096)
        engine.generate(prompt_ids, max_new_tokens=20)
        assert engine.stats.num_preemptions > 0
        assert_pool_fully_recoverable(engine, 6)


class TestArrivalsMidFlight:
    def test_request_joins_without_batch_boundary(self, paged, prompt_ids):
        """Static batching cannot do this: arrivals wait for the batch to drain."""
        engine = make_engine(paged, num_blocks=512)
        engine.add_request("first", prompt_ids[0], max_new_tokens=20)
        for _ in range(5):
            engine.step()
        assert len(engine.scheduler.running) == 1

        engine.add_request("late", prompt_ids[1], max_new_tokens=6)
        output = engine.scheduler.schedule()
        ids = {s.request.request_id for s in output.scheduled}
        assert ids == {"first", "late"}
        # One prefill and one decode sharing a single forward pass.
        assert output.num_prefills == 1 and output.num_decodes == 1

    def test_finished_request_frees_blocks_immediately(self, paged, prompt_ids):
        """Not at a batch boundary: the memory win over static batching.

        'short' gets 3 output tokens rather than 1: a request with
        max_new_tokens=1 finishes inside the very same iteration that prefills
        it, so there would be no "after prefill, before finish" state to
        observe.
        """
        engine = make_engine(paged, num_blocks=512)
        engine.add_request("short", prompt_ids[1], max_new_tokens=3)
        engine.add_request("long", prompt_ids[0], max_new_tokens=30)
        engine.step()  # prefills both
        used_after_prefill = engine.allocator.num_allocated_blocks
        assert len(engine.scheduler.running) == 2

        while len(engine.scheduler.running) == 2:
            engine.step()
        assert engine.allocator.num_allocated_blocks < used_after_prefill
        assert len(engine.scheduler.running) == 1


class TestStats:
    def test_reports_token_accounting(self, paged, prompt_ids):
        engine = make_engine(paged, num_blocks=512)
        engine.generate(prompt_ids, max_new_tokens=8)
        stats = engine.stats
        assert stats.num_finished == len(prompt_ids)
        assert stats.total_prefill_tokens == sum(len(p) for p in prompt_ids)
        # 8 tokens each, of which the first came from the prefill iteration.
        assert stats.total_decode_tokens == len(prompt_ids) * 7
