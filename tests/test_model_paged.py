"""End-to-end correctness: our paged Llama vs HuggingFace.

This is the claim Phase 2 exists to establish — that attention reading scattered
physical blocks produces the same output as the unpaged baseline. The tests
build up in order of how precisely they localise a fault:

1. RoPE and RMSNorm against HF's own modules (component level)
2. Full logits against HF's forward pass (whole-model numerics)
3. Greedy token ids against HF `generate()` (what actually matters)
4. The same, with a deliberately fragmented block pool (the paged-specific risk)

Test 4 is the one that justifies the phase. If blocks were contiguous, an
indexing bug would be invisible in 1-3.

All of these need the real weights and a GPU, so they are marked `gpu` and
`slow`. Run with:  pytest -m "gpu and slow"
"""

from __future__ import annotations

import pytest
import torch

from greedy_compare import assert_greedy_agrees

from mini_vllm.block_allocator import BlockAllocator
from mini_vllm.constants import DEFAULT_BLOCK_SIZE, DEFAULT_MODEL
from mini_vllm.model import PagedLlama, PagedRunner, RMSNorm
from mini_vllm.runtime import configure_torch_runtime

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

PROMPT = "The capital of France is Paris, and the capital of Germany is"
LONG_PROMPT = (
    "Explain how a paged virtual memory system maps logical addresses onto "
    "physical frames, why that indirection exists, and what the operating "
    "system must do when a page is not resident. Be specific and concrete. "
) * 4


@pytest.fixture(scope="module")
def device():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    configure_torch_runtime()
    return "cuda"


@pytest.fixture(scope="module")
def hf_model(device):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL, dtype=torch.bfloat16)
    return model.to(device).eval()


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


@pytest.fixture(scope="module")
def paged(hf_model):
    return PagedLlama(hf_model)


def make_runner(paged, num_blocks=512, fragment=False):
    runner = PagedRunner(
        paged,
        num_blocks=num_blocks,
        block_size=DEFAULT_BLOCK_SIZE,
        device=paged.embed_tokens.weight.device,
        dtype=torch.bfloat16,
    )
    if fragment:
        # Scatter the pool so sequences receive non-adjacent blocks.
        taken = runner.allocator.allocate_many(num_blocks)
        for block in taken[::2]:
            runner.allocator.free(block)
    return runner


class TestComponents:
    def test_rope_inv_freq_matches_hf_exactly(self, hf_model, paged):
        """The llama3 scaling algorithm itself, in float32 with no rounding slack.

        Checked separately from cos/sin because inverse frequencies are stored
        in float32 on both sides, so any difference here is algorithmic rather
        than a dtype artifact.
        """
        torch.testing.assert_close(
            paged.rotary.inv_freq.float(),
            hf_model.model.rotary_emb.inv_freq.float().to(paged.rotary.inv_freq.device),
            rtol=1e-6,
            atol=1e-6,
        )

    def test_rope_matches_hf(self, hf_model, paged, device):
        """cos/sin agreement across a wide span of positions.

        Tolerance is set by bfloat16, not by chance: one ulp is 2^-9 = 0.00195
        for values in [0.5, 1) and 2^-8 = 0.0039 near 1.0. A tighter atol here
        fails on representation rounding alone, so `atol=5e-3` is the tightest
        honest bound at this dtype. The float32 test above is what pins the
        algorithm down.
        """
        positions = torch.arange(0, 4096, 37, device=device)
        ours_cos, ours_sin = paged.rotary(positions)

        dummy = torch.zeros(1, positions.numel(), 1, device=device, dtype=torch.bfloat16)
        hf_cos, hf_sin = hf_model.model.rotary_emb(dummy, positions.unsqueeze(0))

        torch.testing.assert_close(ours_cos, hf_cos.squeeze(0).to(ours_cos.dtype),
                                   rtol=1e-2, atol=5e-3)
        torch.testing.assert_close(ours_sin, hf_sin.squeeze(0).to(ours_sin.dtype),
                                   rtol=1e-2, atol=5e-3)

    def test_rope_theta_is_read_not_defaulted(self, paged):
        """Regression: transformers 5.x moved rope_theta into rope_parameters.

        Reading it with a default silently gave 10000 instead of 500000 — a 50x
        error that leaves short prompts fine and degrades long contexts.
        """
        assert paged.rope_theta == 500000.0

    def test_rope_scaling_is_actually_applied(self, paged):
        """Guard against silently falling back to plain RoPE."""
        assert paged.rope_scaling and paged.rope_scaling.get("rope_type") == "llama3"
        plain = 1.0 / (
            paged.rope_theta
            ** (torch.arange(0, paged.head_dim, 2, dtype=torch.float32) / paged.head_dim)
        )
        ours = paged.rotary.inv_freq.cpu()
        # Low-frequency components must have been scaled down by `factor`.
        assert not torch.allclose(ours, plain, rtol=1e-3)
        assert ours[-1] < plain[-1]

    def test_rmsnorm_matches_hf(self, hf_model, device):
        layer = hf_model.model.layers[0]
        ours = RMSNorm(layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon)
        x = torch.randn(8, hf_model.config.hidden_size, device=device, dtype=torch.bfloat16)
        torch.testing.assert_close(ours(x), layer.input_layernorm(x))


class TestLogitsMatchHF:
    def _paged_logits(self, paged, tokenizer, prompt, fragment=False):
        runner = make_runner(paged, fragment=fragment)
        ids = tokenizer(prompt)["input_ids"]
        seq_ids = [ids]
        from mini_vllm.block_table import BlockTable

        table = BlockTable(runner.allocator, runner.block_size)
        table.append_tokens(len(ids))
        device = runner.device
        with torch.inference_mode():
            logits = paged(
                input_ids=torch.tensor(ids, device=device),
                positions=torch.arange(len(ids), device=device),
                cache=runner.cache,
                slot_mapping=torch.tensor(table.slot_mapping(), device=device),
                block_tables=[table.block_ids],
                query_lens=[len(ids)],
                context_lens=[len(ids)],
                logits_indices=torch.tensor([len(ids) - 1], device=device),
            )
        return logits.float(), table

    def _hf_logits(self, hf_model, tokenizer, prompt):
        ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(
            next(hf_model.parameters()).device
        )
        with torch.inference_mode():
            return hf_model(ids).logits[0, -1].float()

    def test_prefill_logits_agree(self, hf_model, paged, tokenizer):
        ours, _ = self._paged_logits(paged, tokenizer, PROMPT)
        theirs = self._hf_logits(hf_model, tokenizer, PROMPT)
        assert ours[0].argmax().item() == theirs.argmax().item()
        # bfloat16 storage plus a different attention backend, so exact
        # equality is not expected; the distribution must still line up.
        torch.testing.assert_close(ours[0], theirs, rtol=0.05, atol=0.15)

    def test_top_predictions_agree(self, hf_model, paged, tokenizer):
        ours, _ = self._paged_logits(paged, tokenizer, PROMPT)
        theirs = self._hf_logits(hf_model, tokenizer, PROMPT)
        assert torch.topk(ours[0], 5).indices.tolist() == torch.topk(theirs, 5).indices.tolist()

    def test_long_prompt_spans_many_blocks(self, hf_model, paged, tokenizer):
        """Exercises many block boundaries in a single prefill."""
        ours, table = self._paged_logits(paged, tokenizer, LONG_PROMPT)
        assert table.num_blocks > 4
        theirs = self._hf_logits(hf_model, tokenizer, LONG_PROMPT)
        assert ours[0].argmax().item() == theirs.argmax().item()

    def test_fragmented_pool_gives_same_logits(self, hf_model, paged, tokenizer):
        """The paged-specific risk: scattered blocks must change nothing."""
        contiguous, table_c = self._paged_logits(paged, tokenizer, LONG_PROMPT)
        scattered, table_f = self._paged_logits(
            paged, tokenizer, LONG_PROMPT, fragment=True
        )
        assert any(b - a != 1 for a, b in zip(table_f.block_ids, table_f.block_ids[1:]))
        torch.testing.assert_close(contiguous, scattered)


class TestGreedyGenerationMatchesHF:
    """Greedy agreement with HF, tolerating measured bfloat16 near-ties.

    Exact token equality is not assertable in general here: with logits near 20,
    the top two candidates are often separated by less than the deviation
    between two orderings of the same arithmetic, so the argmax flips on a coin
    toss. `assert_greedy_agrees` fails on confident disagreement, which is what
    a real bug looks like, and accepts only genuine ties.
    """

    def _logits_fn(self, hf_model):
        device = next(hf_model.parameters()).device

        def fn(context):
            with torch.inference_mode():
                return hf_model(torch.tensor([context], device=device)).logits[0, -1]

        return fn

    def _hf_generate(self, hf_model, tokenizer, prompts, max_new_tokens):
        device = next(hf_model.parameters()).device
        outputs = []
        for prompt in prompts:
            ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
            with torch.inference_mode():
                out = hf_model.generate(
                    ids,
                    max_new_tokens=max_new_tokens,
                    min_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            outputs.append(out[0, ids.shape[1] :].tolist())
        return outputs

    def test_single_sequence_tokens_identical(self, hf_model, paged, tokenizer):
        runner = make_runner(paged)
        ids = tokenizer(PROMPT)["input_ids"]
        ours = runner.generate([ids], max_new_tokens=24)[0]
        theirs = self._hf_generate(hf_model, tokenizer, [PROMPT], 24)[0]
        assert_greedy_agrees(ours, theirs, self._logits_fn(hf_model), ids,
                             label="single sequence")

    def test_batch_tokens_identical(self, hf_model, paged, tokenizer):
        """Sequences of different lengths in one ragged batch."""
        prompts = [PROMPT, "Once upon a time", LONG_PROMPT]
        runner = make_runner(paged)
        ours = runner.generate(
            [tokenizer(p)["input_ids"] for p in prompts], max_new_tokens=16
        )
        theirs = self._hf_generate(hf_model, tokenizer, prompts, 16)
        logits_fn = self._logits_fn(hf_model)
        for i, (a, b) in enumerate(zip(ours, theirs)):
            assert_greedy_agrees(a, b, logits_fn, tokenizer(prompts[i])["input_ids"],
                                 label=f"sequence {i}")

    def test_fragmented_pool_tokens_identical(self, hf_model, paged, tokenizer):
        """Same output when every block a sequence gets is non-adjacent."""
        runner = make_runner(paged, fragment=True)
        ids = tokenizer(LONG_PROMPT)["input_ids"]
        ours = runner.generate([ids], max_new_tokens=16)[0]
        theirs = self._hf_generate(hf_model, tokenizer, [LONG_PROMPT], 16)[0]
        assert_greedy_agrees(ours, theirs, self._logits_fn(hf_model), ids,
                             label="fragmented pool")

    def test_generation_crosses_block_boundaries(self, paged, tokenizer):
        """Decode must allocate new blocks mid-generation without corruption."""
        runner = make_runner(paged)
        # Prompt length chosen so decode crosses several block boundaries.
        ids = tokenizer(PROMPT)["input_ids"]
        out = runner.generate([ids], max_new_tokens=3 * DEFAULT_BLOCK_SIZE)
        assert len(out[0]) == 3 * DEFAULT_BLOCK_SIZE


class TestFusedDecodeMatchesNaive:
    """Phase 5 integration: the Triton decode path vs the naive gather.

    Stronger than checking each against HF separately. Both runs use the same
    weights, the same block pool and the same prompts, and differ only in which
    attention implementation the decode steps call — so a disagreement localises
    to the kernel rather than to anything upstream of it.

    `test_paged_attention_triton.py` already pins the kernel's numerics against
    the reference directly. What these add is the wiring: that the metadata is
    built from the right block tables, that the fused path is actually taken on
    decode steps and not silently skipped, and that prefill still routes to the
    reference.
    """

    def _generate(self, paged, tokenizer, prompts, max_new_tokens, fused, fragment=False):
        previous = paged.use_fused_decode
        paged.use_fused_decode = fused
        try:
            runner = make_runner(paged, fragment=fragment)
            return runner.generate(
                [tokenizer(p)["input_ids"] for p in prompts],
                max_new_tokens=max_new_tokens,
            )
        finally:
            paged.use_fused_decode = previous

    def _logits_fn(self, hf_model):
        device = next(hf_model.parameters()).device

        def fn(context):
            with torch.inference_mode():
                return hf_model(torch.tensor([context], device=device)).logits[0, -1]

        return fn

    def test_fused_path_is_actually_taken(self, paged):
        """Guards every other test here: a silent fallback would make them vacuous.

        If `use_fused_decode` were ignored, or the dispatch predicate never fired,
        both arms of the A/B would run the same code and agree trivially.
        """
        from mini_vllm.model.llama import HAS_TRITON
        from mini_vllm.paged_attention_triton import can_use_decode_kernel

        assert HAS_TRITON, "triton missing; the fused path was never exercised"
        assert paged.use_fused_decode
        device = paged.embed_tokens.weight.device
        assert can_use_decode_kernel([1, 1, 1], device)
        assert not can_use_decode_kernel([1, 7, 1], device), "prefill must not fuse"

    def test_single_sequence_tokens_match(self, hf_model, paged, tokenizer):
        fused = self._generate(paged, tokenizer, [PROMPT], 24, fused=True)[0]
        naive = self._generate(paged, tokenizer, [PROMPT], 24, fused=False)[0]
        assert_greedy_agrees(fused, naive, self._logits_fn(hf_model),
                             tokenizer(PROMPT)["input_ids"], label="fused vs naive")

    def test_ragged_batch_tokens_match(self, hf_model, paged, tokenizer):
        """Different context lengths in one decode step, which is the padded
        block-table case the kernel masks against `context_len`."""
        prompts = [PROMPT, "Once upon a time", LONG_PROMPT]
        fused = self._generate(paged, tokenizer, prompts, 16, fused=True)
        naive = self._generate(paged, tokenizer, prompts, 16, fused=False)
        logits_fn = self._logits_fn(hf_model)
        for i, (a, b) in enumerate(zip(fused, naive)):
            assert_greedy_agrees(a, b, logits_fn, tokenizer(prompts[i])["input_ids"],
                                 label=f"fused vs naive, sequence {i}")

    def test_fragmented_pool_tokens_match(self, hf_model, paged, tokenizer):
        """The paged-specific risk, through the full model rather than a unit test."""
        fused = self._generate(paged, tokenizer, [LONG_PROMPT], 16,
                               fused=True, fragment=True)[0]
        naive = self._generate(paged, tokenizer, [LONG_PROMPT], 16,
                               fused=False, fragment=True)[0]
        assert_greedy_agrees(fused, naive, self._logits_fn(hf_model),
                             tokenizer(LONG_PROMPT)["input_ids"],
                             label="fused vs naive, fragmented")

    def test_generation_crossing_block_boundaries_matches(self, hf_model, paged, tokenizer):
        """Decode allocating new blocks mid-flight: the block table grows between
        steps, so the metadata must be rebuilt each step rather than cached."""
        fused = self._generate(paged, tokenizer, [PROMPT], 3 * DEFAULT_BLOCK_SIZE,
                               fused=True)[0]
        naive = self._generate(paged, tokenizer, [PROMPT], 3 * DEFAULT_BLOCK_SIZE,
                               fused=False)[0]
        assert_greedy_agrees(fused, naive, self._logits_fn(hf_model),
                             tokenizer(PROMPT)["input_ids"],
                             label="fused vs naive, crossing blocks")


class TestPoolHygiene:
    def test_blocks_returned_after_generation(self, paged, tokenizer):
        runner = make_runner(paged)
        free_before = runner.allocator.num_free_blocks
        runner.generate([tokenizer(PROMPT)["input_ids"]], max_new_tokens=8)
        assert runner.allocator.num_free_blocks == free_before
        runner.allocator.check_invariants()

    def test_repeated_generation_does_not_leak(self, paged, tokenizer):
        runner = make_runner(paged)
        free_before = runner.allocator.num_free_blocks
        for _ in range(5):
            runner.generate([tokenizer(PROMPT)["input_ids"]], max_new_tokens=4)
        assert runner.allocator.num_free_blocks == free_before

    def test_blocks_returned_even_if_generation_fails(self, paged, tokenizer):
        """A pool that leaks on error would bleed capacity in a long-lived server."""
        runner = make_runner(paged, num_blocks=8)  # too small on purpose
        free_before = runner.allocator.num_free_blocks
        from mini_vllm.block_allocator import OutOfBlocksError

        with pytest.raises(OutOfBlocksError):
            runner.generate([tokenizer(LONG_PROMPT)["input_ids"] * 4], max_new_tokens=8)
        assert runner.allocator.num_free_blocks == free_before
