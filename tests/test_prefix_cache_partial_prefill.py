"""The forward-pass shape that only prefix caching produces.

Every earlier phase hands the model one of two shapes: a prefill starting at
position 0, or a decode of a single token. A prefix-cache hit creates a third —
a *multi-token* prefill starting partway in, with the tokens before it supplied
by blocks some other request computed:

    context_len = 70,  query_len = 6,  first query position = 64

That combination is where a causal mask built from the query index instead of
the absolute position goes wrong, where RoPE gets the wrong offsets, and where
the gather can come up a block short. None of it is reachable without the
cache, so nothing before Phase 4 exercised it.

Runs on CPU against a tiny randomly-initialised Llama in float32. No weights,
no GPU: the point is the addressing, not the model, and float32 removes the
bfloat16 near-tie ambiguity that makes the real-weights tests answer "maybe".
"""

from __future__ import annotations

import pytest
import torch

from mini_vllm.engine import ContinuousBatchingEngine
from mini_vllm.model.llama import PagedLlama

pytestmark = pytest.mark.slow

BLOCK_SIZE = 16


@pytest.fixture(scope="module")
def tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,  # GQA, like the real model
        max_position_embeddings=512,
        rope_theta=500000.0,
    )
    return PagedLlama(LlamaForCausalLM(config).to(torch.float32).eval())


class RecordingModel:
    """Wraps the model to record the (query_len, context_len) shapes it sees."""

    def __init__(self, inner):
        self.inner = inner
        self.config = inner.config
        self.shapes: list[tuple[int, int]] = []

    def __call__(self, *args, query_lens, context_lens, **kwargs):
        self.shapes.extend(zip(query_lens, context_lens))
        return self.inner(*args, query_lens=query_lens, context_lens=context_lens, **kwargs)

    @property
    def partial_prefills(self):
        """Passes with several new tokens on top of an existing context."""
        return [(q, c) for q, c in self.shapes if q > 1 and c > q]


def make_engine(model, enable_prefix_cache, num_blocks=256):
    return ContinuousBatchingEngine(
        model,
        num_blocks=num_blocks,
        block_size=BLOCK_SIZE,
        device="cpu",
        dtype=torch.float32,
        enable_prefix_cache=enable_prefix_cache,
    )


def prompts():
    """Two prompts sharing 64 tokens — four whole blocks — then diverging.

    70 tokens, so a hit on the first four blocks leaves six tokens to prefill:
    enough that the resulting pass is a real multi-token prefill rather than
    something decode-shaped.
    """
    generator = torch.Generator().manual_seed(7)
    shared = torch.randint(10, 250, (64,), generator=generator).tolist()
    return [shared + [11, 12, 13, 14, 15, 16], shared + [21, 22, 23, 24, 25, 26]]


def test_partial_prefill_matches_the_uncached_path(tiny_model):
    """A reused prefix must give the same tokens as computing it from scratch."""
    ids = prompts()

    uncached = make_engine(tiny_model, enable_prefix_cache=False)
    expected = uncached.generate([list(p) for p in ids], max_new_tokens=6)

    recorder = RecordingModel(tiny_model)
    cached = make_engine(recorder, enable_prefix_cache=True)
    # First pass populates the cache; the second is the one that reuses it.
    first = cached.generate([list(p) for p in ids], max_new_tokens=6)
    reused_after_first = cached.cache_stats.cached_tokens_reused
    recorder.shapes.clear()
    second = cached.generate([list(p) for p in ids], max_new_tokens=6)

    assert cached.cache_stats.cached_tokens_reused > reused_after_first, (
        "the second run did not hit the cache, so this asserts nothing"
    )
    assert recorder.partial_prefills, (
        "no multi-token partial prefill occurred; the path this test exists "
        f"for was never taken (shapes seen: {sorted(set(recorder.shapes))})"
    )
    assert first == expected, "prefix caching changed the first run's output"
    assert second == expected, "reusing cached KV changed the output"


def test_reuse_leaves_a_genuine_multi_token_prefill(tiny_model):
    """Pin the shape itself, so the test above cannot quietly stop covering it."""
    ids = prompts()
    recorder = RecordingModel(tiny_model)
    engine = make_engine(recorder, enable_prefix_cache=True)
    engine.generate([list(ids[0])], max_new_tokens=4)
    recorder.shapes.clear()
    engine.generate([list(ids[0])], max_new_tokens=4)

    assert (6, 70) in recorder.partial_prefills, (
        f"expected a 6-token prefill over a 70-token context, saw "
        f"{recorder.partial_prefills}"
    )


def test_three_way_split_prefix(tiny_model):
    """Requests sharing progressively longer prefixes still agree.

    Exercises reuse at several depths of the radix tree in one run, so a node
    paired with the wrong block shows up as a changed continuation.
    """
    generator = torch.Generator().manual_seed(11)
    root = torch.randint(10, 250, (32,), generator=generator).tolist()
    branch = torch.randint(10, 250, (32,), generator=generator).tolist()
    ids = [
        root + [1, 2, 3, 4, 5, 6],
        root + branch + [7, 8, 9, 10, 11, 12],
        root + branch + [13, 14, 15, 16, 17, 18],
    ]

    uncached = make_engine(tiny_model, enable_prefix_cache=False)
    expected = uncached.generate([list(p) for p in ids], max_new_tokens=5)

    cached = make_engine(tiny_model, enable_prefix_cache=True)
    cached.generate([list(p) for p in ids], max_new_tokens=5)
    actual = cached.generate([list(p) for p in ids], max_new_tokens=5)

    assert cached.cache_stats.cached_tokens_reused > 0, "cache never hit"
    assert actual == expected
