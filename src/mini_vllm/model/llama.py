"""Llama forward pass over a paged KV cache.

This re-implements Llama's computation rather than calling HuggingFace's
`forward`, but *reuses HF's loaded weight tensors* — so there is no separate
checkpoint conversion to get wrong, while we keep full control of the decode
loop. That control is the point: Phase 3's continuous batching schedules work
at the granularity of a single iteration, mixing one sequence's prefill with
other sequences' decode steps in the same forward pass, which `generate()`
does not expose.

Tokens are handled **flattened and ragged**: the input is `[total_tokens]`
across all sequences, not `[batch, seq_len]`. There is no padding anywhere, so
there are no wasted slots — the same property the paged KV cache gives on the
memory side.

The two pieces most likely to be subtly wrong, and therefore tested directly
against HF layer by layer:

* **llama3 RoPE scaling.** Llama 3.2 does not use plain RoPE; it rescales
  inverse frequencies piecewise by wavelength. Getting it wrong degrades long
  contexts while short prompts still look fine.
* **GQA head mapping**, handled in `paged_attention`.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from ..kv_cache import PagedKVCache
from ..paged_attention import paged_attention, write_kv_to_cache

try:
    from ..paged_attention_triton import (
        build_decode_metadata,
        can_use_decode_kernel,
        paged_attention_decode,
    )

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only installs have no triton
    HAS_TRITON = False


class RMSNorm(nn.Module):
    """Llama's RMSNorm.

    Normalisation runs in float32 and casts back afterwards, matching HF
    exactly. Doing it in bfloat16 changes results enough to break a tight
    layer-by-layer comparison.
    """

    def __init__(self, weight: torch.Tensor, eps: float) -> None:
        super().__init__()
        self.weight = weight
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x.to(dtype)


def resolve_rope_config(config) -> tuple[float, dict | None]:
    """Extract (theta, scaling_config) from a HF config across versions.

    transformers 5.x consolidated RoPE settings into `rope_parameters` and
    dropped the top-level `rope_theta` attribute that 4.x exposed. This raises
    rather than defaulting when theta cannot be found, deliberately: an earlier
    version of this code used `getattr(config, "rope_theta", 10000.0)`, which
    silently supplied 10000 instead of Llama 3.2's 500000. A 50x error in the
    base frequency leaves short prompts looking fine while long contexts
    quietly degrade — precisely the failure a default should never mask.
    """
    params = getattr(config, "rope_parameters", None)
    if not isinstance(params, dict):
        params = getattr(config, "rope_scaling", None)

    theta = params.get("rope_theta") if isinstance(params, dict) else None
    if theta is None:
        theta = getattr(config, "rope_theta", None)
    if theta is None:
        raise ValueError(
            "could not determine RoPE theta from the model config; refusing to "
            "guess, because a wrong base frequency degrades long contexts "
            "without any obvious symptom"
        )

    scaling = params if isinstance(params, dict) and params.get("rope_type") else None
    return float(theta), scaling


class RotaryEmbedding(nn.Module):
    """Rotary position embeddings, including llama3 frequency scaling.

    Plain RoPE uses inv_freq = 1 / base^(2i/d). Llama 3.2 then rescales those
    frequencies by wavelength, in three regimes:

        wavelength < high_freq_wavelen : unchanged (high frequency, local)
        wavelength > low_freq_wavelen  : divided by `factor` (low frequency)
        in between                     : smoothly interpolated

    Without this a 1B model still produces fluent short outputs, so the error
    hides unless you compare against the reference implementation directly.
    """

    def __init__(self, head_dim: int, base: float, rope_scaling: dict | None = None,
                 device=None, dtype=torch.float32) -> None:
        super().__init__()
        self.head_dim = head_dim
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
        )
        if rope_scaling and rope_scaling.get("rope_type") == "llama3":
            inv_freq = self._apply_llama3_scaling(inv_freq, rope_scaling)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._dtype = dtype

    @staticmethod
    def _apply_llama3_scaling(inv_freq: torch.Tensor, cfg: dict) -> torch.Tensor:
        factor = cfg["factor"]
        low_freq_factor = cfg["low_freq_factor"]
        high_freq_factor = cfg["high_freq_factor"]
        old_context_len = cfg["original_max_position_embeddings"]

        low_freq_wavelen = old_context_len / low_freq_factor
        high_freq_wavelen = old_context_len / high_freq_factor
        wavelen = 2 * math.pi / inv_freq

        # Low frequency (long wavelength): scale down.
        scaled = torch.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
        # Medium band: interpolate smoothly between scaled and unscaled.
        smooth = (old_context_len / wavelen - low_freq_factor) / (
            high_freq_factor - low_freq_factor
        )
        smoothed = (1 - smooth) * scaled / factor + smooth * scaled
        is_medium = ~(wavelen < high_freq_wavelen) & ~(wavelen > low_freq_wavelen)
        return torch.where(is_medium, smoothed, scaled)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """positions: [num_tokens] absolute positions -> (cos, sin) [num_tokens, head_dim]."""
        freqs = positions.to(torch.float32).unsqueeze(1) * self.inv_freq.unsqueeze(0)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(self._dtype), emb.sin().to(self._dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Split the last dim in half and rotate: [x1, x2] -> [-x2, x1]."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to query and key.

    q: [num_tokens, num_q_heads, head_dim], k: [num_tokens, num_kv_heads, head_dim]
    cos/sin: [num_tokens, head_dim], broadcast across the head axis.
    """
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos + rotate_half(q) * sin), (k * cos + rotate_half(k) * sin)


class PagedLlama(nn.Module):
    """Llama forward pass reading and writing a paged KV cache."""

    def __init__(self, hf_model) -> None:
        super().__init__()
        config = hf_model.config
        self.config = config
        self.hf = hf_model  # weights live here; we never call its forward

        self.num_layers = config.num_hidden_layers
        self.num_q_heads = config.num_attention_heads
        self.num_kv_heads = getattr(
            config, "num_key_value_heads", config.num_attention_heads
        )
        self.head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        self.scale = self.head_dim**-0.5

        # Phase 5. Set False to force the naive gather on every step, which is
        # what the A/B correctness tests toggle: the two paths must agree on the
        # same weights and the same cache, not merely each look reasonable.
        self.use_fused_decode = HAS_TRITON

        inner = hf_model.model
        self.embed_tokens = inner.embed_tokens
        self.layers = inner.layers
        self.norm = RMSNorm(inner.norm.weight, inner.norm.variance_epsilon)
        self.lm_head = hf_model.lm_head

        device = next(hf_model.parameters()).device
        dtype = next(hf_model.parameters()).dtype
        theta, scaling = resolve_rope_config(config)
        self.rope_theta = theta
        self.rope_scaling = scaling
        self.rotary = RotaryEmbedding(
            self.head_dim,
            base=theta,
            rope_scaling=scaling,
            device=device,
            dtype=dtype,
        )

    @classmethod
    def from_pretrained(
        cls, model_name: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16
    ) -> "PagedLlama":
        from transformers import AutoModelForCausalLM

        hf = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        hf = hf.to(device).eval()
        return cls(hf)

    def _layer_norms(self, layer) -> tuple[RMSNorm, RMSNorm]:
        return (
            RMSNorm(layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon),
            RMSNorm(
                layer.post_attention_layernorm.weight,
                layer.post_attention_layernorm.variance_epsilon,
            ),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cache: PagedKVCache,
        slot_mapping: torch.Tensor,
        block_tables: list[list[int]],
        query_lens: list[int],
        context_lens: list[int],
        logits_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One forward pass over a ragged batch.

        Args:
            input_ids: [total_tokens], all sequences concatenated.
            positions: [total_tokens] absolute position of each token in its
                own sequence — not an index into the flattened batch.
            slot_mapping: [total_tokens] physical KV slot for each token.
            block_tables / query_lens / context_lens: per sequence, as for
                `paged_attention`.
            logits_indices: which token positions to compute logits for.
                Generation needs only the last token of each sequence, and the
                vocabulary projection is expensive (128256 wide), so computing
                it for every prefill token is pure waste.

        Returns logits [num_selected_tokens, vocab_size].
        """
        if input_ids.ndim != 1:
            raise ValueError(f"expected flat input_ids, got shape {tuple(input_ids.shape)}")
        if positions.shape != input_ids.shape:
            raise ValueError("positions must have the same shape as input_ids")

        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary(positions)

        # Built once per forward pass, not once per layer. Padding the ragged
        # block tables and copying them to the device is Python-and-PCIe work
        # that does not vary by layer, and doing it 16 times would put back a
        # slice of the per-step overhead the fused kernel exists to remove.
        decode_meta = None
        if self.use_fused_decode and can_use_decode_kernel(query_lens, hidden.device):
            decode_meta = build_decode_metadata(block_tables, context_lens, hidden.device)

        for index, layer in enumerate(self.layers):
            input_norm, post_norm = self._layer_norms(layer)
            attn = layer.self_attn
            total_tokens = hidden.shape[0]

            residual = hidden
            x = input_norm(hidden)

            q = attn.q_proj(x).view(total_tokens, self.num_q_heads, self.head_dim)
            k = attn.k_proj(x).view(total_tokens, self.num_kv_heads, self.head_dim)
            v = attn.v_proj(x).view(total_tokens, self.num_kv_heads, self.head_dim)
            q, k = apply_rope(q, k, cos, sin)

            # Write this step's KV before attending, so a sequence attends to
            # its own new tokens (context_lens already counts them).
            write_kv_to_cache(cache, index, slot_mapping, k, v)

            if decode_meta is not None:
                out = paged_attention_decode(q, cache, index, decode_meta, self.scale)
            else:
                out = paged_attention(
                    q, cache, index, block_tables, query_lens, context_lens, self.scale
                )
            out = out.reshape(total_tokens, self.num_q_heads * self.head_dim)
            hidden = residual + attn.o_proj(out)

            residual = hidden
            x = post_norm(hidden)
            mlp = layer.mlp
            hidden = residual + mlp.down_proj(
                nn.functional.silu(mlp.gate_proj(x)) * mlp.up_proj(x)
            )

        hidden = self.norm(hidden)
        if logits_indices is not None:
            hidden = hidden[logits_indices]
        return self.lm_head(hidden)
