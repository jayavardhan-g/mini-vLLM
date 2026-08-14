"""Fused Triton attention over the paged KV cache — the decode path.

Phase 5. `paged_attention.py` is the reference this must reproduce; the two are
written independently on purpose, so a disagreement between them is evidence
rather than a shared assumption. Do not refactor them onto shared helpers.

**Why decode only.** The naive gather loops over sequences in Python, once per
layer. A decode step is 32 sequences x 16 layers ~ 500 iterations and thousands
of kernel launches to do arithmetic that takes microseconds, which is the whole
of the project's 2.9x deficit against the HF baseline. Prefill runs that loop
once per request rather than once per generated token, so it is not where the
time goes. Prefill keeps using the reference until decode is banked.

**What the kernel fuses.** The reference materialises each sequence's KV into a
contiguous `[context_len, heads, dim]` tensor and then attends to it. Here the
gather never happens: each program walks its own block table and reads K and V
straight out of the scattered physical blocks, accumulating the softmax online
so nothing the size of the context is ever written to memory.

**Parallelisation: one program per (sequence, query head).** At 32 sequences x
32 query heads that is 1024 programs, enough to fill an H200 at the batch sizes
this server runs. Each program reduces over its sequence's whole context, so
there is no cross-program combination step and no second pass — the split-K
(flash-decoding) refinement is deliberately not done here, because it needs a
two-pass log-sum-exp rescale and this phase's first job is to be correct. If
profiling later shows the GPU idle on long contexts at small batch, that is the
change to make, and the tests in `test_paged_attention_triton.py` are what will
keep it honest.

Three things the kernel has to get right, all of which the reference's docstring
also calls out because they are the ones that produce plausible-looking output
rather than a crash:

* **The block-table indirection.** Token at logical position p lives at
  `block_table[p // block_size] * block_size + p % block_size`. The kernel
  computes that per token rather than per block, so it does not assume
  `block_size` is a power of two or that a tile lands on a block boundary.
* **GQA head mapping.** Query head h reads KV head `h // num_kv_groups`.
* **Bounds masking on the final block.** A sequence's last block is usually
  partly filled; the slots past `context_len` hold whatever the previous tenant
  left. They are masked to -inf before the softmax, not merely multiplied by
  zero afterwards, since stale values can be large enough to dominate the max.

Causal masking needs no separate treatment *here* and that is a property of
decode, not a shortcut: the single query token sits at absolute position
`context_len - 1`, so every key in the context is legal and the bounds mask is
the only mask required. This is exactly the assumption that stops being true
for prefill, and it is why `paged_attention_decode` refuses a query length
other than 1 instead of silently computing a wrong answer.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .kv_cache import PagedKVCache


@triton.jit
def _paged_attention_decode_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    block_table_ptr,
    context_lens_ptr,
    scale,
    stride_qt, stride_qh, stride_qd,
    stride_kb, stride_kp, stride_kh, stride_kd,
    stride_vb, stride_vp, stride_vh, stride_vd,
    stride_ot, stride_oh, stride_od,
    stride_bts, stride_btb,
    block_size,
    num_kv_groups,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One program computes one (sequence, query head) output vector."""
    seq = tl.program_id(0)
    q_head = tl.program_id(1)
    kv_head = q_head // num_kv_groups

    ctx_len = tl.load(context_lens_ptr + seq)

    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(q_ptr + seq * stride_qt + q_head * stride_qh + offs_d * stride_qd)
    q = q.to(tl.float32)

    # Online softmax accumulators. Running max, running denominator, and the
    # value accumulator, all in float32 regardless of cache dtype — the
    # reference softmaxes in float32 too, so a mismatch between them is a
    # gather bug rather than a precision difference.
    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    for start_n in range(0, ctx_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        valid = offs_n < ctx_len

        # The paging indirection, per token: logical position -> physical slot.
        # Masked lanes load block 0 and are discarded, so the padded tail of a
        # short sequence's block table is never dereferenced.
        logical_block = offs_n // block_size
        offset_in_block = offs_n % block_size
        phys_block = tl.load(
            block_table_ptr + seq * stride_bts + logical_block * stride_btb,
            mask=valid,
            other=0,
        )

        kv_base = phys_block[:, None] * stride_kb + offset_in_block[:, None] * stride_kp
        k = tl.load(
            k_ptr + kv_base + kv_head * stride_kh + offs_d[None, :] * stride_kd,
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)

        scores = tl.sum(q[None, :] * k, axis=1) * scale
        # Out-of-context slots hold the previous tenant's KV. -inf, not 0.
        scores = tl.where(valid, scores, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)

        v_base = phys_block[:, None] * stride_vb + offset_in_block[:, None] * stride_vp
        v = tl.load(
            v_ptr + v_base + kv_head * stride_vh + offs_d[None, :] * stride_vd,
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)

        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    out = acc / l_i
    tl.store(
        out_ptr + seq * stride_ot + q_head * stride_oh + offs_d * stride_od,
        out.to(out_ptr.dtype.element_ty),
    )


@dataclass(frozen=True)
class DecodeMetadata:
    """Per-step block tables and context lengths, on device.

    Built once per forward pass and reused across all layers. That matters: the
    padding and host-to-device copy are pure Python-and-PCIe overhead, and doing
    them per layer would reinstate a chunk of the per-step cost this phase
    exists to remove.
    """

    block_tables: torch.Tensor   # [num_seqs, max_blocks] int32
    context_lens: torch.Tensor   # [num_seqs] int32
    num_seqs: int


def build_decode_metadata(
    block_tables: list[list[int]],
    context_lens: list[int],
    device: torch.device | str,
) -> DecodeMetadata:
    """Pad ragged block tables into one rectangular int32 tensor.

    Padding is zeros. A padded entry is never dereferenced, because the kernel
    masks on `context_len` and a valid token position always indexes a real
    block — but zero is chosen over garbage so that a masking bug reads block 0
    reproducibly instead of wandering off the cache.
    """
    if len(block_tables) != len(context_lens):
        raise ValueError(
            f"{len(block_tables)} block tables but {len(context_lens)} context lens"
        )
    if not block_tables:
        raise ValueError("no sequences given")

    max_blocks = max(len(b) for b in block_tables)
    padded = torch.zeros((len(block_tables), max_blocks), dtype=torch.int32)
    for row, blocks in enumerate(block_tables):
        if blocks:
            padded[row, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)

    return DecodeMetadata(
        block_tables=padded.to(device, non_blocking=True),
        context_lens=torch.tensor(context_lens, dtype=torch.int32, device=device),
        num_seqs=len(block_tables),
    )


def can_use_decode_kernel(query_lens: list[int], device: torch.device) -> bool:
    """Whether this step is a pure decode step the kernel can serve.

    Every sequence must contribute exactly one query token. A mixed batch — one
    sequence prefilling alongside others decoding, which continuous batching
    produces routinely — falls back to the reference rather than being split,
    since splitting it would need the causal mask this kernel does not build.
    """
    return device.type == "cuda" and bool(query_lens) and all(q == 1 for q in query_lens)


def paged_attention_decode(
    query: torch.Tensor,
    cache: PagedKVCache,
    layer: int,
    meta: DecodeMetadata,
    scale: float | None = None,
) -> torch.Tensor:
    """Fused decode attention. Returns [num_seqs, num_q_heads, head_dim].

    `query` is [num_seqs, num_q_heads, head_dim] — one token per sequence.
    Context lengths must already include this step's token, i.e. its KV has been
    written to the cache, matching the reference's contract.
    """
    if query.ndim != 3:
        raise ValueError(f"expected [seqs, heads, dim] query, got {tuple(query.shape)}")
    num_seqs, num_q_heads, head_dim = query.shape
    if num_seqs != meta.num_seqs:
        raise ValueError(
            f"query has {num_seqs} sequences but metadata has {meta.num_seqs}"
        )

    k_cache = cache.k(layer)
    v_cache = cache.v(layer)
    num_kv_heads = k_cache.shape[2]
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads {num_q_heads} is not a multiple of num_kv_heads {num_kv_heads}"
        )
    if head_dim & (head_dim - 1):
        raise ValueError(f"head_dim must be a power of two, got {head_dim}")

    if scale is None:
        scale = head_dim**-0.5

    out = torch.empty_like(query)
    grid = (num_seqs, num_q_heads)

    _paged_attention_decode_kernel[grid](
        query,
        k_cache,
        v_cache,
        out,
        meta.block_tables,
        meta.context_lens,
        scale,
        query.stride(0), query.stride(1), query.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        meta.block_tables.stride(0), meta.block_tables.stride(1),
        cache.block_size,
        num_q_heads // num_kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_N=128,
        num_warps=4,
    )
    return out
