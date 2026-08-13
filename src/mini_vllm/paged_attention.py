"""Attention that reads KV from scattered physical blocks.

This is the part of the project that is genuinely harder than dense attention.
Ordinary attention walks a contiguous `[seq_len, heads, dim]` tensor. Here a
sequence's KV lives in blocks scattered anywhere in the pool, so every read
goes through the block table's indirection:

    logical position p  ->  block_ids[p // block_size], offset p % block_size

This module keeps that gather deliberately naive — plain PyTorch indexing, one
sequence at a time, materialising the gathered KV. It exists to be *obviously
correct* so that Phase 5's fused Triton kernel has something trustworthy to be
checked against. Do not optimise it; the whole point is that the reference and
the fast path are independently written.

Three things the gather has to get right, all of which a contiguous-layout test
would fail to exercise:

* **Non-contiguous blocks.** Correct code and off-by-one code agree when blocks
  happen to be adjacent, so the tests force fragmented layouts.
* **GQA head mapping.** Llama 3.2 1B has 32 query heads over 8 KV heads. Query
  head h reads KV head `h // (num_q_heads // num_kv_heads)`. Getting this wrong
  still produces plausible-looking output.
* **Causal masking against absolute position.** During decode a query token
  sits at position `context_len - 1` while the query tensor has length 1, so
  the mask has to be built from absolute positions, not from the query index.
"""

from __future__ import annotations

import torch

from .kv_cache import PagedKVCache


def write_kv_to_cache(
    cache: PagedKVCache,
    layer: int,
    slot_mapping: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> None:
    """Scatter freshly computed K/V into their physical slots.

    Args:
        slot_mapping: [num_tokens] flat slot index per token, from
            `BlockTable.slot_index` (`block_id * block_size + offset`).
        key, value: [num_tokens, num_kv_heads, head_dim].

    The scatter is the write-side mirror of the gather: token i of this forward
    pass goes wherever its block table says, which need not be adjacent to
    token i-1.
    """
    if key.shape != value.shape:
        raise ValueError(f"key {tuple(key.shape)} and value {tuple(value.shape)} differ")
    if slot_mapping.numel() != key.shape[0]:
        raise ValueError(
            f"slot_mapping has {slot_mapping.numel()} entries but "
            f"{key.shape[0]} tokens were given"
        )
    k_flat = cache.k_flat(layer)
    v_flat = cache.v_flat(layer)
    slots = slot_mapping.to(device=k_flat.device, dtype=torch.long)
    k_flat[slots] = key.to(k_flat.dtype)
    v_flat[slots] = value.to(v_flat.dtype)


def gather_kv(
    cache: PagedKVCache,
    layer: int,
    block_ids: list[int] | torch.Tensor,
    context_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect one sequence's KV out of its scattered blocks.

    Returns (key, value), each [context_len, num_kv_heads, head_dim], in
    logical token order.

    This is the operation Phase 5 fuses into the attention kernel. Here it
    materialises an intermediate tensor, which is exactly the cost the fused
    kernel removes.
    """
    if context_len < 0:
        raise ValueError(f"context_len must be non-negative, got {context_len}")
    k_cache = cache.k(layer)
    v_cache = cache.v(layer)
    blocks = torch.as_tensor(block_ids, dtype=torch.long, device=k_cache.device)

    needed = (context_len + cache.block_size - 1) // cache.block_size
    if needed > blocks.numel():
        raise ValueError(
            f"context_len {context_len} needs {needed} blocks, "
            f"block table has {blocks.numel()}"
        )
    blocks = blocks[:needed]

    # [n_blocks, block_size, kv_heads, dim] -> flat token order, then truncate
    # the unused tail of the final block.
    k = k_cache[blocks].reshape(-1, k_cache.shape[2], k_cache.shape[3])[:context_len]
    v = v_cache[blocks].reshape(-1, v_cache.shape[2], v_cache.shape[3])[:context_len]
    return k, v


def _repeat_kv_heads(x: torch.Tensor, num_q_heads: int) -> torch.Tensor:
    """Expand KV heads to query heads for GQA.

    x: [seq, num_kv_heads, dim] -> [seq, num_q_heads, dim], where query head h
    maps to KV head `h // group_size`. `repeat_interleave` (not `repeat`) is
    what produces that grouping; `repeat` would tile instead and silently pair
    each query head with the wrong KV head.
    """
    num_kv_heads = x.shape[1]
    if num_q_heads == num_kv_heads:
        return x
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads {num_q_heads} is not a multiple of num_kv_heads {num_kv_heads}"
        )
    return x.repeat_interleave(num_q_heads // num_kv_heads, dim=1)


def causal_mask(query_len: int, context_len: int, device) -> torch.Tensor:
    """Boolean mask [query_len, context_len]; True where attention is allowed.

    Query token i sits at absolute position `context_len - query_len + i`, so it
    may attend to keys 0..that position. During decode query_len is 1 and
    context_len is the full history, which reduces to "attend to everything" —
    but only because the absolute position is used. Masking on the query index
    would incorrectly let a decode step see just one key.
    """
    if query_len > context_len:
        raise ValueError(
            f"query_len {query_len} exceeds context_len {context_len}"
        )
    q_pos = torch.arange(context_len - query_len, context_len, device=device).unsqueeze(1)
    k_pos = torch.arange(context_len, device=device).unsqueeze(0)
    return k_pos <= q_pos


def attention_scores(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Single-sequence attention core, shared by the paged and dense paths.

    query: [query_len, num_q_heads, head_dim]
    key, value: [context_len, num_q_heads, head_dim]  (already GQA-expanded)

    Softmax runs in `compute_dtype` (float32 by default) regardless of the
    storage dtype. Both the paged path and the dense reference call this, so a
    comparison between them isolates the gather rather than measuring numerical
    differences in the attention math itself.
    """
    query_len, num_heads, head_dim = query.shape
    context_len = key.shape[0]

    q = query.transpose(0, 1).to(compute_dtype)          # [heads, q_len, dim]
    k = key.transpose(0, 1).to(compute_dtype)            # [heads, ctx_len, dim]
    v = value.transpose(0, 1).to(compute_dtype)

    scores = torch.matmul(q, k.transpose(1, 2)) * scale  # [heads, q_len, ctx_len]
    mask = causal_mask(query_len, context_len, query.device)
    scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    out = torch.matmul(weights, v)                       # [heads, q_len, dim]
    return out.transpose(0, 1).to(query.dtype)


def paged_attention(
    query: torch.Tensor,
    cache: PagedKVCache,
    layer: int,
    block_tables: list[list[int]],
    query_lens: list[int],
    context_lens: list[int],
    scale: float | None = None,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Attention over a paged KV cache, for a batch of sequences.

    Args:
        query: [total_query_tokens, num_q_heads, head_dim], sequences
            concatenated in the order given by `query_lens`.
        block_tables: physical block ids per sequence, in logical order.
        query_lens: query tokens contributed by each sequence this step.
        context_lens: total KV length per sequence, including this step's
            tokens (which must already have been written into the cache).

    Returns [total_query_tokens, num_q_heads, head_dim].

    The flattened (rather than padded-rectangular) query layout is deliberate:
    it is what continuous batching needs in Phase 3, where a batch mixes one
    sequence prefilling 500 tokens with others decoding a single token each.
    """
    if len(block_tables) != len(query_lens) or len(query_lens) != len(context_lens):
        raise ValueError(
            f"ragged inputs: {len(block_tables)} block tables, "
            f"{len(query_lens)} query_lens, {len(context_lens)} context_lens"
        )
    if sum(query_lens) != query.shape[0]:
        raise ValueError(
            f"query has {query.shape[0]} tokens but query_lens sums to {sum(query_lens)}"
        )

    num_q_heads = query.shape[1]
    if scale is None:
        scale = query.shape[-1] ** -0.5

    outputs = []
    offset = 0
    for blocks, q_len, ctx_len in zip(block_tables, query_lens, context_lens):
        q = query[offset : offset + q_len]
        offset += q_len
        if q_len == 0:
            continue
        k, v = gather_kv(cache, layer, blocks, ctx_len)
        k = _repeat_kv_heads(k, num_q_heads)
        v = _repeat_kv_heads(v, num_q_heads)
        outputs.append(attention_scores(q, k, v, scale, compute_dtype))

    if not outputs:
        return query.new_zeros((0, num_q_heads, query.shape[-1]))
    return torch.cat(outputs, dim=0)


def dense_attention_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None = None,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Unpaged reference: attention over contiguous K/V for one sequence.

    query: [query_len, num_q_heads, head_dim]
    key, value: [context_len, num_kv_heads, head_dim]  (GQA expansion done here)

    Deliberately has no notion of blocks. Comparing the paged path against this
    on identical data isolates gather and indexing bugs from attention-math
    bugs, because both routes end in the same `attention_scores` call.
    """
    if scale is None:
        scale = query.shape[-1] ** -0.5
    num_q_heads = query.shape[1]
    k = _repeat_kv_heads(key, num_q_heads)
    v = _repeat_kv_heads(value, num_q_heads)
    return attention_scores(query, k, v, scale, compute_dtype)
