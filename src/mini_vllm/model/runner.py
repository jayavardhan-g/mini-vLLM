"""Minimal greedy generation over the paged KV cache.

This is deliberately a *static* batch: every sequence starts together, and the
batch runs until the slowest finishes. That is the same shape as the Phase 0
baseline, on purpose — holding the scheduling strategy fixed means a comparison
against the baseline measures paged attention alone. Phase 3 replaces this loop
with continuous batching, which is where the scheduling win comes from.

What it does exercise is the full paged path: block tables allocated per
sequence, KV written to scattered slots, attention gathering through the
indirection, and blocks returned to the pool on completion.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..block_allocator import BlockAllocator
from ..block_table import BlockTable
from ..constants import DEFAULT_BLOCK_SIZE
from ..kv_cache import KVCacheConfig, PagedKVCache
from .llama import PagedLlama


@dataclass
class Sequence:
    """One in-flight request."""

    seq_id: int
    prompt_token_ids: list[int]
    max_new_tokens: int
    table: BlockTable
    output_token_ids: list[int] = field(default_factory=list)
    finished: bool = False

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def last_token(self) -> int:
        return self.output_token_ids[-1] if self.output_token_ids else self.prompt_token_ids[-1]


class PagedRunner:
    """Owns the KV cache and block pool; runs greedy generation."""

    def __init__(
        self,
        model: PagedLlama,
        num_blocks: int,
        block_size: int = DEFAULT_BLOCK_SIZE,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        eos_token_id: int | None = None,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.block_size = block_size
        self.eos_token_id = eos_token_id

        self.cache_config = KVCacheConfig.from_model_config(
            model.config, block_size=block_size, dtype=dtype
        )
        self.cache = PagedKVCache(self.cache_config, num_blocks, device=self.device)
        self.allocator = BlockAllocator(num_blocks)
        # Sampled during generation: blocks are released before `generate`
        # returns, so peak usage cannot be observed from outside afterwards.
        self.peak_blocks = 0

    def _record_peak(self) -> None:
        self.peak_blocks = max(self.peak_blocks, self.allocator.num_allocated_blocks)

    # -- helpers -----------------------------------------------------------

    def _tensor(self, values: list[int], dtype=torch.long) -> torch.Tensor:
        return torch.tensor(values, dtype=dtype, device=self.device)

    def _run_step(
        self,
        sequences: list[Sequence],
        token_ids: list[list[int]],
        positions: list[list[int]],
        slots: list[list[int]],
    ) -> torch.Tensor:
        """Flatten a ragged step and run one forward pass. Returns [n_seqs, vocab]."""
        flat_ids = [t for seq in token_ids for t in seq]
        flat_pos = [p for seq in positions for p in seq]
        flat_slots = [s for seq in slots for s in seq]
        query_lens = [len(seq) for seq in token_ids]

        # Logits are only needed for each sequence's final token; the vocab
        # projection is 128256 wide, so computing it for every prefill token
        # would dominate the step.
        logits_indices, offset = [], 0
        for q_len in query_lens:
            offset += q_len
            logits_indices.append(offset - 1)

        with torch.inference_mode():
            return self.model(
                input_ids=self._tensor(flat_ids),
                positions=self._tensor(flat_pos),
                cache=self.cache,
                slot_mapping=self._tensor(flat_slots),
                block_tables=[s.table.block_ids for s in sequences],
                query_lens=query_lens,
                context_lens=[s.num_tokens for s in sequences],
                logits_indices=self._tensor(logits_indices),
            )

    # -- generation --------------------------------------------------------

    def generate(
        self,
        prompt_token_ids: list[list[int]],
        max_new_tokens: int,
        ignore_eos: bool = True,
    ) -> list[list[int]]:
        """Greedy-decode each prompt. Returns generated token ids per prompt.

        Greedy so results are deterministic and can be compared token-for-token
        against the Phase 0 HF baseline rather than merely statistically.
        """
        sequences = [
            Sequence(
                seq_id=i,
                prompt_token_ids=list(ids),
                max_new_tokens=max_new_tokens,
                table=BlockTable(self.allocator, self.block_size),
            )
            for i, ids in enumerate(prompt_token_ids)
        ]

        try:
            # --- prefill: every prompt token in one pass ---
            token_ids, positions, slots = [], [], []
            for seq in sequences:
                n = len(seq.prompt_token_ids)
                seq.table.append_tokens(n)
                token_ids.append(seq.prompt_token_ids)
                positions.append(list(range(n)))
                slots.append(seq.table.slot_mapping())

            self._record_peak()
            logits = self._run_step(sequences, token_ids, positions, slots)
            self._append_sampled(sequences, logits, ignore_eos)

            # --- decode: one token per sequence per iteration ---
            for _ in range(max_new_tokens - 1):
                active = [s for s in sequences if not s.finished]
                if not active:
                    break
                token_ids, positions, slots = [], [], []
                for seq in active:
                    seq.table.append_tokens(1)
                    token_ids.append([seq.last_token])
                    positions.append([seq.num_tokens - 1])
                    slots.append([seq.table.slot_index(seq.num_tokens - 1)])

                self._record_peak()
                logits = self._run_step(active, token_ids, positions, slots)
                self._append_sampled(active, logits, ignore_eos)

            return [s.output_token_ids for s in sequences]
        finally:
            # Blocks return to the pool even if generation raised, so a failed
            # request cannot leak capacity out of a long-running server.
            for seq in sequences:
                seq.table.free()

    def _append_sampled(
        self, sequences: list[Sequence], logits: torch.Tensor, ignore_eos: bool
    ) -> None:
        next_tokens = logits.argmax(dim=-1).tolist()
        for seq, token in zip(sequences, next_tokens):
            if seq.finished:
                continue
            seq.output_token_ids.append(int(token))
            reached_limit = len(seq.output_token_ids) >= seq.max_new_tokens
            hit_eos = (not ignore_eos) and token == self.eos_token_id
            if reached_limit or hit_eos:
                seq.finished = True
