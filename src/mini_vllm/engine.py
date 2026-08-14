"""Continuous-batching engine: scheduler + paged model, one loop.

Each iteration asks the scheduler what to run, flattens it into a single ragged
forward pass, samples one token per scheduled request, and hands the results
back. Requests join and leave mid-flight; nothing waits for a batch boundary.

The engine is thin on purpose. Policy lives in `Scheduler` (testable without a
GPU) and numerics live in `PagedLlama` (verified against HF in Phase 2), so
this layer only marshals tensors between them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from .block_allocator import BlockAllocator
from .constants import DEFAULT_BLOCK_SIZE
from .kv_cache import KVCacheConfig, PagedKVCache
from .model.llama import PagedLlama
from .prefix_cache import RadixPrefixCache
from .scheduler import Request, Scheduler, SchedulerConfig, SchedulerStats


@dataclass
class EngineOutput:
    """One finished request."""

    request_id: str
    prompt_token_ids: list[int]
    output_token_ids: list[int]
    arrival: float
    first_token_time: float | None
    finish_time: float | None
    num_preemptions: int
    #: Prompt tokens served from the prefix cache instead of being prefilled.
    num_cached_tokens: int = 0


class ContinuousBatchingEngine:
    """Runs requests to completion with iteration-level scheduling."""

    def __init__(
        self,
        model: PagedLlama,
        num_blocks: int,
        block_size: int = DEFAULT_BLOCK_SIZE,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        scheduler_config: SchedulerConfig | None = None,
        eos_token_id: int | None = None,
        # On by default as of the end of Phase 4. It was off while the cache
        # could not actually hit on the workload it exists for: blocks were
        # published only when a request finished, and continuous batching puts
        # every queued request in flight before the first one completes.
        # `Scheduler._publish_blocks` now publishes blocks as they fill, and
        # `_first_uncached_chunk` keeps requests sharing an *uncached* prefix
        # from prefilling it in the same iteration (they cannot help each other
        # there — same forward pass, so it would be a read/write race).
        #
        # Correctness rests on tests/test_prefix_cache_oracle.py, which drives
        # the real scheduler against exact integer arithmetic rather than
        # bfloat16, where a wrong block and a rounding difference look alike.
        enable_prefix_cache: bool = True,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.block_size = block_size

        self.cache_config = KVCacheConfig.from_model_config(
            model.config, block_size=block_size, dtype=dtype
        )
        self.cache = PagedKVCache(self.cache_config, num_blocks, device=self.device)
        self.allocator = BlockAllocator(num_blocks)
        self.prefix_cache = (
            RadixPrefixCache(self.allocator, block_size) if enable_prefix_cache else None
        )
        self.scheduler = Scheduler(
            self.allocator,
            block_size=block_size,
            config=scheduler_config,
            eos_token_id=eos_token_id,
            prefix_cache=self.prefix_cache,
        )

    @property
    def stats(self) -> SchedulerStats:
        return self.scheduler.stats

    @property
    def cache_stats(self):
        """Prefix-cache counters, or None when the cache is disabled."""
        return self.prefix_cache.stats if self.prefix_cache else None

    def add_request(
        self, request_id: str, prompt_token_ids: list[int], max_new_tokens: int
    ) -> Request:
        request = Request(
            request_id=request_id,
            prompt_token_ids=list(prompt_token_ids),
            max_new_tokens=max_new_tokens,
        )
        self.scheduler.add_request(request)
        return request

    def _tensor(self, values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.long, device=self.device)

    def step(self) -> list[Request]:
        """Run one iteration. Returns requests that finished in it."""
        output = self.scheduler.schedule()
        if output.is_empty:
            if self.scheduler.waiting:
                raise RuntimeError(
                    "scheduler admitted nothing while requests wait: the block "
                    "pool is too small for the smallest queued request"
                )
            return []

        token_ids, positions, slots, query_lens = [], [], [], []
        for scheduled in output.scheduled:
            token_ids.extend(scheduled.token_ids)
            positions.extend(scheduled.positions)
            slots.extend(scheduled.slot_mapping)
            query_lens.append(scheduled.num_tokens)

        # Logits are needed only at each request's final token; the vocab
        # projection is 128256 wide, so computing it for every prefill token
        # would dominate an iteration containing a long prompt.
        logits_indices, offset = [], 0
        for q_len in query_lens:
            offset += q_len
            logits_indices.append(offset - 1)

        with torch.inference_mode():
            logits = self.model(
                input_ids=self._tensor(token_ids),
                positions=self._tensor(positions),
                cache=self.cache,
                slot_mapping=self._tensor(slots),
                block_tables=[s.request.table.block_ids for s in output.scheduled],
                query_lens=query_lens,
                context_lens=[s.request.num_tokens for s in output.scheduled],
                logits_indices=self._tensor(logits_indices),
            )

        sampled = logits.argmax(dim=-1).tolist()
        return self.scheduler.update(output, sampled)

    def run_until_complete(self, max_iterations: int | None = None) -> list[EngineOutput]:
        """Drive every queued request to completion.

        `max_iterations` is a safety valve: a scheduling bug that fails to make
        progress would otherwise hang rather than fail.
        """
        results: list[EngineOutput] = []
        iterations = 0
        while self.scheduler.has_unfinished_requests():
            if max_iterations is not None and iterations >= max_iterations:
                raise RuntimeError(
                    f"did not finish within {max_iterations} iterations; "
                    f"{len(self.scheduler.running)} running, "
                    f"{len(self.scheduler.waiting)} waiting"
                )
            for request in self.step():
                results.append(
                    EngineOutput(
                        request_id=request.request_id,
                        prompt_token_ids=request.prompt_token_ids,
                        output_token_ids=request.output_token_ids,
                        arrival=request.arrival,
                        first_token_time=request.first_token_time,
                        finish_time=request.finish_time,
                        num_preemptions=request.num_preemptions,
                        num_cached_tokens=request.num_cached_tokens,
                    )
                )
            iterations += 1
        return results

    def generate(
        self, prompt_token_ids: list[list[int]], max_new_tokens: int
    ) -> list[list[int]]:
        """Convenience wrapper: submit all prompts, return outputs in order."""
        for index, ids in enumerate(prompt_token_ids):
            self.add_request(str(index), ids, max_new_tokens)
        outputs = self.run_until_complete()
        by_id = {o.request_id: o.output_token_ids for o in outputs}
        return [by_id[str(i)] for i in range(len(prompt_token_ids))]
