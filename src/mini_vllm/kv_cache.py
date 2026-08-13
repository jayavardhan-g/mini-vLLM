"""The physical KV cache: real tensors, addressed by block.

`BlockAllocator` hands out block *ids*; this module owns the memory those ids
name. The cache is one pair of tensors per layer:

    K[layer], V[layer] : [num_blocks, block_size, num_kv_heads, head_dim]

Blocks are the first dimension, so a block id indexes directly into it and
blocks belonging to one sequence need not be adjacent. That is the entire
mechanism behind paging, and the reason the Phase 2/5 attention kernel must
gather rather than walk a contiguous run.

Why per-layer tensors rather than one big [num_layers, 2, ...] tensor: the
model runner touches exactly one layer at a time, and separate tensors keep
each layer's K and V contiguous, which is what a flat slot index
(`block_id * block_size + offset`) assumes.

Capacity planning lives here too. The number of blocks is not a free parameter:
it is whatever fits in the GPU memory left after weights and activations, and
that is what determines how many sequences can be resident before the Phase 3
scheduler has to preempt.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .constants import DEFAULT_BLOCK_SIZE


@dataclass(frozen=True)
class KVCacheConfig:
    """Shape and size of a paged KV cache."""

    num_layers: int
    num_kv_heads: int
    head_dim: int
    block_size: int = DEFAULT_BLOCK_SIZE
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        for name in ("num_layers", "num_kv_heads", "head_dim", "block_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")

    @classmethod
    def from_model_config(
        cls,
        config,
        block_size: int = DEFAULT_BLOCK_SIZE,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "KVCacheConfig":
        """Build from a HuggingFace model config.

        Reads `num_key_value_heads` rather than `num_attention_heads`: under GQA
        the KV cache holds only the KV heads (8 of 32 for Llama 3.2 1B), which
        is a 4x memory difference and easy to get wrong.
        """
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        num_kv_heads = getattr(
            config, "num_key_value_heads", config.num_attention_heads
        )
        return cls(
            num_layers=config.num_hidden_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            block_size=block_size,
            dtype=dtype,
        )

    @property
    def itemsize(self) -> int:
        return torch.empty(0, dtype=self.dtype).element_size()

    @property
    def bytes_per_token(self) -> int:
        """KV bytes for one token across all layers (K and V)."""
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.itemsize

    @property
    def bytes_per_block(self) -> int:
        return self.bytes_per_token * self.block_size

    def num_blocks_for_budget(self, budget_bytes: int) -> int:
        """How many blocks fit in `budget_bytes`. Floor, never over-commits."""
        if budget_bytes < 0:
            raise ValueError(f"budget must be non-negative, got {budget_bytes}")
        return budget_bytes // self.bytes_per_block

    def total_bytes(self, num_blocks: int) -> int:
        return num_blocks * self.bytes_per_block


def blocks_for_free_memory(
    config: KVCacheConfig,
    device: torch.device | str = "cuda",
    fraction: float = 0.9,
) -> int:
    """Size the cache from memory actually free on the device.

    `fraction` leaves headroom for activations and fragmentation in the caching
    allocator. Measured against *free* memory rather than total, because this
    is a shared machine — another user's job may already hold most of the card,
    and sizing off total memory would OOM at the worst possible moment.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    free_bytes, _total = torch.cuda.mem_get_info(device)
    return config.num_blocks_for_budget(int(free_bytes * fraction))


class PagedKVCache:
    """Per-layer paged K/V tensors, indexed by physical block id."""

    def __init__(
        self,
        config: KVCacheConfig,
        num_blocks: int,
        device: torch.device | str = "cuda",
    ) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        self.config = config
        self.num_blocks = num_blocks
        self.device = torch.device(device)

        shape = (num_blocks, config.block_size, config.num_kv_heads, config.head_dim)
        self._k = [
            torch.zeros(shape, dtype=config.dtype, device=self.device)
            for _ in range(config.num_layers)
        ]
        self._v = [
            torch.zeros(shape, dtype=config.dtype, device=self.device)
            for _ in range(config.num_layers)
        ]

    @property
    def num_layers(self) -> int:
        return self.config.num_layers

    @property
    def block_size(self) -> int:
        return self.config.block_size

    @property
    def total_bytes(self) -> int:
        return self.config.total_bytes(self.num_blocks)

    @property
    def num_slots(self) -> int:
        """Total token slots across the whole cache."""
        return self.num_blocks * self.config.block_size

    def k(self, layer: int) -> torch.Tensor:
        """Key cache for `layer`: [num_blocks, block_size, num_kv_heads, head_dim]."""
        return self._k[self._check_layer(layer)]

    def v(self, layer: int) -> torch.Tensor:
        """Value cache for `layer`: [num_blocks, block_size, num_kv_heads, head_dim]."""
        return self._v[self._check_layer(layer)]

    def k_flat(self, layer: int) -> torch.Tensor:
        """Key cache viewed as flat slots: [num_blocks * block_size, heads, dim].

        This is the view a flat slot index addresses, and the one the Phase 5
        kernel will index. It is a view, not a copy — writes through it land in
        the block-shaped tensor.
        """
        c = self.config
        return self._k[self._check_layer(layer)].view(
            self.num_slots, c.num_kv_heads, c.head_dim
        )

    def v_flat(self, layer: int) -> torch.Tensor:
        c = self.config
        return self._v[self._check_layer(layer)].view(
            self.num_slots, c.num_kv_heads, c.head_dim
        )

    def _check_layer(self, layer: int) -> int:
        if not 0 <= layer < self.config.num_layers:
            raise IndexError(
                f"layer {layer} out of range [0, {self.config.num_layers})"
            )
        return layer

    def __repr__(self) -> str:
        return (
            f"PagedKVCache(num_blocks={self.num_blocks}, "
            f"block_size={self.config.block_size}, "
            f"layers={self.config.num_layers}, "
            f"{self.total_bytes / 1024**3:.2f} GiB on {self.device})"
        )
