"""Tests for the physical paged KV cache.

Most run on CPU so the suite stays fast and usable on a contended shared box;
the ones that need real device memory are marked `gpu`.

The sizing arithmetic gets close attention because it is silently wrong in a
costly way: reading `num_attention_heads` instead of `num_key_value_heads`
under GQA overstates the cache by 4x for Llama 3.2 1B, which would either waste
most of the card or OOM on allocation.
"""

from __future__ import annotations

import pytest
import torch

from mini_vllm.block_allocator import BlockAllocator
from mini_vllm.block_table import BlockTable
from mini_vllm.constants import DEFAULT_BLOCK_SIZE
from mini_vllm.kv_cache import KVCacheConfig, PagedKVCache, blocks_for_free_memory


class FakeLlama32_1B:
    """The real Llama-3.2-1B-Instruct shape, without downloading weights."""

    num_hidden_layers = 16
    hidden_size = 2048
    num_attention_heads = 32
    num_key_value_heads = 8
    head_dim = 64


@pytest.fixture
def config() -> KVCacheConfig:
    return KVCacheConfig(num_layers=2, num_kv_heads=2, head_dim=4, block_size=4,
                         dtype=torch.float32)


class TestConfig:
    def test_from_model_config_reads_kv_heads_not_attention_heads(self):
        """Under GQA these differ 4:1; using the wrong one is a 4x sizing error."""
        c = KVCacheConfig.from_model_config(FakeLlama32_1B, block_size=16)
        assert c.num_kv_heads == 8
        assert c.num_layers == 16
        assert c.head_dim == 64

    def test_derives_head_dim_when_absent(self):
        class NoHeadDim:
            num_hidden_layers = 4
            hidden_size = 256
            num_attention_heads = 8
            num_key_value_heads = 2

        assert KVCacheConfig.from_model_config(NoHeadDim).head_dim == 32

    def test_falls_back_to_attention_heads_without_gqa(self):
        class NoGQA:
            num_hidden_layers = 4
            hidden_size = 256
            num_attention_heads = 8

        assert KVCacheConfig.from_model_config(NoGQA).num_kv_heads == 8

    def test_bytes_per_token_matches_hand_calculation(self):
        """2 (K,V) * 16 layers * 8 heads * 64 dim * 2 bytes = 32768 = 32 KB."""
        c = KVCacheConfig.from_model_config(
            FakeLlama32_1B, block_size=16, dtype=torch.bfloat16
        )
        assert c.bytes_per_token == 32768
        assert c.bytes_per_block == 32768 * 16  # 512 KB, as documented

    def test_bytes_scale_with_dtype(self):
        kw = dict(num_layers=2, num_kv_heads=2, head_dim=4)
        half = KVCacheConfig(**kw, dtype=torch.bfloat16).bytes_per_token
        full = KVCacheConfig(**kw, dtype=torch.float32).bytes_per_token
        assert full == 2 * half

    @pytest.mark.parametrize(
        "field", ["num_layers", "num_kv_heads", "head_dim", "block_size"]
    )
    def test_rejects_non_positive_dimensions(self, field):
        kw = dict(num_layers=2, num_kv_heads=2, head_dim=4, block_size=4)
        kw[field] = 0
        with pytest.raises(ValueError):
            KVCacheConfig(**kw)


class TestBudget:
    def test_num_blocks_floors(self, config):
        per_block = config.bytes_per_block
        assert config.num_blocks_for_budget(per_block * 3) == 3
        # A partial block is unusable, so it must round down, never up.
        assert config.num_blocks_for_budget(per_block * 3 + per_block - 1) == 3

    def test_zero_budget_gives_no_blocks(self, config):
        assert config.num_blocks_for_budget(0) == 0

    def test_negative_budget_raises(self, config):
        with pytest.raises(ValueError):
            config.num_blocks_for_budget(-1)

    def test_total_bytes_roundtrips(self, config):
        assert config.total_bytes(7) == 7 * config.bytes_per_block

    def test_realistic_capacity(self):
        """Sanity-check the headline capacity claim for the real model."""
        c = KVCacheConfig.from_model_config(
            FakeLlama32_1B, block_size=16, dtype=torch.bfloat16
        )
        blocks = c.num_blocks_for_budget(100 * 1024**3)  # 100 GiB
        assert blocks == 204800
        assert blocks * 16 > 3_000_000  # over 3M tokens resident


class TestPagedKVCache:
    def test_tensor_shapes(self, config):
        cache = PagedKVCache(config, num_blocks=6, device="cpu")
        assert cache.k(0).shape == (6, 4, 2, 4)
        assert cache.v(1).shape == (6, 4, 2, 4)
        assert cache.num_slots == 24

    def test_one_tensor_pair_per_layer(self, config):
        cache = PagedKVCache(config, num_blocks=4, device="cpu")
        assert cache.num_layers == 2
        # Distinct storage per layer: aliasing would corrupt across layers.
        assert cache.k(0).data_ptr() != cache.k(1).data_ptr()
        assert cache.k(0).data_ptr() != cache.v(0).data_ptr()

    def test_starts_zeroed(self, config):
        cache = PagedKVCache(config, num_blocks=4, device="cpu")
        assert torch.all(cache.k(0) == 0)

    @pytest.mark.parametrize("bad", [-1, 2, 99])
    def test_layer_out_of_range_raises(self, config, bad):
        cache = PagedKVCache(config, num_blocks=4, device="cpu")
        with pytest.raises(IndexError):
            cache.k(bad)

    def test_rejects_non_positive_blocks(self, config):
        with pytest.raises(ValueError):
            PagedKVCache(config, num_blocks=0, device="cpu")

    def test_total_bytes_matches_tensors(self, config):
        cache = PagedKVCache(config, num_blocks=5, device="cpu")
        actual = sum(
            t.numel() * t.element_size()
            for layer in range(config.num_layers)
            for t in (cache.k(layer), cache.v(layer))
        )
        assert cache.total_bytes == actual


class TestFlatSlotView:
    def test_flat_view_shape(self, config):
        cache = PagedKVCache(config, num_blocks=6, device="cpu")
        assert cache.k_flat(0).shape == (24, 2, 4)

    def test_flat_view_shares_storage(self, config):
        """Writes through the flat view must land in the block-shaped tensor."""
        cache = PagedKVCache(config, num_blocks=4, device="cpu")
        cache.k_flat(0)[5] = 1.0
        block, offset = divmod(5, config.block_size)
        assert torch.all(cache.k(0)[block, offset] == 1.0)

    def test_slot_index_addresses_expected_block(self, config):
        """The formula block_id * block_size + offset must agree end to end."""
        allocator = BlockAllocator(num_blocks=4)
        # Fragment so the table's blocks are not contiguous.
        taken = allocator.allocate_many(4)
        for b in taken[::2]:
            allocator.free(b)

        table = BlockTable(allocator, config.block_size)
        table.append_tokens(config.block_size + 1)
        cache = PagedKVCache(config, num_blocks=4, device="cpu")

        for position in range(table.num_tokens):
            block, offset = table.locate(position)
            cache.k_flat(0)[table.slot_index(position)] = float(position + 1)
            assert torch.all(cache.k(0)[block, offset] == position + 1)


@pytest.mark.gpu
class TestOnDevice:
    def test_allocates_on_cuda(self):
        if not torch.cuda.is_available():
            pytest.skip("no CUDA device")
        config = KVCacheConfig.from_model_config(
            FakeLlama32_1B, block_size=DEFAULT_BLOCK_SIZE, dtype=torch.bfloat16
        )
        cache = PagedKVCache(config, num_blocks=64, device="cuda")
        assert cache.k(0).is_cuda
        assert cache.total_bytes == 64 * 512 * 1024  # 64 blocks x 512 KB

    def test_blocks_for_free_memory_is_conservative(self):
        """Must size off *free* memory: this box is shared with other jobs."""
        if not torch.cuda.is_available():
            pytest.skip("no CUDA device")
        config = KVCacheConfig.from_model_config(
            FakeLlama32_1B, block_size=DEFAULT_BLOCK_SIZE, dtype=torch.bfloat16
        )
        free_bytes, _ = torch.cuda.mem_get_info()
        blocks = blocks_for_free_memory(config, fraction=0.5)
        assert 0 < blocks <= (free_bytes * 0.5) // config.bytes_per_block

    def test_rejects_invalid_fraction(self):
        if not torch.cuda.is_available():
            pytest.skip("no CUDA device")
        config = KVCacheConfig(num_layers=1, num_kv_heads=1, head_dim=8)
        with pytest.raises(ValueError):
            blocks_for_free_memory(config, fraction=1.5)
