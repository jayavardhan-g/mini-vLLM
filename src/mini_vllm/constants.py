"""Project-wide constants.

Kept in one place so the baseline, the tests, and the later serving paths all
agree on which checkpoint and dtype we are comparing against.
"""

# Phase 0 decision: develop against Llama 3.2 1B Instruct.
# Chosen over Qwen2.5/Qwen3 small models not for output quality (Qwen scores
# higher) but because its KV footprint (32 KB/token at fp16: 16 layers x 8 KV
# heads x 64 head_dim x 2 tensors x 2 bytes) makes block-pool pressure,
# preemption, and eviction observable under realistic load, and because its
# 4:1 GQA / head_dim 64 config is what reference paged-attention kernels are
# written against.
DEFAULT_MODEL = "meta-llama/Llama-3.2-1B-Instruct"

DEFAULT_DTYPE = "bfloat16"

# Phase 1 decision: 16 tokens per block.
#
# Measured on this project's own workloads (32 requests, 128 output tokens),
# against the 16.8% KV padding waste of the Phase 0 baseline:
#
#   block   blocks   frag waste (indep/shared)   shared prefix captured   KV/block
#       8      713          1.9% / 1.4%                  97.3%             256 KB
#      16      364          3.9% / 2.8%                  94.1%             512 KB
#      32      188          7.0% / 8.2%                  87.8%            1024 KB
#      64      104         15.9% / 17.4%                 75.3%            2048 KB
#
# 16 cuts fragmentation by ~4x versus the baseline while keeping block-table
# bookkeeping at half of what block 8 costs. Block 64 is ruled out: its 15.9%
# waste barely improves on the 16.8% baseline it would have to beat.
#
# The "prefix captured" column is pessimistic. A shared prefix loses at most
# (block_size - 1) tokens to the trailing partial block, so the 5.9% loss shown
# here reflects this workload's short ~126-token shared prefixes; on a
# realistic 1000-token system prompt block 16 would lose ~1.5%.
#
# 16 is also vLLM's default, which keeps Phase 6 numbers comparable to
# published figures, and is the size most reference Triton paged-attention
# kernels assume.
DEFAULT_BLOCK_SIZE = 16
