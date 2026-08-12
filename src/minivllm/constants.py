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
