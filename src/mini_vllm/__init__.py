"""mini_vllm — a from-scratch paged-attention LLM inference server.

Built in phases: paged KV-cache memory manager, naive paged attention,
continuous-batching scheduler, radix-tree prefix cache, and a fused
Triton paged-attention kernel.
"""

__version__ = "0.1.0"
