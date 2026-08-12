# minivllm

A from-scratch LLM inference server with **block-based paged KV-cache memory
management**, **continuous batching**, **radix-tree prefix sharing** across
requests, and a **fused Triton attention kernel that reads directly from
non-contiguous paged memory**.

The problem it addresses is the one vLLM and SGLang exist to solve: naive
serving allocates KV cache as one dense, contiguous, padded tensor per batch.
That wastes GPU memory to internal fragmentation, caps concurrency well below
what the hardware can hold, and re-computes shared prefixes from scratch for
every request that shares them.

## Architecture

```
Client → HTTP front-end (FastAPI/asyncio)
            │
            ▼
     Continuous-Batching Scheduler
     (admission control, iteration-level scheduling, preemption)
            │
            ▼
     Paged KV-Cache Memory Manager
     (per-sequence block table → physical block pool, like OS page tables)
            │
            ▼
     Radix-Tree Prefix Cache
     (shares KV blocks across sequences with common prefixes; reference-counted
      so a shared block is never evicted while a live sequence still needs it)
            │
            ▼
     Fused Paged-Attention Kernel (Triton)
     (gathers scattered physical blocks per sequence for attention compute)
            │
            ▼
     Model Runner (Llama 3.2 1B, PyTorch)
```

## Status

| Phase | Description | State |
|---|---|---|
| 0 | Setup, repo scaffold, naive HF `generate()` baseline | ✅ done |
| 1 | Paged KV-cache memory manager (block table + allocator) | ⬜ next |
| 2 | Naive paged attention (correctness vs. unpaged baseline) | ⬜ |
| 3 | Continuous-batching scheduler | ⬜ |
| 4 | Radix-tree prefix cache with refcounted eviction | ⬜ |
| 5 | Fused Triton paged-attention kernel | ⬜ |
| 6 | Benchmarking vs. HF baseline and vLLM | ⬜ |

## Model

Development targets **`meta-llama/Llama-3.2-1B-Instruct`**.

The choice is about KV-cache characteristics, not output quality — Qwen's small
models score higher on general benchmarks, but this project measures throughput,
latency, fragmentation, and cache hit rate, never answer quality. What matters:

| | Llama-3.2-1B | Qwen2.5-0.5B | Qwen3-0.6B |
|---|---|---|---|
| Layers | 16 | 24 | 28 |
| Q/KV heads | 32 / 8 (4:1) | 14 / 2 (7:1) | 16 / 8 (2:1) |
| head_dim | 64 | 64 | 128 |
| **KV bytes/token (fp16)** | **32 KB** | **12 KB** | **112 KB** |

At 12 KB/token a 0.5B model fits millions of tokens on an H200, so the block
pool never fills and the preemption and eviction paths — the whole point of
Phases 3 and 4 — never fire under realistic load. Llama 3.2 1B's 32 KB/token
creates real pressure, and its 4:1 GQA / head_dim 64 shape is what reference
paged-attention kernels are written against, which keeps Phase 6 numbers
checkable against published figures.

## Quickstart

Environment setup, including two host-specific gotchas, is in
[SETUP.md](SETUP.md).

```bash
# CPU-only unit tests
pytest

# Phase 0 baseline (pick a free GPU first — shared machine)
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
CUDA_VISIBLE_DEVICES=1 python benchmarks/baseline_hf.py \
    --num-requests 32 --batch-size 8 --max-new-tokens 128
```

## The Phase 0 baseline

`benchmarks/baseline_hf.py` is deliberately naive in exactly the three ways the
rest of the project fixes, so that later phases have something honest to beat:

1. **Static batching** — a batch finishes only when its slowest member does;
   short requests idle while holding memory. Phase 3 fixes this.
2. **Padded contiguous KV** — every sequence is left-padded to the batch's
   longest prompt and KV is allocated across that padded length. The script
   reports the resulting waste as `kv_padding_waste_frac`. Phase 1 fixes this.
3. **No cross-request reuse** — two requests sharing a system prompt each
   prefill it from scratch. Phase 4 fixes this.

Decoding is greedy so later phases can be compared token-for-token, not just
statistically. Metric definitions are shared (`src/minivllm/metrics.py`) so the
baseline and the finished server are measured identically.

## Layout

```
src/minivllm/
    constants.py     model + dtype defaults
    metrics.py       TTFT / TPOT / throughput definitions, shared by all phases
    workloads.py     reproducible request generators (independent, shared-prefix)
benchmarks/
    baseline_hf.py   Phase 0 naive HuggingFace generate() baseline
tests/               pytest suite (CPU-only unless marked `gpu`)
```

## License

MIT
