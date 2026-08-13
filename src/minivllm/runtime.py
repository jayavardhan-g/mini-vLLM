"""Runtime configuration that must be identical across every phase.

Any setting in here changes measured performance without changing what the
code computes. If the Phase 0 baseline and the Phase 6 server disagree on one
of these, the comparison between them is meaningless — so they live in one
place and every entry point calls `configure_torch_runtime()`.

Why the thread count matters (measured on this host, Llama-3.2-1B, H200):

    threads   prefill(387 tok)   decode
    112        10.47 ms          315.27 ms/step      <-- torch default here
     16        10.49 ms            9.63 ms/step
      8        10.49 ms            9.65 ms/step
      1        10.55 ms            9.54 ms/step

A 33x difference on decode, and none on prefill. Single-token decode is a long
chain of tiny CPU-side ops; PyTorch defaults `num_threads` to half the core
count (112 of 224 here) and opens an OpenMP parallel region for each of them.
On a machine shared with other users' jobs, the barrier cost across 112
contended threads dwarfs the actual work. Prefill is unaffected because it is
GPU-bound.

Left at the default, the naive baseline would look ~33x slower than it really
is and every later speedup in this project would be measuring this
misconfiguration rather than paged attention. Hence the default below.

Why the cuDNN SDPA backend is disabled (same host and model):

    generate(), batch 8      cuDNN SDPA on    cuDNN SDPA off
    shape A, first call         11.63 s           3.04 s
    shape B, first call         12.76 s           0.38 s
    shape C, first call         12.79 s           0.35 s
    any shape, repeated          0.34 s           0.33 s

PyTorch's SDPA dispatches to a cuDNN attention backend that builds an execution
plan on the CPU the first time it sees a given shape. Profiling the cold run
attributes 4.18 s of *CPU* time to `aten::_cudnn_attention_forward` across 128
calls, against 462 us of GPU time for the same op; total self-CUDA time is
17.5 ms whether the call is cold or warm. So the GPU work is identical and the
entire penalty is host-side plan construction.

Warming up does not fix it, because the cost is per *shape*, not per process —
and a continuous-batching server changes shape on nearly every iteration by
design. Disabling the cuDNN backend leaves SDPA on flash/mem-efficient kernels,
which build no such plans, and makes new shapes free.
"""

from __future__ import annotations

import torch

#: Comfortably inside the flat region of the table above, without claiming a
#: large share of CPU on a shared machine.
DEFAULT_TORCH_THREADS = 8


def configure_torch_runtime(
    threads: int = DEFAULT_TORCH_THREADS,
    disable_cudnn_sdp: bool = True,
) -> dict[str, int | str | bool]:
    """Apply the shared runtime settings. Returns what was set, for the record.

    The return value is meant to be stashed in `RunMetrics.extra` so any saved
    benchmark result carries the configuration it was produced under.
    """
    torch.set_num_threads(threads)
    # Set explicitly in both directions rather than only disabling: a benchmark
    # must land in the same state regardless of what ran before it in the
    # process, or results depend on execution order.
    torch.backends.cuda.enable_cudnn_sdp(not disable_cudnn_sdp)
    return {
        "torch_num_threads": torch.get_num_threads(),
        "cudnn_sdp_disabled": disable_cudnn_sdp,
        "torch_version": torch.__version__,
    }
