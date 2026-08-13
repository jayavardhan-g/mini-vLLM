# Setup

## Environment

| | |
|---|---|
| Conda env name | `vllmmini` |
| Env path | `/mnt/warm_storage/jayavardhan/tools/conda-envs/vllmmini` |
| Python | 3.11 |
| CUDA (driver) | 13.0, driver 580.173.02 |
| PyTorch wheels | `cu128` index |
| GPU | 1× NVIDIA H200 (143 GB) — see "Picking a GPU" |

### Recreating it

```bash
source /mnt/warm_storage/jayavardhan/tools/miniforge3/etc/profile.d/conda.sh

# NOTE: created with -p, not -n. See "Why not the default env dir" below.
mamba create -y -p /mnt/warm_storage/jayavardhan/tools/conda-envs/vllmmini python=3.11
conda activate /mnt/warm_storage/jayavardhan/tools/conda-envs/vllmmini

# See "Machine gotchas" — these two exports are required on this host.
export TMPDIR=/mnt/warm_storage/jayavardhan/tmp
export PIP_CACHE_DIR=/mnt/warm_storage/jayavardhan/tools/pip-cache

pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
```

Triton ships bundled with the PyTorch Linux wheels — it is not installed separately.

## Machine gotchas

Two host-specific constraints that will otherwise bite you, both discovered the
hard way during Phase 0 setup:

1. **`/tmp` is on a full root filesystem.** `/` is at 100% (a few hundred MB
   free of 1.8 TB) and is shared with other users. pip unpacks the ~2.5 GB
   torch wheel into `$TMPDIR`, so a default install fails with
   `OSError: [Errno 28] No space left on device`. Always export `TMPDIR` to
   warm storage before installing. Do not clear `/tmp` — those are other
   users' files.

2. **`/data/jayavardhan` has a 100 GB quota** (~18 GB free). The conda default
   `envs_dirs` points there, and a PyTorch env is 10–20 GB, so the env lives on
   `/mnt/warm_storage` (151 TB free) instead — which is also where `HF_HOME`
   already points. Project *source* stays on `/data`; only the env, caches, and
   large run artifacts go to warm storage.

3. **PyTorch's default thread count is catastrophic for decode here.** This box
   has 224 cores, so torch defaults `num_threads` to 112. Measured on
   Llama-3.2-1B / H200:

   | threads | prefill (387 tok) | decode |
   |---|---|---|
   | 112 (default) | 10.47 ms | **315.27 ms/step** |
   | 16 | 10.49 ms | 9.63 ms/step |
   | 8 | 10.49 ms | 9.65 ms/step |
   | 1 | 10.55 ms | 9.54 ms/step |

   A 33× difference on decode and none on prefill: single-token decode is a
   chain of tiny CPU-side ops, and opening an OpenMP region across 112
   contended threads costs far more than the work. Everything in this project
   calls `mini_vllm.runtime.configure_torch_runtime()` (default 8 threads) so
   the baseline and later phases are measured under identical conditions. Left
   at the default, every speedup this project reports would really be a
   measurement of this misconfiguration.

## Model weights

Phase 0 develops against `meta-llama/Llama-3.2-1B-Instruct` (gated). The host's
`HF_HOME` (`/mnt/warm_storage/jayavardhan/tools/huggingface`) already holds a
token with Meta gated access. If a download 403s, re-accept the license on the
model's HF page.

## Picking a GPU

This is a shared 8×H200 box. Check before launching, and set the device
explicitly rather than defaulting to GPU 0:

```bash
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
CUDA_VISIBLE_DEVICES=<free-index> python benchmarks/baseline_hf.py
```

## Running

```bash
conda activate /mnt/warm_storage/jayavardhan/tools/conda-envs/vllmmini

pytest                                    # CPU-only unit tests
CUDA_VISIBLE_DEVICES=1 python benchmarks/baseline_hf.py --num-requests 32
```
