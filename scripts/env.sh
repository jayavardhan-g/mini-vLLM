# Source before installing packages or running benchmarks:
#
#     source scripts/env.sh
#
# Keeps the repo on /data (it is small and belongs in the project tree) while
# sending everything bulky or transient to warm storage.
#
# Why this is not optional on this host:
#
#   * /data/<user> is under a 100 GB project quota with ~18 GB free, so a
#     PyTorch env (10-20 GB) or a build scratch dir does not fit there.
#   * /tmp lives on a root filesystem that is 100% full and shared with other
#     users, so the default TMPDIR fails outright: pip unpacks the ~2.5 GB
#     torch wheel there and dies with "OSError: [Errno 28] No space left on
#     device". Do not clear /tmp — those are other users' files.
#
# HF_HOME is already exported globally on this machine and points at warm
# storage, so model weights need no handling here.

WARM=/mnt/warm_storage/jayavardhan

export TMPDIR="$WARM/tmp"
export PIP_CACHE_DIR="$WARM/tools/pip-cache"

# Where large run artifacts go: Nsight/ncu profiles from the Phase 5 kernel
# work, and anything else too big for the repo. Benchmark result JSON is small
# (~216 bytes/request) and is tracked in git under results/ instead.
export MINI_VLLM_ARTIFACTS="$WARM/mini-vllm-artifacts"

mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$MINI_VLLM_ARTIFACTS"

# Triton's kernel cache is deliberately NOT redirected. It is many small files
# read on every kernel launch, and local disk suits that access pattern better
# than NFS. Measured at 13 MB after Phase 5 — larger than the 1.4 MB estimated
# before the kernel existed, but still small enough for /data's quota. The
# Phase 5 kernel does not autotune, so this grows with distinct launch
# configurations rather than with runs.

echo "mini_vllm env:"
echo "  TMPDIR                = $TMPDIR"
echo "  PIP_CACHE_DIR         = $PIP_CACHE_DIR"
echo "  MINI_VLLM_ARTIFACTS   = $MINI_VLLM_ARTIFACTS"
echo "  HF_HOME               = ${HF_HOME:-<unset>}"
echo "  triton cache          = ${HOME}/.triton (local, intentional)"
