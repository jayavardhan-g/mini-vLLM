"""Test-suite setup: import path and a polite thread count.

Thread limiting is not just tidiness. This is a shared machine, and torch
defaults to half the core count (112 of 224 here), which both slows the suite
down under contention and takes CPU from other users' jobs. The tests do only
small tensor work, so a handful of threads is plenty. See `mini_vllm.runtime`
for the measurement behind this.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Must be set before torch is imported to take effect on its OpenMP pool.
os.environ.setdefault("OMP_NUM_THREADS", "4")

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
