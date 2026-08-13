"""Tests for shared runtime configuration.

The thread count is a measurement-validity setting, not a tuning knob: torch's
default on this host makes decode ~33x slower, which would silently inflate
every speedup this project reports. These tests guard the default and the
record-keeping that makes a saved result self-describing.
"""

from __future__ import annotations

import torch

from mini_vllm.runtime import DEFAULT_TORCH_THREADS, configure_torch_runtime


def test_default_is_inside_the_measured_flat_region():
    """Measured on this host: <=16 threads gives ~9.6ms decode, 112 gives ~315ms."""
    assert 1 <= DEFAULT_TORCH_THREADS <= 16


def test_configure_applies_thread_count():
    original = torch.get_num_threads()
    try:
        configure_torch_runtime(4)
        assert torch.get_num_threads() == 4
    finally:
        torch.set_num_threads(original)


def test_configure_reports_what_it_set():
    original = torch.get_num_threads()
    try:
        cfg = configure_torch_runtime(2)
        # A saved benchmark must carry the config it was produced under.
        assert cfg["torch_num_threads"] == 2
        assert cfg["cudnn_sdp_disabled"] is True
        assert cfg["torch_version"] == torch.__version__
    finally:
        torch.set_num_threads(original)


def test_cudnn_sdp_disabled_by_default():
    """cuDNN's SDPA backend costs ~12s of host-side plan building per new shape.

    A continuous-batching server changes shape almost every iteration, so this
    must default to off or Phase 3+ pays the cost continuously.
    """
    original = (torch.get_num_threads(), torch.backends.cuda.cudnn_sdp_enabled())
    try:
        configure_torch_runtime()
        assert torch.backends.cuda.cudnn_sdp_enabled() is False
    finally:
        torch.set_num_threads(original[0])
        torch.backends.cuda.enable_cudnn_sdp(original[1])


def test_cudnn_sdp_can_be_kept_for_comparison():
    original = (torch.get_num_threads(), torch.backends.cuda.cudnn_sdp_enabled())
    try:
        cfg = configure_torch_runtime(disable_cudnn_sdp=False)
        assert cfg["cudnn_sdp_disabled"] is False
        assert torch.backends.cuda.cudnn_sdp_enabled() is True
    finally:
        torch.set_num_threads(original[0])
        torch.backends.cuda.enable_cudnn_sdp(original[1])


def test_default_argument_is_the_shared_default():
    original = torch.get_num_threads()
    try:
        cfg = configure_torch_runtime()
        assert cfg["torch_num_threads"] == DEFAULT_TORCH_THREADS
    finally:
        torch.set_num_threads(original)
