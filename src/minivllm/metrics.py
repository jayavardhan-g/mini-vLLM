"""Metric definitions shared by every benchmark in this project.

The Phase 0 baseline and the Phase 6 server benchmarks must be measured the
same way or the comparison is meaningless, so the definitions live here rather
than in any one script.

Timing convention (all times are `time.perf_counter()` values, seconds):
  arrival        request handed to the engine
  first_token    first *output* token available (prefill complete)
  finish         last output token available

  ttft     = first_token - arrival          "time to first token"
  tpot     = (finish - first_token) / (output_tokens - 1)   "time per output token"
  latency  = finish - arrival               end-to-end

Throughput is reported over the *whole run's* wall time, not per request, so
that batching gains show up.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class RequestMetrics:
    """Timings for a single request."""

    request_id: str
    prompt_tokens: int
    output_tokens: int
    arrival: float
    finish: float
    first_token: float | None = None

    @property
    def ttft(self) -> float | None:
        """Time to first token, seconds. None if not instrumented."""
        if self.first_token is None:
            return None
        return self.first_token - self.arrival

    @property
    def latency(self) -> float:
        """End-to-end latency, seconds."""
        return self.finish - self.arrival

    @property
    def tpot(self) -> float | None:
        """Mean time per output token after the first, seconds.

        None when we produced 0 or 1 tokens (no inter-token interval exists)
        or when first-token time was not recorded.
        """
        if self.first_token is None or self.output_tokens < 2:
            return None
        return (self.finish - self.first_token) / (self.output_tokens - 1)


def _percentiles(values: list[float]) -> dict[str, float]:
    """p50/p90/p99 plus mean. Returns an empty dict for an empty input."""
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p99": float(np.percentile(arr, 99)),
    }


@dataclass
class RunMetrics:
    """Aggregate results for one benchmark run."""

    name: str
    model: str
    dtype: str
    device: str
    wall_time: float
    requests: list[RequestMetrics] = field(default_factory=list)
    peak_memory_bytes: int = 0
    #: Free-form per-run detail (batch size, padding waste, cache hit rate, ...).
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def total_prompt_tokens(self) -> int:
        return sum(r.prompt_tokens for r in self.requests)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.requests)

    def summary(self) -> dict[str, Any]:
        """Aggregate view: the numbers we actually compare across phases."""
        ttfts = [r.ttft for r in self.requests if r.ttft is not None]
        tpots = [r.tpot for r in self.requests if r.tpot is not None]
        latencies = [r.latency for r in self.requests]

        wall = self.wall_time or float("nan")
        return {
            "name": self.name,
            "model": self.model,
            "dtype": self.dtype,
            "device": self.device,
            "num_requests": len(self.requests),
            "wall_time_s": self.wall_time,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_output_tokens": self.total_output_tokens,
            # Throughput counts output tokens only: prompt tokens are processed
            # in parallel during prefill and would inflate the number.
            "output_throughput_tok_s": self.total_output_tokens / wall,
            "total_throughput_tok_s": (
                self.total_prompt_tokens + self.total_output_tokens
            ) / wall,
            "request_throughput_req_s": len(self.requests) / wall,
            "ttft_s": _percentiles(ttfts),
            "tpot_s": _percentiles(tpots),
            "latency_s": _percentiles(latencies),
            "peak_memory_gb": self.peak_memory_bytes / 1024**3,
            **self.extra,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary(),
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
            },
            "requests": [asdict(r) for r in self.requests],
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    def render(self) -> str:
        """Human-readable one-screen summary."""
        s = self.summary()
        lines = [
            f"=== {s['name']} ===",
            f"model            : {s['model']} ({s['dtype']}) on {s['device']}",
            f"requests         : {s['num_requests']}",
            f"wall time        : {s['wall_time_s']:.2f} s",
            f"prompt tokens    : {s['total_prompt_tokens']}",
            f"output tokens    : {s['total_output_tokens']}",
            f"output tput      : {s['output_throughput_tok_s']:.1f} tok/s",
            f"request tput     : {s['request_throughput_req_s']:.2f} req/s",
        ]
        for label, key in (("TTFT", "ttft_s"), ("TPOT", "tpot_s"), ("latency", "latency_s")):
            p = s[key]
            if p:
                lines.append(
                    f"{label:<17}: p50 {p['p50'] * 1000:.1f} ms  "
                    f"p90 {p['p90'] * 1000:.1f} ms  p99 {p['p99'] * 1000:.1f} ms"
                )
        lines.append(f"peak GPU memory  : {s['peak_memory_gb']:.2f} GiB")
        for key, value in self.extra.items():
            pretty = f"{value:.3f}" if isinstance(value, float) else str(value)
            lines.append(f"{key:<17}: {pretty}")
        return "\n".join(lines)
