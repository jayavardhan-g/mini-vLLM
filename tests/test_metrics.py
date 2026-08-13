"""Tests for the shared metric definitions.

These are pure-python and need no GPU. They exist because every later phase is
judged against numbers this module computes — if the definitions drift, the
Phase 0 vs Phase 6 comparison silently stops meaning anything.
"""

from __future__ import annotations

import json

import pytest

from mini_vllm.metrics import RequestMetrics, RunMetrics


def make_request(rid: str = "r0", *, arrival=0.0, first=1.0, finish=3.0,
                 prompt_tokens=10, output_tokens=5) -> RequestMetrics:
    return RequestMetrics(
        request_id=rid,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        arrival=arrival,
        first_token=first,
        finish=finish,
    )


class TestRequestMetrics:
    def test_ttft_latency_tpot(self):
        r = make_request(arrival=10.0, first=10.5, finish=12.5, output_tokens=5)
        assert r.ttft == pytest.approx(0.5)
        assert r.latency == pytest.approx(2.5)
        # 5 tokens => 4 inter-token intervals across 2.0s
        assert r.tpot == pytest.approx(2.0 / 4)

    def test_ttft_is_none_when_uninstrumented(self):
        r = make_request(first=None)
        assert r.ttft is None
        assert r.tpot is None
        # latency must still work without first-token instrumentation
        assert r.latency == pytest.approx(3.0)

    @pytest.mark.parametrize("output_tokens", [0, 1])
    def test_tpot_undefined_below_two_tokens(self, output_tokens):
        """One token has no inter-token interval; must not divide by zero."""
        r = make_request(output_tokens=output_tokens)
        assert r.tpot is None


class TestRunMetrics:
    def _run(self) -> RunMetrics:
        return RunMetrics(
            name="test",
            model="fake/model",
            dtype="bfloat16",
            device="H200",
            wall_time=10.0,
            requests=[
                make_request("r0", arrival=0.0, first=1.0, finish=5.0,
                             prompt_tokens=100, output_tokens=50),
                make_request("r1", arrival=0.0, first=2.0, finish=10.0,
                             prompt_tokens=200, output_tokens=50),
            ],
            peak_memory_bytes=2 * 1024**3,
        )

    def test_token_totals(self):
        run = self._run()
        assert run.total_prompt_tokens == 300
        assert run.total_output_tokens == 100

    def test_throughput_uses_wall_time_not_per_request(self):
        """Throughput must reflect concurrency, so it divides by run wall time."""
        s = self._run().summary()
        assert s["output_throughput_tok_s"] == pytest.approx(100 / 10.0)
        assert s["total_throughput_tok_s"] == pytest.approx(400 / 10.0)
        assert s["request_throughput_req_s"] == pytest.approx(2 / 10.0)

    def test_percentiles_present(self):
        s = self._run().summary()
        assert s["ttft_s"]["p50"] == pytest.approx(1.5)
        assert s["latency_s"]["mean"] == pytest.approx(7.5)
        assert s["peak_memory_gb"] == pytest.approx(2.0)

    def test_empty_percentiles_do_not_crash(self):
        run = RunMetrics(name="e", model="m", dtype="bfloat16", device="cpu", wall_time=1.0)
        s = run.summary()
        assert s["ttft_s"] == {}
        assert s["num_requests"] == 0

    def test_extra_fields_surface_in_summary(self):
        run = self._run()
        run.extra["kv_padding_waste_frac"] = 0.42
        assert run.summary()["kv_padding_waste_frac"] == pytest.approx(0.42)

    def test_roundtrips_to_json(self, tmp_path):
        run = self._run()
        path = run.save(tmp_path / "nested" / "out.json")
        loaded = json.loads(path.read_text())
        assert loaded["summary"]["num_requests"] == 2
        assert len(loaded["requests"]) == 2

    def test_render_is_printable(self):
        assert "output tput" in self._run().render()
