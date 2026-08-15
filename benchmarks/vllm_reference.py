"""Phase 6, part two: this server against real vLLM, over HTTP, same client.

Every other benchmark here compares us against a naive baseline we wrote. This
one compares us against the production system this project is a small model of,
which is the only measurement that says whether the architecture was implemented
or merely described.

**Both arms are measured by this one client.** Not by vLLM's benchmark script
against ours, and not by two harnesses that agree in principle: the same
asyncio client sends the same prompts to two HTTP servers, streams both, and
times both from the moment it called `send`. TTFT means the same thing on both
sides because one piece of code defines it. The only per-arm difference is the
request body and the shape of an SSE frame, which is what `Adapter` isolates.

**Both servers stay up for the whole run, and rounds alternate between them.**
An idle server occupies GPU memory but no SMs, so the arm under test has the
card to itself while the other waits. That buys paired rounds — the statistic
every benchmark in this project reports, because absolute throughput on this
shared box drifts by ~1.5x with other users' jobs — without paying a
five-minute model load per round. Their memory pools must both fit: give vLLM
`--gpu-memory-utilization 0.35` and there is room for ours besides.

**Neither arm is forced to a fixed output length.** Both run the same model
greedily on the same prompts and both stop at EOS, so they produce nearly the
same number of tokens for the same reason; the throughput denominators are the
tokens each arm actually delivered, recorded per round so any divergence is
visible rather than assumed away. This is a different choice from
`serving.py`, where the baseline had to be forced because a static batcher's
wall time is set by its slowest member.

What this cannot show: vLLM is doing more than we are — chunked prefill, CUDA
graphs, a fused prefill kernel, a scheduler tuned over years. A gap here is the
size of what is left to build, not a defect. The number to read is the ratio,
and the honest expectation is that we are slower.

Run it (see SETUP.md; vLLM lives in its own env):

    # terminal 1 — ours
    CUDA_VISIBLE_DEVICES=7 python -m mini_vllm.server --port 8000

    # terminal 2 — vLLM, same card, smaller memory pool so both fit
    CUDA_VISIBLE_DEVICES=7 $VLLM_PY -m vllm.entrypoints.openai.api_server \
        --model meta-llama/Llama-3.2-1B-Instruct --port 8001 \
        --gpu-memory-utilization 0.35

    # terminal 3
    python benchmarks/vllm_reference.py --repeats 5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import httpx  # noqa: E402

from mini_vllm.constants import DEFAULT_MODEL  # noqa: E402
from mini_vllm.metrics import RequestMetrics, RunMetrics  # noqa: E402
from mini_vllm.workloads import independent_prompts  # noqa: E402


@dataclass
class Adapter:
    """Everything that differs between the two HTTP APIs, and nothing else."""

    name: str
    path: str
    body: Callable[[str, int, str], dict]
    #: Returns the text delta in an SSE payload, or None if it carries no text.
    delta: Callable[[dict], str | None]


def mini_body(prompt: str, max_tokens: int, model: str) -> dict:
    return {"prompt": prompt, "max_tokens": max_tokens, "stream": True}


def mini_delta(payload: dict) -> str | None:
    # The final frame carries usage rather than text; it is counted by the
    # client's own token tally, not trusted from the server.
    return None if payload.get("done") else payload.get("text")


def openai_body(prompt: str, max_tokens: int, model: str) -> dict:
    return {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "stream": True,
        # Greedy, so both arms make the same choices for the same reason.
        "temperature": 0.0,
    }


def openai_delta(payload: dict) -> str | None:
    choices = payload.get("choices") or []
    return choices[0].get("text") if choices else None


ADAPTERS = {
    "mini": Adapter("mini-vllm", "/generate", mini_body, mini_delta),
    "vllm": Adapter("vllm", "/v1/completions", openai_body, openai_delta),
}


async def one_request(
    client: httpx.AsyncClient,
    adapter: Adapter,
    url: str,
    request_id: str,
    prompt: str,
    max_tokens: int,
    model: str,
    prompt_tokens: int,
    tokenizer: Any,
) -> RequestMetrics:
    """Stream one request, timing it from submission the way `metrics` defines.

    Timed client-side: a frame arriving is what a caller actually waits for, and
    it is the one definition available identically on both arms.

    Output length is *not* taken from either server's own accounting, nor from
    the number of frames — both servers hold a frame back when a codepoint
    straddles a token boundary, and they need not agree on when. The completed
    text is re-tokenized here instead, so the throughput denominator is one
    definition applied to both arms.
    """
    arrival = time.perf_counter()
    first_token: float | None = None
    chunks: list[str] = []

    async with client.stream(
        "POST", url + adapter.path, json=adapter.body(prompt, max_tokens, model)
    ) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            raw = line[len("data: ") :].strip()
            if raw == "[DONE]":
                break
            text = adapter.delta(json.loads(raw))
            if not text:
                continue
            if first_token is None:
                first_token = time.perf_counter()
            chunks.append(text)

    return RequestMetrics(
        request_id=request_id,
        prompt_tokens=prompt_tokens,
        output_tokens=len(tokenizer.encode("".join(chunks), add_special_tokens=False)),
        arrival=arrival,
        finish=time.perf_counter(),
        first_token=first_token,
    )


async def run_arm(
    adapter: Adapter, url: str, requests: list, max_tokens: int, model: str, tokenizer
) -> RunMetrics:
    """One round against one server: all requests submitted at once."""
    prompt_tokens = [len(tokenizer.encode(r.prompt)) for r in requests]

    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0)) as client:
        start = time.perf_counter()
        results = await asyncio.gather(
            *[
                one_request(
                    client, adapter, url, r.request_id, r.prompt, max_tokens, model, n,
                    tokenizer,
                )
                for r, n in zip(requests, prompt_tokens)
            ]
        )
        wall = time.perf_counter() - start

    return RunMetrics(
        name=adapter.name,
        model=model,
        dtype="bfloat16",
        device="cuda",
        wall_time=wall,
        requests=list(results),
        extra={"endpoint": url + adapter.path},
    )


async def wait_until_ready(url: str, path: str, timeout: float = 900.0) -> None:
    deadline = time.perf_counter() + timeout
    async with httpx.AsyncClient(timeout=5.0) as client:
        while time.perf_counter() < deadline:
            try:
                if (await client.get(url + path)).status_code == 200:
                    return
            except Exception:  # noqa: BLE001 - not up yet is the normal case
                pass
            await asyncio.sleep(3.0)
    raise SystemExit(f"{url}{path} did not become ready within {timeout:.0f}s")


async def main_async(args) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    requests = independent_prompts(
        args.num_requests, max_new_tokens=args.max_new_tokens, seed=args.seed
    )

    await wait_until_ready(args.mini_url, "/health")
    await wait_until_ready(args.vllm_url, "/health")

    # Discarded round. Both arms compile kernels and touch fresh shapes on their
    # first request — ours measurably (17 s on a cold server, see the README),
    # vLLM through its own JIT paths — and neither is what this measures. It
    # also leaves both prefix caches warm on the same prompts, so round 1 does
    # not hand one arm a cold cache and the other a warm one.
    if args.warmup:
        for arm in ("vllm", "mini"):
            url = args.mini_url if arm == "mini" else args.vllm_url
            await run_arm(
                ADAPTERS[arm], url, requests, args.max_new_tokens, args.model, tokenizer
            )
        print("  warm-up round discarded", flush=True)

    ratios: list[float] = []
    mini_runs: list[RunMetrics] = []
    vllm_runs: list[RunMetrics] = []

    for r in range(args.repeats):
        # Alternate which arm goes first, so a warm-up or a cool-down effect
        # cannot land on the same arm every round.
        mini_first = r % 2 == 0
        order = ["mini", "vllm"] if mini_first else ["vllm", "mini"]
        runs = {}
        for arm in order:
            url = args.mini_url if arm == "mini" else args.vllm_url
            runs[arm] = await run_arm(
                ADAPTERS[arm], url, requests, args.max_new_tokens, args.model, tokenizer
            )

        m, v = runs["mini"].summary(), runs["vllm"].summary()
        ratio = m["output_throughput_tok_s"] / v["output_throughput_tok_s"]
        ratios.append(ratio)
        mini_runs.append(runs["mini"])
        vllm_runs.append(runs["vllm"])
        print(
            f"  round {r + 1}/{args.repeats}"
            f"  vllm {v['output_throughput_tok_s']:7.1f}"
            f"  ours {m['output_throughput_tok_s']:7.1f} tok/s"
            f"  ratio {ratio:5.2f}x"
            f"  (tokens {v['total_output_tokens']} vs {m['total_output_tokens']})",
            flush=True,
        )

    median = statistics.median(ratios)
    # Report the detail of the round whose ratio *is* the median, rather than
    # aggregating across rounds measured under different host loads.
    middle = sorted(range(len(ratios)), key=lambda i: ratios[i])[len(ratios) // 2]

    print(f"\nmedian paired ratio (ours / vllm): {median:.2f}x")
    for label, run in (("vllm", vllm_runs[middle]), ("ours", mini_runs[middle])):
        s = run.summary()
        print(
            f"  {label:5s} {s['output_throughput_tok_s']:7.1f} tok/s"
            f"  {s['request_throughput_req_s']:5.2f} req/s"
            f"  ttft p50 {s['ttft_s']['p50'] * 1000:7.1f} ms"
            f"  latency p99 {s['latency_s']['p99'] * 1000:8.1f} ms"
        )

    payload = {
        "median_ratio_ours_over_vllm": median,
        "ratios": ratios,
        "num_requests": args.num_requests,
        "max_new_tokens": args.max_new_tokens,
        "vllm": [r.summary() for r in vllm_runs],
        "ours": [r.summary() for r in mini_runs],
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--mini-url", default="http://127.0.0.1:8000")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8001")
    parser.add_argument("--num-requests", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--no-warmup",
        dest="warmup",
        action="store_false",
        help="skip the discarded first round (it exists to keep first-request "
        "kernel compilation out of the measurement on both arms)",
    )
    parser.add_argument("--output", default="results/vllm_reference.json")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
