"""HTTP front end, driven against the exact oracle instead of a GPU.

The thing that can go wrong in this layer is not numerics — it is bookkeeping
between the event loop and a single-threaded engine: a request whose future is
never resolved, a rejection that escapes as a 500, a client that hangs up and
leaves its blocks allocated forever. None of that needs weights to test, and
testing it on a GPU would hide it behind four minutes of model loading.

So these tests mount the real FastAPI app over `ChainEngine` from
`test_prefix_cache_oracle` — the real scheduler, block table, allocator and
radix tree, with the model replaced by a hash chain whose output is known
exactly. A response body can therefore be checked against `reference()` with no
tolerance at all: if the HTTP layer ever reorders, drops or crosses requests,
the tokens are simply wrong.

Runs in seconds on CPU: `pytest -m "not gpu" tests/test_server.py`.
"""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from test_prefix_cache_oracle import VOCAB, ChainEngine, reference

from mini_vllm.scheduler import SchedulerConfig
from mini_vllm.server import EngineLoop, _sse, build_app, warmup

BLOCK_SIZE = 16


class ServerEngine(ChainEngine):
    """`ChainEngine` with the two members the server expects of an engine."""

    def add_request(self, request_id: str, prompt_token_ids: list[int], max_new_tokens: int):
        return self.add(request_id, prompt_token_ids, max_new_tokens)

    @property
    def cache_stats(self):
        return self.prefix_cache.stats if self.prefix_cache else None


class ChainTokenizer:
    """Whitespace-separated integers, so a prompt string *is* its token ids.

    Deliberately trivial: what is under test is the server, and a real
    tokenizer would put an encoding step between the assertion and the oracle.
    """

    eos_token_id = None

    def encode(self, text: str) -> list[int]:
        return [int(part) % VOCAB for part in text.split()]

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(str(int(t)) for t in token_ids)


def prompt_of(token_ids: list[int]) -> str:
    return " ".join(str(t) for t in token_ids)


def make_client(num_blocks: int = 64, **config) -> tuple[TestClient, ServerEngine]:
    engine = ServerEngine(
        num_blocks=num_blocks,
        block_size=BLOCK_SIZE,
        config=SchedulerConfig(**config) if config else None,
    )
    return TestClient(build_app(engine, ChainTokenizer(), model_name="chain-oracle")), engine


def test_generate_returns_exactly_what_the_oracle_would():
    """The HTTP path computes the same tokens as no server at all."""
    client, _ = make_client()
    prompt = [7, 11, 13, 42]
    with client:
        response = client.post(
            "/generate", json={"prompt": prompt_of(prompt), "max_tokens": 20}
        )
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == " ".join(str(t) for t in reference(prompt, 20))
    assert body["output_tokens"] == 20
    assert body["prompt_tokens"] == len(prompt)
    assert body["finish_reason"] == "length"
    assert body["ttft"] > 0 and body["latency"] >= body["ttft"]


def test_concurrent_requests_share_iterations_and_stay_uncrossed():
    """The point of the loop: many waiters, one engine, no mixed-up answers.

    `max_running > 1` is the load-bearing assertion. A server that awaited each
    request to completion before admitting the next would pass every
    correctness check here and deliver none of the batching.
    """
    client, engine = make_client(num_blocks=256)
    prompts = [[i, i + 1, i + 2, i + 3, i + 4] for i in range(8)]

    with client, ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        responses = list(
            pool.map(
                lambda p: client.post(
                    "/generate", json={"prompt": prompt_of(p), "max_tokens": 24}
                ),
                prompts,
            )
        )

    for prompt, response in zip(prompts, responses):
        assert response.status_code == 200
        assert response.json()["text"] == " ".join(str(t) for t in reference(prompt, 24))
    assert engine.scheduler.stats.max_running > 1


def test_oversized_prompt_is_a_413_and_the_server_keeps_serving():
    """Admission rejects it; the client learns why and the loop survives."""
    client, _ = make_client(max_num_batched_tokens=64)
    with client:
        rejected = client.post(
            "/generate", json={"prompt": prompt_of(list(range(200))), "max_tokens": 4}
        )
        assert rejected.status_code == 413
        assert "max_num_batched_tokens" in rejected.json()["detail"]

        # The rejection must not have left half-submitted state behind.
        ok = client.post("/generate", json={"prompt": "1 2 3", "max_tokens": 4})
        assert ok.status_code == 200
        assert client.get("/health").json()["status"] == "ok"


def test_prompt_too_large_for_the_pool_is_also_a_413():
    """The other admission rule: needs more blocks than the pool will ever have."""
    client, _ = make_client(num_blocks=8)
    with client:
        response = client.post(
            "/generate", json={"prompt": prompt_of(list(range(100))), "max_tokens": 100}
        )
    assert response.status_code == 413
    assert "blocks" in response.json()["detail"]


def test_empty_prompt_is_rejected_not_queued():
    client, engine = make_client()
    with client:
        response = client.post("/generate", json={"prompt": "   ", "max_tokens": 4})
        assert response.status_code == 400
        assert not engine.scheduler.has_unfinished_requests()


def test_duplicate_request_id_is_refused():
    """Two in-flight requests under one id would collide in the pending map."""
    client, _ = make_client(num_blocks=256)
    with client, ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(
                client.post,
                "/generate",
                json={"prompt": "5 6 7", "max_tokens": 64, "request_id": "dup"},
            )
            for _ in range(2)
        ]
        codes = sorted(f.result().status_code for f in futures)
    # Whichever lost the race got a 409; nothing 500s and nothing hangs.
    assert codes in ([200, 200], [200, 409]), codes


def test_stats_reports_the_pool_and_the_scheduler():
    client, engine = make_client()
    with client:
        client.post("/generate", json={"prompt": "1 2 3", "max_tokens": 8})
        stats = client.get("/stats").json()
    assert stats["total_blocks"] == engine.allocator.num_blocks
    assert stats["scheduler"]["num_finished"] == 1
    assert stats["iterations"] >= 8
    assert stats["prefix_cache"] is not None


def sse_frames(response) -> list[dict | str]:
    """Parse an SSE body into its payloads, keeping `[DONE]` as a marker."""
    out: list[dict | str] = []
    for line in response.text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :]
        out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


def test_stream_deltas_concatenate_to_the_non_streamed_text():
    """The streamed text and the buffered text must be the same string.

    This is the assertion that makes streaming trustworthy. Deltas are produced
    by decoding the accumulated output and emitting the suffix, so a bug in that
    accounting shows up here as a dropped or duplicated fragment rather than as
    a plausible-looking response nobody checks.
    """
    client, _ = make_client(num_blocks=256)
    prompt = [3, 5, 7]
    with client:
        buffered = client.post(
            "/generate", json={"prompt": prompt_of(prompt), "max_tokens": 16}
        ).json()
        streamed = client.post(
            "/generate", json={"prompt": prompt_of(prompt), "max_tokens": 16, "stream": True}
        )

    assert streamed.status_code == 200
    assert streamed.headers["content-type"].startswith("text/event-stream")
    frames = sse_frames(streamed)

    assert frames[-1] == "[DONE]"
    final = frames[-2]
    deltas = frames[:-2]
    assert "".join(f["text"] for f in deltas) == buffered["text"]
    assert [f["index"] for f in deltas] == list(range(len(deltas)))
    assert final["done"] is True
    assert final["output_tokens"] == 16
    assert final["finish_reason"] == "length"
    # The oracle, independently of either response body.
    assert buffered["text"] == " ".join(str(t) for t in reference(prompt, 16))


@pytest.mark.asyncio
async def test_stream_delivers_tokens_before_the_request_finishes():
    """Otherwise it is a buffered response wearing an SSE content type."""
    engine = ServerEngine(num_blocks=256, block_size=BLOCK_SIZE)
    loop = EngineLoop(engine)
    loop.start()
    submission = loop.submit("s0", [1, 2, 3], 64, stream=True)

    first = await asyncio.wait_for(submission.queue.get(), timeout=5)
    assert first is not None
    assert submission.request.finish_time is None, "it had already finished"
    assert len(submission.request.output_token_ids) < 64

    loop.cancel("s0")
    await loop.stop()


@pytest.mark.asyncio
async def test_a_stream_abandoned_mid_flight_is_aborted():
    """A client that hangs up mid-stream must not leave the request decoding.

    Same requirement as the non-streaming path, but reached differently: the
    generator is closed rather than a future cancelled, so the cleanup has to
    live in the generator's `finally`.
    """
    # Room for a request far longer than the test lets it run, so that it is
    # unambiguously still in flight when the client disappears.
    engine = ServerEngine(num_blocks=4096, block_size=BLOCK_SIZE)
    loop = EngineLoop(engine)
    loop.start()
    submission = loop.submit("s1", list(range(20)), 20_000, stream=True)
    await asyncio.wait_for(submission.queue.get(), timeout=5)

    stream = _sse(loop, submission, ChainTokenizer(), "s1", engine)
    await stream.asend(None)  # start it, consume one frame
    await stream.aclose()  # the client goes away

    assert not engine.scheduler.has_unfinished_requests()
    assert loop.num_pending == 0
    engine.allocator.check_invariants()
    await loop.stop()


class DisconnectsAfter:
    """A stand-in for the HTTP request that reports a hang-up after N polls."""

    def __init__(self, polls: int) -> None:
        self.polls = polls
        self.calls = 0

    async def is_disconnected(self) -> bool:
        self.calls += 1
        return self.calls > self.polls


@pytest.mark.asyncio
async def test_a_disconnected_client_stops_the_work_it_asked_for():
    """The poll, not the generator's cleanup, is what actually stops decoding.

    Closing the generator by hand — the way `test_a_stream_abandoned_mid_flight`
    does — passed against a server that ran a hung-up client's request to its
    full token limit, because on a real disconnect nothing closed the generator
    at all. Measured against a live uvicorn: 12 s of decoding for a client that
    had gone, until the request was polled for explicitly.
    """
    engine = ServerEngine(num_blocks=4096, block_size=BLOCK_SIZE)
    loop = EngineLoop(engine)
    loop.start()
    submission = loop.submit("bye", [1, 2, 3], 400, stream=True)
    http_request = DisconnectsAfter(polls=3)

    frames = [
        f
        async for f in _sse(
            loop, submission, ChainTokenizer(), "bye", engine, http_request
        )
    ]

    # Stopped within a few tokens of the hang-up, not at the token limit.
    assert len(submission.request.output_token_ids) <= 10
    assert not engine.scheduler.has_unfinished_requests()
    assert loop.num_pending == 0
    engine.allocator.check_invariants()
    # It still terminates the stream properly rather than just stopping.
    assert frames[-1] == "data: [DONE]\n\n"
    assert json.loads(frames[-2][len("data: ") :])["error"] == "aborted"
    await loop.stop()


@pytest.mark.asyncio
async def test_a_dead_loop_ends_the_stream_in_band():
    """A stream that simply stops is indistinguishable from a completed one."""
    engine = ExplodingEngine(num_blocks=64, block_size=BLOCK_SIZE)
    loop = EngineLoop(engine)
    loop.start()
    submission = loop.submit("s2", [1, 2, 3], 8, stream=True)

    frames = []
    async for frame in _sse(loop, submission, ChainTokenizer(), "s2", engine):
        frames.append(frame)
    payloads = [
        f[len("data: ") :].strip() for f in frames if f.startswith("data: ")
    ]
    assert payloads[-1] == "[DONE]"
    last = json.loads(payloads[-2])
    assert last["done"] is True
    assert "kernel launch failed" in last["error"]
    submission.future.exception()  # retrieved, so asyncio does not warn on GC
    await loop.stop()


class SplitCodepointTokenizer(ChainTokenizer):
    """A tokenizer whose tokens split a multi-byte character down the middle.

    Two token ids together decode to "é"; the first alone decodes to the
    replacement character, exactly as a real byte-pair tokenizer does when a
    codepoint straddles a token boundary.
    """

    def decode(self, token_ids: list[int]) -> str:
        raw = bytes(0xC3 if i % 2 == 0 else 0xA9 for i in range(len(token_ids)))
        return raw.decode("utf-8", errors="replace")


@pytest.mark.asyncio
async def test_a_codepoint_split_across_tokens_is_not_emitted_broken():
    """Decoding one token at a time would emit U+FFFD and then a duplicate.

    The frame is held back until the codepoint completes, so what the client
    concatenates is the real text rather than a replacement character followed
    by the character it was standing in for.
    """
    engine = ServerEngine(num_blocks=256, block_size=BLOCK_SIZE)
    loop = EngineLoop(engine)
    loop.start()
    tokenizer = SplitCodepointTokenizer()
    submission = loop.submit("utf8", [1, 2, 3], 4, stream=True)

    frames = [f async for f in _sse(loop, submission, tokenizer, "utf8", engine)]
    deltas = [
        json.loads(f[len("data: ") :])["text"]
        for f in frames
        if f.startswith("data: ") and '"text"' in f
    ]
    assert "".join(deltas) == "éé"
    assert "�" not in "".join(deltas)
    # Four tokens, two characters: two of the four frames were held back.
    assert len(deltas) == 2
    await loop.stop()


def test_warmup_leaves_no_trace():
    """The throwaway request must not show up in the pool, the stats or the cache.

    A warmup that leaked blocks would shrink the pool by a little on every
    restart, and one that left its counters behind would make the first /stats
    of a fresh server a lie.
    """
    engine = ServerEngine(num_blocks=64, block_size=BLOCK_SIZE)
    warmup(engine)

    assert engine.allocator.num_free_blocks == engine.allocator.num_blocks
    assert engine.scheduler.stats.num_finished == 0
    assert engine.scheduler.stats.num_iterations == 0
    assert engine.cache_stats.num_blocks_cached == 0
    assert not engine.scheduler.has_unfinished_requests()
    engine.allocator.check_invariants()


# --- the loop itself, without HTTP in the way ---------------------------------


class ExplodingEngine(ServerEngine):
    def step(self):
        raise RuntimeError("kernel launch failed")


@pytest.mark.asyncio
async def test_engine_failure_wakes_every_waiter():
    """A dead loop must fail pending requests, not leave them awaiting forever.

    This is the failure mode that looks like a hang in production, so it is
    asserted directly rather than through a client that would time out.
    """
    engine = ExplodingEngine(num_blocks=64, block_size=BLOCK_SIZE)
    loop = EngineLoop(engine)
    loop.start()
    future = loop.submit("r0", [1, 2, 3], 4).future

    with pytest.raises(RuntimeError, match="kernel launch failed"):
        await asyncio.wait_for(future, timeout=5)

    assert not loop.alive
    assert isinstance(loop.failure, RuntimeError)
    # And a request arriving after the death is refused rather than accepted.
    with pytest.raises(RuntimeError):
        loop.submit("r1", [1, 2, 3], 4)
    await loop.stop()


@pytest.mark.asyncio
async def test_cancelling_a_waiter_frees_its_blocks():
    """A client that hangs up must not strand its KV blocks in the pool.

    Without the abort, the sequence would keep decoding to its token limit with
    nobody waiting for it — and on a full pool, preempt requests that do have a
    caller.
    """
    # A pool big enough to admit a request far longer than this test will let
    # it run: it has to still be in flight when the client disappears, or
    # "it is gone afterwards" would prove nothing about abort.
    engine = ServerEngine(num_blocks=4096, block_size=BLOCK_SIZE)
    loop = EngineLoop(engine)
    loop.start()
    future = loop.submit("gone", list(range(40)), 20_000).future

    # Let it get scheduled and take blocks before the client disappears.
    while engine.allocator.num_free_blocks == engine.allocator.num_blocks:
        await asyncio.sleep(0.01)
    in_flight = engine.allocator.num_free_blocks

    future.cancel()
    loop.cancel("gone")

    # Synchronous: `cancel` aborts in the caller's turn, so there is no window
    # in which the engine is still decoding for a caller that has gone away.
    assert not engine.scheduler.has_unfinished_requests()
    assert engine.allocator.num_free_blocks > in_flight
    assert loop.num_pending == 0
    engine.allocator.check_invariants()
    await loop.stop()


@pytest.mark.asyncio
async def test_finished_requests_leave_no_pending_state():
    """The pending map must return to empty, request after request.

    Invisible in every response body — a stale entry still resolves the right
    future — but it grows for the life of the process, and a caller reusing a
    request id would collide with a ghost.
    """
    engine = ServerEngine(num_blocks=128, block_size=BLOCK_SIZE)
    loop = EngineLoop(engine)
    loop.start()
    for i in range(5):
        await asyncio.wait_for(loop.submit(f"r{i}", [i, i + 1, i + 2], 6).future, timeout=5)
        assert loop.num_pending == 0
    await loop.stop()


@pytest.mark.asyncio
async def test_a_rejected_request_id_can_be_retried():
    """Admission failing must not consume the id it refused.

    A caller supplying its own id, told 413, shrinks the prompt and retries
    under the same id. If the rejection had registered anything, that retry
    would come back 409 forever.
    """
    engine = ServerEngine(
        num_blocks=128,
        block_size=BLOCK_SIZE,
        config=SchedulerConfig(max_num_batched_tokens=64),
    )
    loop = EngineLoop(engine)
    loop.start()
    with pytest.raises(Exception):
        loop.submit("retried", list(range(200)), 4)
    assert loop.num_pending == 0

    result = await asyncio.wait_for(loop.submit("retried", [1, 2, 3], 5).future, timeout=5)
    assert result.output_token_ids == reference([1, 2, 3], 5)
    await loop.stop()


@pytest.mark.asyncio
async def test_loop_idles_without_spinning():
    """With nothing queued the loop must block on the event, not burn a core."""
    engine = ServerEngine(num_blocks=64, block_size=BLOCK_SIZE)
    loop = EngineLoop(engine)
    loop.start()
    await asyncio.sleep(0.05)
    assert loop.num_iterations == 0
    assert loop.alive

    result = await asyncio.wait_for(loop.submit("r0", [1, 2, 3], 5).future, timeout=5)
    assert result.output_token_ids == reference([1, 2, 3], 5)
    await loop.stop()
