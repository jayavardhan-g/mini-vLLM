"""HTTP front end: a thin asyncio wrapper over the synchronous engine.

The engine is single-threaded by design — `step()` runs one forward pass over
whatever the scheduler admitted, and every invariant in the block pool and the
prefix cache assumes exactly one caller. Nothing here makes it concurrent. The
concurrency this file adds is entirely in *waiting*: many HTTP handlers can be
suspended on their own request at once while a single background task drives
`step()` in a loop and wakes each handler as its request finishes.

Why that is safe without a lock: handlers and the loop are coroutines on one
event loop, and `EngineLoop.run` never awaits *inside* a step. A handler's
`add_request` can therefore only interleave between steps, which is precisely
where the scheduler documents it as safe.

Two things this layer must not get wrong, both learned the hard way elsewhere
in the project:

* `configure_torch_runtime()` has to run before the first forward pass or decode
  is 33x slower (see `mini_vllm.runtime`). A server that forks or spawns workers
  can silently lose it, so `main()` runs uvicorn with a single in-process worker
  and configures the runtime before the model is built.
* Admission *rejects* prompts that can never be scheduled, by raising
  `RequestTooLargeError`. Over HTTP that has to be a 4xx with the reason in the
  body, not a traceback and a 500.

Streaming (`{"stream": true}`) rides the same loop without the engine growing a
per-token callback for it. `step()`'s return value is the contract every
benchmark depends on, and widening it to serve the front end would couple the
two; instead the loop reads each request's own `output_token_ids`, which is what
that return value is derived from anyway, and pushes whatever is new onto the
caller's queue.

A hung-up client is polled for explicitly rather than inferred from the
generator being closed — measured on a live server, nothing closed it, and the
request decoded to its token limit for a caller that had gone. See `_sse`.

The module imports no torch at module scope: `build_app` takes an engine and a
tokenizer, so the routing and lifecycle can be tested on CPU with stubs, in the
same spirit as `tests/test_prefix_cache_oracle.py`. Torch arrives only inside
`load_engine`, which the CLI calls.

Run it:
    python -m mini_vllm.server --port 8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .constants import DEFAULT_BLOCK_SIZE, DEFAULT_MODEL
from .scheduler import RequestTooLargeError

#: Sent when the engine loop has died. Every subsequent request fails with it
#: rather than hanging forever on a future nothing will ever resolve.
LOOP_DEAD = "engine loop is not running; the server must be restarted"


class GenerateRequest(BaseModel):
    """One completion request."""

    prompt: str
    max_tokens: int = Field(default=64, ge=1)
    #: Supplied by the caller only when it wants to correlate or abort; the
    #: server generates one otherwise. Duplicates are rejected, because the
    #: engine keys block tables and the pending map by this id.
    request_id: str | None = None
    #: Server-sent events, one frame per token, then a final frame carrying the
    #: same usage and timing fields a non-streaming response returns.
    stream: bool = False


class GenerateResponse(BaseModel):
    request_id: str
    text: str
    prompt_tokens: int
    output_tokens: int
    #: "stop" when the model emitted EOS, "length" when it hit `max_tokens`.
    finish_reason: str
    #: Seconds. `ttft` is measured from when the handler submitted the request,
    #: so it includes queueing — the same convention `mini_vllm.metrics` uses
    #: and the benchmarks report.
    ttft: float
    latency: float
    tpot: float | None
    num_preemptions: int
    num_cached_tokens: int


@dataclass
class Submission:
    """One in-flight request, from the loop's point of view.

    `queue` is None unless the caller asked to stream. When it is set, the loop
    pushes each newly sampled token id into it and finally a `None` sentinel.
    """

    future: asyncio.Future
    request: Any
    queue: asyncio.Queue | None = None
    #: How many of `request.output_token_ids` have already been pushed.
    num_streamed: int = 0


class EngineLoop:
    """Drives `engine.step()` and hands each finished request to its waiter."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self._pending: dict[str, Submission] = {}
        self._work = asyncio.Event()
        self._task: asyncio.Task | None = None
        #: Set if the loop dies. Kept rather than swallowed so /health can
        #: report it and handlers can fail fast instead of awaiting forever.
        self.failure: BaseException | None = None
        self.num_iterations = 0

    @property
    def alive(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def num_pending(self) -> int:
        """Requests submitted and not yet resolved.

        Exposed because it is the one piece of this class's state that leaks
        silently: an entry left behind after a request finishes is invisible to
        every response body and grows for the life of the process.
        """
        return len(self._pending)

    def start(self) -> None:
        self._task = asyncio.create_task(self.run(), name="mini-vllm-engine-loop")

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except (asyncio.CancelledError, Exception):
            # Shutdown must not raise. A loop that already died has stored its
            # failure in `self.failure` and reported it through /health; there
            # is nothing left for the caller of stop() to do about it.
            pass
        self._task = None

    def submit(
        self,
        request_id: str,
        prompt_token_ids: list[int],
        max_new_tokens: int,
        stream: bool = False,
    ) -> Submission:
        """Queue a request and return the handle its caller waits on.

        Raises `RequestTooLargeError` for a prompt the scheduler can never run;
        the caller turns that into a 4xx.
        """
        if not self.alive:
            raise RuntimeError(LOOP_DEAD)
        if request_id in self._pending:
            raise ValueError(f"request id {request_id!r} is already in flight")
        future = asyncio.get_running_loop().create_future()
        # Add first: if admission rejects the request, nothing has been
        # registered and there is no half-submitted state to unwind.
        request = self.engine.add_request(request_id, prompt_token_ids, max_new_tokens)
        self._pending[request_id] = Submission(
            future=future,
            request=request,
            queue=asyncio.Queue() if stream else None,
        )
        self._work.set()
        return self._pending[request_id]

    def cancel(self, request_id: str) -> None:
        """Drop a request whose caller has gone away, freeing its blocks."""
        submission = self._pending.pop(request_id, None)
        if submission is not None and submission.queue is not None:
            # Unblock a streaming generator still sitting on the queue, so it
            # can run its own cleanup rather than waiting for a token that is
            # never coming.
            submission.queue.put_nowait(None)
        self.engine.scheduler.abort(request_id)

    def _drain_streams(self) -> None:
        """Push tokens sampled this iteration to whoever is streaming them.

        Read off `request.output_token_ids` rather than through a callback the
        engine would have to grow. `step()`'s return value is the contract every
        benchmark in `results/` depends on, and a request's own token list is
        already the thing that value is derived from — so streaming costs the
        engine no new API and no change to what it returns.
        """
        for submission in self._pending.values():
            if submission.queue is None:
                continue
            token_ids = submission.request.output_token_ids
            for token_id in token_ids[submission.num_streamed :]:
                submission.queue.put_nowait(token_id)
            submission.num_streamed = len(token_ids)

    async def run(self) -> None:
        try:
            while True:
                if not self.engine.scheduler.has_unfinished_requests():
                    # No await between the check and the clear, so a submit
                    # cannot slip in and have its wakeup discarded here.
                    self._work.clear()
                    await self._work.wait()
                    continue

                finished = self.engine.step()
                # Before resolving: a request that finished this iteration also
                # produced a token in it, and a streaming caller is owed that
                # token before it is told the request is done.
                self._drain_streams()
                for request in finished:
                    submission = self._pending.pop(request.request_id, None)
                    if submission is None:
                        continue
                    if submission.queue is not None:
                        submission.queue.put_nowait(None)
                    if not submission.future.done():
                        submission.future.set_result(request)
                self.num_iterations += 1
                # One yield per iteration: this is where handlers get to run,
                # so it is what lets a request join a batch already in flight.
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 - re-raised after fan-out
            self.failure = exc
            for submission in self._pending.values():
                if submission.queue is not None:
                    # A streaming caller is not awaiting the future; it is
                    # awaiting the queue, and would wait there forever.
                    submission.queue.put_nowait(None)
                if not submission.future.done():
                    submission.future.set_exception(exc)
            self._pending.clear()
            raise


def build_app(engine: Any, tokenizer: Any, model_name: str = DEFAULT_MODEL) -> FastAPI:
    """Wire routes onto an already-built engine.

    Takes the engine rather than building one so tests can drive the HTTP layer
    with a stub on CPU, and so the process that loads 2 GB of weights is the one
    that decides when to do it.
    """

    async def lifespan(app: FastAPI):
        loop = EngineLoop(engine)
        loop.start()
        app.state.loop = loop
        try:
            yield
        finally:
            await loop.stop()

    app = FastAPI(title="mini-vllm", version="0.1.0", lifespan=lifespan)
    app.state.engine = engine
    app.state.tokenizer = tokenizer
    app.state.model_name = model_name

    @app.get("/health")
    async def health() -> dict[str, Any]:
        loop: EngineLoop = app.state.loop
        return {
            "status": "ok" if loop.alive else "error",
            "model": model_name,
            "iterations": loop.num_iterations,
            "error": repr(loop.failure) if loop.failure else None,
        }

    @app.get("/stats")
    async def stats() -> dict[str, Any]:
        loop: EngineLoop = app.state.loop
        scheduler = engine.scheduler
        cache = engine.cache_stats
        return {
            "iterations": loop.num_iterations,
            "running": len(scheduler.running),
            "waiting": len(scheduler.waiting),
            "free_blocks": engine.allocator.num_free_blocks,
            "total_blocks": engine.allocator.num_blocks,
            "scheduler": vars(scheduler.stats),
            "prefix_cache": vars(cache) if cache is not None else None,
        }

    @app.post("/generate")
    async def generate(body: GenerateRequest, http_request: Request):
        loop: EngineLoop = app.state.loop
        if not loop.alive:
            raise HTTPException(status_code=503, detail=LOOP_DEAD)

        prompt_token_ids = tokenizer.encode(body.prompt)
        if not prompt_token_ids:
            raise HTTPException(status_code=400, detail="prompt encoded to zero tokens")
        request_id = body.request_id or uuid.uuid4().hex

        try:
            submission = loop.submit(
                request_id, prompt_token_ids, body.max_tokens, stream=body.stream
            )
        except RequestTooLargeError as exc:
            # 413: the request is intrinsically too big for this server's pool,
            # and retrying it unchanged will always fail.
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        if body.stream:
            return StreamingResponse(
                _sse(loop, submission, tokenizer, request_id, engine, http_request),
                media_type="text/event-stream",
                # Streamed token by token, so any proxy buffering the body
                # would defeat the entire point of the endpoint.
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            request = await submission.future
        except asyncio.CancelledError:
            # The client hung up. Free its blocks rather than letting a
            # sequence nobody is waiting for run to its token limit.
            loop.cancel(request_id)
            raise
        except Exception as exc:  # the engine loop died under us
            raise HTTPException(status_code=500, detail=repr(exc)) from exc

        return _response(request, tokenizer, request_id, engine)

    return app


async def _sse(
    loop: EngineLoop,
    submission: Submission,
    tokenizer: Any,
    request_id: str,
    engine: Any,
    http_request: Any = None,
):
    """One SSE frame per token, then a final frame with the usage and timings.

    Text is produced by decoding the whole output so far and emitting the
    suffix, not by decoding each token alone. A token is not a character: one
    byte-pair token can be half a multi-byte codepoint, and decoding it in
    isolation yields U+FFFD. When the accumulated decode still ends in a
    replacement character the frame is held back and the next token completes
    it, so the concatenation of the deltas is exactly the non-streaming `text`.

    `http_request` is polled for disconnection after every frame, rather than
    trusting the generator to be closed when the client goes away. Measured, not
    assumed: a `curl` killed mid-stream left this generator running to its token
    limit — 12 s of decoding for nobody — because nothing closed it. A plain
    streaming endpoint on the same server *was* closed promptly, so the
    difference is not the event loop being starved by the engine. The explicit
    poll is the version that actually stops the work.
    """
    emitted = ""
    token_ids: list[int] = []
    finished = False
    try:
        while True:
            token_id = await submission.queue.get()
            if token_id is None:
                break
            if http_request is not None and await http_request.is_disconnected():
                break
            token_ids.append(token_id)
            decoded = tokenizer.decode(token_ids)
            if decoded.endswith("�"):
                continue  # a codepoint split across tokens; wait for the rest
            delta, emitted = decoded[len(emitted) :], decoded
            if delta:
                yield _frame({"text": delta, "index": len(token_ids) - 1})

        finished = submission.request.finish_time is not None
        if finished:
            final = _response(submission.request, tokenizer, request_id, engine)
            yield _frame({"done": True, **final.model_dump(exclude={"text"})})
        else:
            # The queue closed without the request finishing: the loop died, or
            # the request was aborted. Say so in-band — an SSE body that simply
            # stops looks identical to a completed one.
            yield _frame({"done": True, "error": repr(loop.failure) if loop.failure else "aborted"})
        yield "data: [DONE]\n\n"
    finally:
        if not finished:
            # Includes the client hanging up mid-stream, which closes the
            # generator: the request must not keep decoding for nobody.
            loop.cancel(request_id)


def _frame(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _response(request: Any, tokenizer: Any, request_id: str, engine: Any) -> GenerateResponse:
    output_ids = request.output_token_ids
    eos = getattr(engine.scheduler, "eos_token_id", None)
    finish_reason = "stop" if eos is not None and output_ids and output_ids[-1] == eos else "length"
    ttft = (request.first_token_time or request.finish_time) - request.arrival
    latency = request.finish_time - request.arrival
    tpot = (
        (request.finish_time - request.first_token_time) / (len(output_ids) - 1)
        if request.first_token_time is not None and len(output_ids) > 1
        else None
    )
    return GenerateResponse(
        request_id=request_id,
        text=tokenizer.decode(output_ids),
        prompt_tokens=len(request.prompt_token_ids),
        output_tokens=len(output_ids),
        finish_reason=finish_reason,
        ttft=ttft,
        latency=latency,
        tpot=tpot,
        num_preemptions=request.num_preemptions,
        num_cached_tokens=request.num_cached_tokens,
    )


def warmup(engine: Any, num_tokens: int = 8, max_new_tokens: int = 4) -> None:
    """Run one throwaway request so the first real caller does not pay for it.

    Measured on this host: the first request through a fresh server took 17.0 s
    end to end (2.72 s to its first token, then 462 ms per token) against 13 ms
    per token once warm. None of that is model work — it is CUDA context
    creation, cuBLAS handles and the Triton decode kernel being compiled for
    its first shape, all on the critical path of whichever request happens to
    arrive first.

    The prompt is deliberately long enough to need a prefill and to then decode
    for several iterations, because those are two different code paths and each
    compiles its own kernels. The cache entry it leaves behind is dropped
    afterwards so /stats starts from zero rather than from the warmup.
    """
    engine.add_request("__warmup__", list(range(1, num_tokens + 1)), max_new_tokens)
    while engine.scheduler.has_unfinished_requests():
        engine.step()
    engine.scheduler.finished.clear()
    if engine.prefix_cache is not None:
        engine.prefix_cache.clear()
    engine.scheduler.stats = type(engine.scheduler.stats)()


def load_engine(
    model_name: str = DEFAULT_MODEL,
    num_blocks: int = 4096,
    device: str = "cuda",
    max_num_seqs: int = 64,
    max_num_batched_tokens: int = 8192,
    run_warmup: bool = True,
) -> tuple[Any, Any]:
    """Build the engine the server serves. Imports torch; the CLI path only."""
    from transformers import AutoTokenizer

    from .engine import ContinuousBatchingEngine
    from .model import PagedLlama
    from .runtime import configure_torch_runtime
    from .scheduler import SchedulerConfig

    # Before the model, and so before any forward pass. See the module docstring.
    configure_torch_runtime()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = PagedLlama.from_pretrained(model_name, device=device)
    engine = ContinuousBatchingEngine(
        model,
        num_blocks=num_blocks,
        block_size=DEFAULT_BLOCK_SIZE,
        device=device,
        scheduler_config=SchedulerConfig(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
        # Unlike the benchmarks, a server stops when the model says it is done.
        eos_token_id=tokenizer.eos_token_id,
    )
    if run_warmup:
        warmup(engine)
    return engine, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--num-blocks", type=int, default=4096)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="skip the throwaway first request; the first real caller pays for "
        "kernel compilation instead (see `warmup`)",
    )
    args = parser.parse_args()

    import uvicorn

    engine, tokenizer = load_engine(
        model_name=args.model,
        num_blocks=args.num_blocks,
        device=args.device,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        run_warmup=not args.no_warmup,
    )
    # One worker, in this process: a spawned worker would not have inherited
    # `configure_torch_runtime()` or the weights already on the GPU.
    uvicorn.run(build_app(engine, tokenizer, args.model), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
