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

Streaming is deliberately not here yet. `step()` produces one token per running
sequence per iteration, so SSE falls out of the same loop, but nothing in the
engine exposes a per-token callback today and inventing one is a change to the
engine's output contract, which every benchmark depends on. It lands as its own
change on top of this one.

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
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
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


class EngineLoop:
    """Drives `engine.step()` and hands each finished request to its waiter."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self._pending: dict[str, asyncio.Future] = {}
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

    def submit(self, request_id: str, prompt_token_ids: list[int], max_new_tokens: int):
        """Queue a request and return a future resolving to its finished form.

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
        self.engine.add_request(request_id, prompt_token_ids, max_new_tokens)
        self._pending[request_id] = future
        self._work.set()
        return future

    def cancel(self, request_id: str) -> None:
        """Drop a request whose caller has gone away, freeing its blocks."""
        self._pending.pop(request_id, None)
        self.engine.scheduler.abort(request_id)

    async def run(self) -> None:
        try:
            while True:
                if not self.engine.scheduler.has_unfinished_requests():
                    # No await between the check and the clear, so a submit
                    # cannot slip in and have its wakeup discarded here.
                    self._work.clear()
                    await self._work.wait()
                    continue

                for request in self.engine.step():
                    future = self._pending.pop(request.request_id, None)
                    if future is not None and not future.done():
                        future.set_result(request)
                self.num_iterations += 1
                # One yield per iteration: this is where handlers get to run,
                # so it is what lets a request join a batch already in flight.
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 - re-raised after fan-out
            self.failure = exc
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(exc)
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

    @app.post("/generate", response_model=GenerateResponse)
    async def generate(body: GenerateRequest) -> GenerateResponse:
        loop: EngineLoop = app.state.loop
        if not loop.alive:
            raise HTTPException(status_code=503, detail=LOOP_DEAD)

        prompt_token_ids = tokenizer.encode(body.prompt)
        if not prompt_token_ids:
            raise HTTPException(status_code=400, detail="prompt encoded to zero tokens")
        request_id = body.request_id or uuid.uuid4().hex

        try:
            future = loop.submit(request_id, prompt_token_ids, body.max_tokens)
        except RequestTooLargeError as exc:
            # 413: the request is intrinsically too big for this server's pool,
            # and retrying it unchanged will always fail.
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        try:
            request = await future
        except asyncio.CancelledError:
            # The client hung up. Free its blocks rather than letting a
            # sequence nobody is waiting for run to its token limit.
            loop.cancel(request_id)
            raise
        except Exception as exc:  # the engine loop died under us
            raise HTTPException(status_code=500, detail=repr(exc)) from exc

        return _response(request, tokenizer, request_id, engine)

    return app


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
