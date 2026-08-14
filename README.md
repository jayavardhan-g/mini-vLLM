# mini_vllm

A from-scratch LLM inference server with **block-based paged KV-cache memory
management**, **continuous batching**, **radix-tree prefix sharing** across
requests, and a **fused Triton attention kernel that reads directly from
non-contiguous paged memory**.

The problem it addresses is the one vLLM and SGLang exist to solve: naive
serving allocates KV cache as one dense, contiguous, padded tensor per batch.
That wastes GPU memory to internal fragmentation, caps concurrency well below
what the hardware can hold, and re-computes shared prefixes from scratch for
every request that shares them.

## Architecture

```
Client → HTTP front-end (FastAPI/asyncio)
            │
            ▼
     Continuous-Batching Scheduler
     (admission control, iteration-level scheduling, preemption)
            │
            ▼
     Paged KV-Cache Memory Manager
     (per-sequence block table → physical block pool, like OS page tables)
            │
            ▼
     Radix-Tree Prefix Cache
     (shares KV blocks across sequences with common prefixes; reference-counted
      so a shared block is never evicted while a live sequence still needs it)
            │
            ▼
     Fused Paged-Attention Kernel (Triton)
     (gathers scattered physical blocks per sequence for attention compute)
            │
            ▼
     Model Runner (Llama 3.2 1B, PyTorch)
```

## Status

| Phase | Description | State |
|---|---|---|
| 0 | Setup, repo scaffold, naive HF `generate()` baseline | ✅ done |
| 1 | Paged KV-cache memory manager (block table + allocator) | ✅ done |
| 2 | Naive paged attention (correctness vs. unpaged baseline) | ✅ done |
| 3 | Continuous-batching scheduler | ✅ done |
| 4 | Radix-tree prefix cache with refcounted eviction | ✅ done |
| 5 | Fused Triton paged-attention kernel | ⬜ |
| 6 | Benchmarking vs. HF baseline and vLLM | ⬜ |
| 6.5 | FastAPI front-end | ⬜ |

Phase 6.5 is not in the original build plan: the architecture and definition of
done both call for an HTTP server, but no phase created one. It is scheduled
after benchmarking deliberately — it is a thin async wrapper over the engine's
existing `step()` loop, and building it before Phase 5 would mean rewriting it
once the hot path changes.

### Where performance actually stands

| | output throughput |
|---|---|
| Phase 0 HF baseline | **647.0 tok/s** |
| ours, continuous batching | 225.3 tok/s |
| ours, static batching | 123.1 tok/s |

**We are currently 2.9× slower than the baseline we exist to beat.** Phase 3's
1.83× is an internal comparison — us against our own static runner — and does
not change that. The cause is known and deliberate: Phase 2's gather is a
Python loop over sequences, per layer, materialising KV each time. At 32
sequences × 16 layers that is ~500 loop iterations and thousands of kernel
launches per decode step, which is the 121 ms TPOT we measure.

Phase 5 is where that is fixed, which means the project's headline claim rests
entirely on that phase. Stated here rather than discovered at Phase 6.

## Model

Development targets **`meta-llama/Llama-3.2-1B-Instruct`**.

The choice is about KV-cache characteristics, not output quality — Qwen's small
models score higher on general benchmarks, but this project measures throughput,
latency, fragmentation, and cache hit rate, never answer quality. What matters:

| | Llama-3.2-1B | Qwen2.5-0.5B | Qwen3-0.6B |
|---|---|---|---|
| Layers | 16 | 24 | 28 |
| Q/KV heads | 32 / 8 (4:1) | 14 / 2 (7:1) | 16 / 8 (2:1) |
| head_dim | 64 | 64 | 128 |
| **KV bytes/token (fp16)** | **32 KB** | **12 KB** | **112 KB** |

At 12 KB/token a 0.5B model fits millions of tokens on an H200, so the block
pool never fills and the preemption and eviction paths — the whole point of
Phases 3 and 4 — never fire under realistic load. Llama 3.2 1B's 32 KB/token
creates real pressure, and its 4:1 GQA / head_dim 64 shape is what reference
paged-attention kernels are written against, which keeps Phase 6 numbers
checkable against published figures.

## Quickstart

Environment setup, including two host-specific gotchas, is in
[SETUP.md](SETUP.md).

```bash
# Sends build scratch and large artifacts to warm storage; required on this host
source scripts/env.sh

# CPU-only unit tests
pytest

# Phase 0 baseline (pick a free GPU first — shared machine)
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
CUDA_VISIBLE_DEVICES=1 python benchmarks/baseline_hf.py \
    --num-requests 32 --batch-size 8 --max-new-tokens 128
```

## The Phase 0 baseline

`benchmarks/baseline_hf.py` is deliberately naive in exactly the three ways the
rest of the project fixes, so that later phases have something honest to beat:

1. **Static batching** — a batch finishes only when its slowest member does;
   short requests idle while holding memory. Phase 3 fixes this.
2. **Padded contiguous KV** — every sequence is left-padded to the batch's
   longest prompt and KV is allocated across that padded length. The script
   reports the resulting waste as `kv_padding_waste_frac`. Phase 1 fixes this.
3. **No cross-request reuse** — two requests sharing a system prompt each
   prefill it from scratch. Phase 4 fixes this.

Decoding is greedy so later phases can be compared token-for-token, not just
statistically. Metric definitions are shared (`src/mini_vllm/metrics.py`) so the
baseline and the finished server are measured identically.

### Baseline numbers

Llama-3.2-1B-Instruct, bfloat16, 1× H200, 32 requests × 128 output tokens,
static batch size 8:

| | independent | shared_prefix |
|---|---|---|
| output throughput | 647 tok/s | 656 tok/s |
| TTFT p50 | 30.1 ms | 18.6 ms |
| TPOT p50 / p99 | 11.9 / 11.9 ms | 11.6 / 11.8 ms |
| latency p50 | 1537 ms | 1506 ms |
| peak GPU memory | 2.42 GiB | 2.44 GiB |
| **KV padding waste** | **16.8%** | 0.8% |

Two things to carry into later phases:

* **16.8% of allocated KV slots on the `independent` workload hold nothing.**
  That is pure internal fragmentation from padding every sequence to its
  batch's longest prompt, and it is the number the Phase 1 paged allocator
  exists to drive toward zero. It is only 0.8% on `shared_prefix` because those
  prompts are near-uniform in length — that workload's win comes from *reuse*
  (Phase 4), not padding, and its ~4.4k prompt tokens are currently prefilled
  from scratch on every request.

* **Baseline throughput varies with machine load.** Repeat runs of the same
  command produced 647 and 1001 tok/s at host load averages of 7.7 and 6.0.
  At this model size decode is bound by host-side kernel launches, so other
  users' CPU activity moves the number by ~1.5x. Phase 6 must therefore run
  baseline and server back-to-back and report repeated runs, not a single
  measurement of each.

## Phase 1: paged memory manager

`BlockAllocator` owns a fixed pool of reference-counted physical blocks and
hands out integer ids. `BlockTable` maps one sequence's logical token positions
onto those ids — the direct analogue of an OS page table:

```
logical tokens   0 1 2 3 | 4 5 6 7 | 8 9
                    |         |        |
physical blocks    #17       #4       #23     (scattered across the pool)
```

Blocks are reference counted from the start even though nothing shares them
yet. That is the mechanism Phase 4's prefix cache needs — a block must not
return to the pool while any sequence still references it — and retrofitting it
later would mean auditing every call site for use-after-free.

`python benchmarks/fragmentation.py` compares allocation strategies on the same
workload as the Phase 0 baseline (tokenizer only, no GPU):

| workload | naive padding | paged (block 16) | |
|---|---|---|---|
| independent | 16.8% | **3.9%** | 4.3× better, 904 slots saved |
| shared_prefix | 0.8% | **2.8%** | *worse* by 176 slots |

The naive 16.8% matches what the Phase 0 baseline measured during real
generation, which cross-checks the accounting against an actual run.

**Paging loses on `shared_prefix`, and that is the expected result.** Those
prompts are 132–139 tokens — near-uniform — so pad-to-longest wastes almost
nothing and block rounding costs more than it recovers. Paging's win comes from
length *variance*, which `independent` has and `shared_prefix` does not. That
workload's payoff is Phase 4 instead: its 4363 prompt tokens are largely
duplicated across requests and are currently prefilled from scratch every time.

Internal fragmentation under paging is bounded by `block_size - 1` tokens per
sequence regardless of sequence length, because only a sequence's final block
can be partial. The baseline's waste, by contrast, grows with how uneven the
batch is.

## Phase 2: attention over scattered blocks

`paged_attention.py` computes attention where KV lives in non-contiguous
blocks, so every read goes through the block table's indirection instead of
walking a contiguous tensor. It is deliberately unoptimised — plain PyTorch
indexing, one sequence at a time — because its job is to be *obviously correct*
and give Phase 5's fused Triton kernel something trustworthy to be checked
against.

`model/llama.py` re-implements Llama's forward pass over that cache, reusing
HF's loaded weights so there is no checkpoint conversion to get wrong. Tokens
are flattened and ragged (`[total_tokens]`, not `[batch, seq_len]`), so no
padding exists anywhere — and Phase 3's scheduler gets the iteration-level
control that `generate()` does not expose.

Correctness is established at two levels, since each catches what the other
misses:

* **Tensor level** — paged output vs a dense reference on identical data, at
  near-exact tolerance. Both paths share the same attention core, so any
  difference is an indexing bug rather than float noise. The pool is
  deliberately fragmented first: with contiguous blocks, an off-by-one in the
  indirection is invisible.
* **Model level** — greedy token ids against HuggingFace's, for single
  sequences, ragged batches, and a fragmented pool.

On that second point, exact token equality turns out not to be assertable in
general, and pretending otherwise would make the suite flaky rather than
strict. With logits around 20 in bfloat16, the top two candidates are often
separated by less than the arithmetic noise between two orderings of the same
computation. A measured case (`"Once upon a time"`, token 11):

| | top-1 | top-2 | gap |
|---|---|---|---|
| HF | `' T'` 20.000 | `' the'` 19.875 | **0.125** |
| ours | `' T'` 20.125 | `' the'` 19.875 | 0.250 |

Max logit deviation across the vocabulary is 0.156 — larger than HF's own
top-2 gap — so the argmax flips depending on whether the KV was built in one
prefill or across eleven decode steps. Both answers are equally defensible.
`tests/greedy_compare.py` therefore fails on *confident* disagreement, which is
what a genuine bug looks like, and accepts only measured near-ties.

### The bug this phase actually found

`config.rope_theta` does not exist in transformers 5.x — RoPE settings moved
into `config.rope_parameters`. Reading it with a `getattr` default silently
supplied **10000 instead of Llama 3.2's 500000**, a 50x error in the base
frequency. Short prompts still produced fluent output; only a direct comparison
against HF's own rotary module caught it, at 74.8% of cos/sin values wrong.

`resolve_rope_config` now handles both config layouts and **raises rather than
defaulting**. A wrong hyperparameter yields plausible output, which is far
harder to notice than a crash — so guessing is the wrong behaviour here.

## Phase 3: continuous batching

The baseline forms a batch and runs it until its slowest member finishes. A
request that needs 10 tokens sits idle holding memory beside one that needs
500, and nothing new starts until the batch drains.

`scheduler.py` re-decides every forward pass instead: finished requests leave
immediately, new ones join as soon as blocks are free, and a prefill rides
along with other sequences' decode steps in one ragged pass. It is pure Python
— no torch — so the cases that matter (exhaustion, preemption, starvation) are
testable without a GPU, and 38 scheduler tests run in 1.2 s.

**Admission is coupled to memory layout**, which is what separates this from a
generic OS scheduler. A request does not run because a slot is free; it runs
because the block pool can supply the blocks its KV will need.

Measured against the static-batch runner, same model and same paged attention,
so only scheduling differs (32 requests, output lengths 19–96):

| | static | continuous |
|---|---|---|
| wall time | 17.18 s | **9.39 s** |
| request throughput | 1.86 req/s | **3.41 req/s** (1.83×) |
| output throughput | 123.1 tok/s | 225.3 tok/s |
| peak blocks | **77** | 175 |
| max concurrent | 8 | 32 |

The win comes from output-length *variance* — with uniform lengths static
batching wastes nothing, the same lesson the Phase 1 fragmentation numbers
taught.

**Peak memory goes up, not down**, and that is worth stating plainly because
the naive expectation is the opposite. Blocks are returned the instant a
request finishes, so per-request efficiency does improve — but continuous
batching keeps all 32 requests resident where static holds 8, so it buys 4×
the concurrency for roughly 2× the blocks. Trading memory for throughput is
the intended bargain, and `max_num_seqs` is the dial that sets the exchange
rate.

### Preemption is by recompute

When the pool is exhausted, the most recently admitted request is preempted:
its blocks are freed and it returns to the queue, keeping FCFS order so the
oldest requests still finish. It re-enters as a prefill of its prompt *plus
everything it had already generated*, which reproduces the same next token it
would have sampled had it never been preempted.

Two things this phase had to get right, both caught by tests rather than
reasoning:

* **A request that can never fit is rejected at submission.** Previously it was
  accepted and then failed admission every iteration with nothing to preempt to
  help it — an apparent hang rather than an error.
* **Preemption is output-neutral only up to near-ties.** It changes the
  *accumulation order*: an untouched request builds KV one decode step at a
  time, a preempted one rebuilds it in a single bulk prefill. Arithmetically
  equivalent, not bitwise identical in bfloat16, so a genuine tie can resolve
  either way. The tests assert no divergence *where the model was confident*,
  which is what a real bug would look like.

## Phase 4: radix prefix cache

The tree, reference counting, and LRU eviction pass 26 unit tests in
`test_prefix_cache.py`, plus 69 in the CPU oracle described below, including a
randomised stress run. Blocks are keyed by exact token contents, the tree holds
one reference per cached block, sequences take another on reuse, and eviction
only ever considers blocks whose count is exactly 1 — so a block in use by a
live sequence is structurally ineligible, not merely checked for.

`enable_prefix_cache` now defaults to `True`. Getting there took two changes
beyond the tree itself, and the second is the one that is easy to miss.

### Blocks are published while the request is still running

Blocks used to enter the tree only when a request *finished*. Continuous
batching admits queued requests as fast as blocks allow, so a group sharing a
prefix is normally all in flight long before the first of them completes — and
every one of them prefills the shared prefix from scratch. The measured hit
rate on the `shared_prefix` workload was **exactly zero**.

`Scheduler._publish_blocks` now runs after every forward pass. Two rules keep
it safe, and both are load-bearing:

* **Only full blocks.** A partial block still has slots to come, so its
  contents are not final and its token key does not yet identify it. A block
  that *is* full is never written again — appends only touch positions at or
  past `num_tokens` — so publishing it mid-flight publishes something immutable.
* **Only computed tokens.** `update` sets `num_computed_tokens` before
  appending the token it just sampled, so at any other moment the last token
  has no KV. Keying a block on a token whose slot was never written would let a
  later request match it and read uninitialised memory as valid KV.

Publishing mid-flight puts a *live* sequence's blocks in the tree, which is
exactly what the reference counting was built for: the tree holds one reference
and the sequence another, so eviction cannot touch them while the sequence runs.

It does change what **preemption** is worth, though, and that took a second
fix. A victim's blocks used to go straight back to the pool; now that they are
usually published too, freeing its table only drops them to the tree's
reference, which makes them *evictable* rather than *free*. Preempting a
request can therefore release no memory at all. `_schedule_running` used to
evict once before preempting and then preempt in a loop, which under that
change would discard the entire running set while reclaimable blocks sat in the
cache. It now retries eviction after every preemption, so the cheap source of
memory is always exhausted before the expensive one.

### Two requests cannot share a prefix neither of them has computed

Publishing early is necessary but **not sufficient**, which the original
diagnosis missed. Submit N requests sharing a prefix at once into a pool big
enough for all of them and continuous batching admits every one in the *first*
iteration — before any KV exists. Each still prefills the prefix independently
and the hit rate is still zero.

Letting the second request point at the first's blocks immediately is not an
option. They go into the same forward pass, so it would be reading KV slots the
first is writing *in the same kernel launch*, with no ordering between them —
a data race, not an optimisation. Deferring by one iteration is the sound
version of the same idea, and it is what `_first_uncached_chunk` does: a
request whose first not-yet-cached block is already claimed by a request
admitted this iteration waits one iteration, then reuses it instead.

Measured on the CPU oracle (block size 16, eight requests over two groups,
135-token prompts sharing a 126-token head — the shape of the `shared_prefix`
workload, with exact integer KV rather than a model):

| admission is staggered by | before | after |
|---|---|---|
| nothing — all admitted at once | 0.0% | **62.7%** |
| `max_num_seqs=2` | 62.7% | 62.7% |
| a 300-token budget | 0.0% | **62.7%** |
| a second round against a warm cache | 47.8% | **79.1%** |

The all-at-once case costs exactly the one predicted extra iteration (8 → 9)
and saves 672 tokens of duplicated prefill. The `max_num_seqs=2` row is the
control: it already staggered admission by itself, so it was already winning
and does not move.

Deferral cannot starve anything. `pending` lives for a single iteration, so a
deferred request meets an empty set next time and is admitted whether or not
the prefix it waited on actually materialised — which matters, because the
publisher may have been preempted or evicted meanwhile.

It does stop the queue rather than skipping past the deferred request, which
costs an unrelated request behind it one iteration too. That is deliberate:
FCFS-without-skip-ahead is the same rule admission already applies when a
request does not fit the block pool or the token budget, and one scheduler with
one queue discipline is easier to reason about than one with an exception.

It is also disabled outright when the cache is off. Without a cache to publish
into, the deferred request would re-prefill the prefix anyway, so holding it
back buys nothing and costs an iteration of latency. Six scheduler tests caught
that omission immediately, which is the argument for keeping `scheduler.py`
torch-free: they run in 1.2 s.

### Turning it on changed what "no leak" means

Two Phase 3 engine tests failed the moment the cache became the default, both
asserting that the pool returns to exactly full once every request finishes.
That is no longer true, and should not be: the cache *retains* blocks after a
request completes — that is the entire point of it — so 254 of 256 free, or 1
of 6 in a deliberately tiny pool, is correct behaviour rather than a leak.

The tests were not disabled or switched back to a cache-free engine. They now
assert something strictly stronger, in two parts:

* every block is accounted for as **free or cached**, so a block that is
  neither — allocated, unreachable, never coming back — still fails;
* **clearing the cache returns every one of them**, so the tree cannot be
  holding a reference it will never release.

Before changing the tests, the same invariant was checked on the CPU oracle
across 20k randomised seeds, because "this failure is benign" is exactly the
kind of claim that deserves evidence rather than an argument. Weakening a leak
test to accommodate a leak would look identical from the outside.

### The correctness bug: admission mutated requests it then refused

`_reuse_cached_prefix` took block references, seeded the block table and set
`num_computed_tokens` **before** the watermark check that could still refuse
the admission. A refused request was left half-admitted:

* the references it took were never released, so those blocks could never be
  evicted — the pool leaked capacity on every deferral;
* `num_computed_tokens` claimed a prefix that its block table did not hold, so
  its *next* admission built a fresh table and the positions `_prepare` derived
  from that stale count addressed entirely different blocks.

Which is, precisely, "the cache serving KV that does not correspond to the
tokens it is keyed on" — just reached through the scheduler rather than the
tree. Admission is now decide-then-commit: `_match_cached_prefix` probes
without recording or acquiring anything, `_blocks_to_admit` prices the
admission, and `_adopt_cached_prefix` runs only once nothing can refuse the
request. `match(record_stats=False)` already existed for exactly this purpose;
the old code simply did not use it.

Probing before committing means the match is no longer pinned when eviction
runs, so eviction can reclaim the prefix the pending request matched and
*raise* what it needs — freeing one block can cost it two. Evict-and-rematch
therefore loops until the request fits or the cache is exhausted; a single pass
wedged the scheduler into admitting nothing while requests waited.

### It was found on CPU, in under a second

The GPU test that exhibited the bug takes ten minutes, needs weights, and
answers in bfloat16 — where a wrong answer and a rounding difference look
alike. That is the wrong instrument for a memory-addressing bug, and it never
even reached this one: it runs 2 requests against 2048 blocks, so no admission
is ever refused.

`tests/test_prefix_cache_oracle.py` replaces the model with arithmetic that has
no tolerance at all, while driving the real scheduler, block table, allocator
and radix tree. Each token's KV is a hash chain over its whole prefix, and the
fake model reads `h(start-1)` back *through the block table* — the exact read a
cache hit is supposed to make valid. Serving a block that does not match its
key is then detectable exactly, at the logical position where it happens. It is
torch-free, so it runs in the normal CPU suite.

| | crashes | wrong outputs |
|---|---|---|
| 20k randomised seeds, cache off | 0 | 0 |
| 20k seeds, cache on — before | 38 | 0 |
| 20k seeds, cache on — after | **0** | **0** |
| 20k seeds, cache on — with mid-flight publishing | **0** | **0** |

The last row re-runs the sweep against the publishing and staggering changes
above; it covers 6.05M reused tokens and 79.8k evictions, so the new paths are
exercised rather than merely present. The cache-off control is re-run alongside
it every time, so pre-existing noise is never attributed to the new code. `tests/test_prefix_cache_partial_prefill.py` covers what the oracle
cannot reach — the multi-token partial prefill (`query_len` 6 over a 70-token
context) that only a cache hit produces — against a tiny random-weight Llama in
float32, on CPU.

### The recorded symptom was a near-tie after all

The README previously recorded these two runs of the same prompt and argued
that continuations diverging *completely* ruled out a bfloat16 tie:

```
run 1: [4703, 82475, 14236,   304,  5942, 527]
run 2: [5810,   374,   459, 24131,   315, 1493]
```

That inference was wrong. A single flipped argmax at output token 0 cascades
into every token after it, so "diverges completely" does not distinguish a
wrong block from a coin flip. Measured on sequence 1 of that workload:

| | |
|---|---|
| run 1 top-2 logit gap | **0.1250** |
| max \|run 1 − run 2\| across all 128256 logits | **0.1250** |
| top-5 sets | identical; only the top two swap |

The deviation between the two runs is the entire gap between the two
candidates — one bfloat16 ulp at that magnitude — because a cache hit computes
the post-prefix tokens in a 6-token pass over a 128-token cached context rather
than inside one 134-token prefill. Same lesson as Phase 3's preemption note:
accumulation order changes, arithmetic does not.

So `test_repeated_runs_are_stable` now asserts through `assert_greedy_agrees`,
like Phase 2 and Phase 3 do, and is no longer `xfail`. Exact-equality testing
lives on CPU against the oracle, where exactness is actually available.

**Note this cuts both ways.** The real defects were found by a test the project
did not have, and the test that was failing was failing for a reason unrelated
to them. A red test is evidence that something is wrong, not evidence about
what.

### One rejection this phase added

A prompt longer than `max_num_batched_tokens` used to be accepted and then
never scheduled: prefills are not chunked, so it failed the budget check every
iteration, forever, with a completely free pool. It is now rejected at
submission, the same way a request too large for the block pool already was —
the precedent Phase 3 set for exactly this apparent-hang failure mode.

Chunked prefill would lift the limit instead of rejecting, and remains an open
limitation rather than something quietly solved here. One corner is *not*
closed either: a request whose prompt fits the budget can still exceed it after
preemption. Both are written up under "Known limitations" below, including why
the narrow check is the one that ships.

## Known limitations

Collected here because they are referenced from several phase sections above
and were otherwise only findable by reading all of them.

**A preempted request can still exceed the token budget.** The submission check
measures the *prompt*, but preemption is by recompute, so a request re-enters
needing prompt *plus everything it had already generated*. A request that was
accepted legitimately can therefore grow past `max_num_batched_tokens` and then
fail admission every iteration — the same apparent-hang failure mode that
rejecting over-long prompts was meant to close, reached by a different route.

Two things bound how much this matters. It requires preemption to fire at all,
which needs a pool exhausted by a workload whose requests generate enough to
outgrow the budget; and the narrow fix, rejecting on
`prompt + max_new_tokens`, would refuse a large number of requests that never
get preempted, including several the current tests submit.

**Deliberately not fixed yet.** Chunked prefill closes it properly — it is the
same missing capability behind the over-long-prompt rejection — and is the
right shape of fix rather than a second conservative rejection rule. It is
deferred until after Phase 5 because the fused kernel changes the cost of a
prefill chunk, and therefore changes what the chunk size should be. Recorded
rather than papered over.

**Prefills are not chunked.** The general form of the above: a prefill is
all-or-nothing within one forward pass, so the largest schedulable prompt is
`max_num_batched_tokens` and over-long prompts are rejected at submission
instead of being split.

**The decode hot path is still the naive Phase 2 gather**, which is why the
server is currently slower than the baseline. See "Where performance actually
stands" — this is Phase 5's job and the only one of these that is on the
critical path.

## Layout

```
src/mini_vllm/
    constants.py        model, dtype and block-size defaults
    runtime.py          settings that must be identical across phases
    metrics.py          TTFT / TPOT / throughput definitions, shared by all phases
    workloads.py        reproducible request generators (independent, shared-prefix)
    block_allocator.py  refcounted physical block pool
    block_table.py      per-sequence logical -> physical mapping
    kv_cache.py         the paged K/V tensors, plus capacity planning
    paged_attention.py  attention gathering scattered blocks (+ dense reference)
    prefix_cache.py     radix tree over KV blocks, refcounted with LRU eviction
    scheduler.py        continuous batching policy (no torch, exhaustively tested)
    engine.py           scheduler + paged model, one iteration loop
    model/
        llama.py        our Llama forward over the paged cache
        runner.py       greedy generation, static batch (the Phase 3 comparison point)
benchmarks/
    baseline_hf.py      Phase 0 naive HuggingFace generate() baseline
    fragmentation.py    Phase 1 naive-padding vs paged allocation
    continuous_batching.py  Phase 3 static vs continuous scheduling
scripts/env.sh          storage layout for this host (source before running)
tests/                  pytest suite (CPU-only unless marked `gpu`)
```

## License

MIT
