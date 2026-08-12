"""Reproducible request workloads.

Every phase benchmarks against the same generators so numbers stay comparable.
Two shapes matter for this project:

* `independent_prompts` — unrelated requests. Exercises the block allocator and
  the scheduler, but offers almost nothing for the prefix cache to share.
* `shared_prefix_prompts` — many requests over a common system prompt and/or a
  multi-turn conversation. This is the workload where the Phase 4 radix-tree
  prefix cache is supposed to pay off, so we want it defined before we build
  the thing it measures.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class Request:
    """One benchmark request.

    `shared_prefix_group` is None for independent requests, otherwise an id
    naming the prefix this request shares with its peers. It exists so a
    benchmark can report *expected* sharing alongside the prefix cache's
    *actual* hit rate — if those disagree, the cache has a bug.
    """

    request_id: str
    prompt: str
    max_new_tokens: int
    shared_prefix_group: str | None = None


# Topic fragments used to synthesise prompts of controlled length. Content is
# irrelevant to the measurement; only token counts and shared structure matter.
_TOPICS = [
    "distributed systems consensus",
    "the history of the printing press",
    "photosynthesis in deep-shade plants",
    "how compilers do register allocation",
    "ocean thermohaline circulation",
    "the economics of second-hand markets",
    "error correcting codes in storage",
    "medieval trade routes across the Sahara",
    "why bridges are designed to flex",
    "sleep cycles in migratory birds",
]

_SYSTEM_PROMPTS = {
    "tutor": (
        "You are a patient technical tutor. Explain concepts from first "
        "principles, define jargon the first time you use it, and prefer "
        "concrete examples over abstractions. Keep answers focused."
    ),
    "reviewer": (
        "You are a meticulous code reviewer. Point out correctness issues "
        "before style issues, explain the failure mode concretely, and never "
        "speculate about code you have not been shown."
    ),
}


def independent_prompts(
    num_requests: int,
    max_new_tokens: int = 128,
    seed: int = 0,
) -> list[Request]:
    """Unrelated requests with varied prompt lengths.

    Length variation is the point: it is what creates internal fragmentation in
    a naive fixed-size KV allocation, which is the waste this project removes.
    """
    rng = random.Random(seed)
    requests = []
    for i in range(num_requests):
        topic = rng.choice(_TOPICS)
        # Repeat the ask a random number of times to vary prompt length.
        detail = " ".join(
            rng.choice(
                [
                    f"Discuss {topic} in detail.",
                    f"What are the main tradeoffs in {topic}?",
                    f"Give a worked example involving {topic}.",
                    f"What do people commonly get wrong about {topic}?",
                ]
            )
            for _ in range(rng.randint(1, 8))
        )
        requests.append(
            Request(
                request_id=f"indep-{i}",
                prompt=f"Answer the following. {detail}",
                max_new_tokens=max_new_tokens,
            )
        )
    return requests


def shared_prefix_prompts(
    num_requests: int,
    num_groups: int = 2,
    turns: int = 3,
    max_new_tokens: int = 128,
    seed: int = 0,
) -> list[Request]:
    """Multi-turn requests that share a long system prompt and conversation head.

    Requests are split across `num_groups` groups. Within a group every request
    shares the same system prompt and the same first `turns - 1` turns, and
    differs only in the final turn — so the shareable prefix is long and the
    divergent suffix is short. That is the regime where prefix caching wins.
    """
    rng = random.Random(seed)
    group_names = list(_SYSTEM_PROMPTS)
    requests = []

    # Build one fixed conversation head per group, reused across its requests.
    heads: dict[str, str] = {}
    for g in range(num_groups):
        persona = group_names[g % len(group_names)]
        head = _SYSTEM_PROMPTS[persona]
        for t in range(turns - 1):
            topic = _TOPICS[(g * 3 + t) % len(_TOPICS)]
            head += (
                f"\n\nUser: Tell me about {topic}."
                f"\nAssistant: Here is an overview of {topic}, covering its "
                f"main mechanisms, the usual failure modes, and where the "
                f"conventional explanation breaks down."
            )
        heads[f"group-{g}"] = head

    for i in range(num_requests):
        group = f"group-{i % num_groups}"
        topic = rng.choice(_TOPICS)
        prompt = f"{heads[group]}\n\nUser: Now, specifically: what about {topic}?\nAssistant:"
        requests.append(
            Request(
                request_id=f"shared-{i}",
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                shared_prefix_group=group,
            )
        )
    return requests


WORKLOADS = {
    "independent": independent_prompts,
    "shared_prefix": shared_prefix_prompts,
}
