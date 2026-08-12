"""Tests for workload generation.

The prefix-cache phase is measured against `shared_prefix_prompts`, so the
sharing structure it claims to produce has to actually hold — otherwise a
Phase 4 "cache hit rate" number would be measuring the workload, not the cache.
"""

from __future__ import annotations

import os

from minivllm.workloads import WORKLOADS, independent_prompts, shared_prefix_prompts


def common_prefix_len(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class TestIndependentPrompts:
    def test_count_and_ids_unique(self):
        reqs = independent_prompts(16)
        assert len(reqs) == 16
        assert len({r.request_id for r in reqs}) == 16

    def test_deterministic_under_seed(self):
        assert [r.prompt for r in independent_prompts(8, seed=1)] == [
            r.prompt for r in independent_prompts(8, seed=1)
        ]

    def test_seeds_differ(self):
        assert [r.prompt for r in independent_prompts(8, seed=1)] != [
            r.prompt for r in independent_prompts(8, seed=2)
        ]

    def test_lengths_vary(self):
        """Length variation is what creates fragmentation in the baseline."""
        lengths = {len(r.prompt) for r in independent_prompts(32)}
        assert len(lengths) > 1

    def test_no_shared_group(self):
        assert all(r.shared_prefix_group is None for r in independent_prompts(8))


class TestSharedPrefixPrompts:
    def test_requests_split_across_groups(self):
        reqs = shared_prefix_prompts(12, num_groups=3)
        groups = {r.shared_prefix_group for r in reqs}
        assert groups == {"group-0", "group-1", "group-2"}
        assert len(reqs) == 12

    def test_same_group_shares_a_long_prefix(self):
        reqs = shared_prefix_prompts(8, num_groups=2, turns=3)
        g0 = [r for r in reqs if r.shared_prefix_group == "group-0"]
        assert len(g0) >= 2
        shared = common_prefix_len(g0[0].prompt, g0[1].prompt)
        # The shared head must dominate: that is the regime prefix caching wins in.
        assert shared > 0.5 * min(len(g0[0].prompt), len(g0[1].prompt))

    def test_different_groups_diverge_early(self):
        reqs = shared_prefix_prompts(8, num_groups=2)
        g0 = next(r for r in reqs if r.shared_prefix_group == "group-0")
        g1 = next(r for r in reqs if r.shared_prefix_group == "group-1")
        cross = common_prefix_len(g0.prompt, g1.prompt)
        within = common_prefix_len(
            g0.prompt, [r for r in reqs if r.shared_prefix_group == "group-0"][1].prompt
        )
        assert cross < within

    def test_more_turns_makes_longer_prefix(self):
        short = shared_prefix_prompts(4, num_groups=1, turns=2)
        long = shared_prefix_prompts(4, num_groups=1, turns=5)
        assert len(long[0].prompt) > len(short[0].prompt)

    def test_deterministic_under_seed(self):
        assert [r.prompt for r in shared_prefix_prompts(6, seed=3)] == [
            r.prompt for r in shared_prefix_prompts(6, seed=3)
        ]


def test_registry_matches_callables():
    assert WORKLOADS["independent"] is independent_prompts
    assert WORKLOADS["shared_prefix"] is shared_prefix_prompts


def test_all_workloads_honour_max_new_tokens():
    for factory in WORKLOADS.values():
        reqs = factory(num_requests=4, max_new_tokens=77)
        assert all(r.max_new_tokens == 77 for r in reqs)
