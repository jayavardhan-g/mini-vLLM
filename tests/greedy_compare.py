"""Tie-aware comparison of greedy token sequences.

Asserting exact token equality against HuggingFace looks like the strongest
possible check, but it is partly a test of luck. Greedy decoding takes an
argmax, and in bfloat16 the top two candidates are frequently separated by less
than the arithmetic noise between two orderings of the same computation.

A measured example from this project (`"Once upon a time"`, token 11):

    HF    ' T' 20.000   ' the' 19.875   -> top-2 gap 0.125
    ours  ' T' 20.125   ' the' 19.875   -> top-2 gap 0.250
    max |logit difference| across the vocabulary: 0.156

The gap between the two candidates is *smaller* than the deviation between the
two implementations, so which one wins depends on whether KV was accumulated in
a single prefill or across eleven decode steps. Both answers are equally
"correct"; nothing is broken.

So instead of demanding exact equality, this compares token by token and, at
the first disagreement, asks whether the two candidates were within noise. A
near-tie is accepted and reported; a confident disagreement fails, because that
is what a genuine bug looks like — a large logit gap resolved differently.
"""

from __future__ import annotations

import torch

#: bfloat16 has 8 mantissa bits, so logits near 20 carry ~0.06 per ulp and a
#: few accumulated operations reach ~0.15. A gap under this is a coin flip;
#: above it, the two implementations genuinely disagree.
NEAR_TIE_LOGIT_GAP = 0.5


def first_divergence(ours: list[int], theirs: list[int]) -> int | None:
    for index, (a, b) in enumerate(zip(ours, theirs)):
        if a != b:
            return index
    return None


def assert_greedy_agrees(
    ours: list[int],
    theirs: list[int],
    logits_for_context,
    prompt_token_ids: list[int],
    label: str = "",
    near_tie_gap: float = NEAR_TIE_LOGIT_GAP,
) -> None:
    """Assert two greedy decodes agree, tolerating only genuine near-ties.

    Args:
        logits_for_context: callable taking a token-id list and returning the
            next-token logits (1D tensor) for that context.

    Fails if the sequences diverge at a position where the reference model was
    confident, which is the signature of a real bug rather than a tie.
    """
    assert len(ours) == len(theirs), (
        f"{label}: length mismatch, {len(ours)} vs {len(theirs)}"
    )
    index = first_divergence(ours, theirs)
    if index is None:
        return

    # Rebuild the context both models saw, then ask how close the call was.
    context = list(prompt_token_ids) + list(theirs[:index])
    logits = logits_for_context(context).float()
    top2 = torch.topk(logits, 2)
    gap = (top2.values[0] - top2.values[1]).item()

    assert gap < near_tie_gap, (
        f"{label}: sequences diverge at token {index} "
        f"(ours {ours[index]}, reference {theirs[index]}) and the reference was "
        f"confident there — top-2 logit gap {gap:.4f} exceeds the {near_tie_gap} "
        f"near-tie threshold. That is a real disagreement, not float noise."
    )

    # A near-tie also implies both candidates should be among the top choices.
    assert {ours[index], theirs[index]} <= set(torch.topk(logits, 5).indices.tolist()), (
        f"{label}: token {index} looked like a near-tie (gap {gap:.4f}) but the "
        f"two choices are not both in the reference top-5"
    )
