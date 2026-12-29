"""Read interleaved frames only near uncertain edges in a paired 2 vs 4 Hz test."""

import numpy as np

from . import edges, policy

RADIUS = 1.5
PENALTY = 0.025
MIN_GAIN = 0.01


def refine(model, batch, prior, near, start, cut):
    """Use the same start bounds, decision rule and read mask for both strategies."""
    confidence = policy.prob(near, start)
    weak = confidence < cut
    n = len(start)
    # Even indices have existing 2 Hz scores. Odd indices need new frames.
    ticks = np.arange(2 * near.shape[-1] - 1)
    t = ticks / 4
    candidate = np.zeros((n, 2, len(t)), np.float32)
    candidate[:, :, ::2] = near
    distance = np.abs(t - start[:, :, None])
    eligible = weak[:, :, None] & (distance <= RADIUS)
    eligible[:, 0] &= t <= batch.duration[:, None] - 0.5
    eligible[:, 1] &= (t >= 0.5) & (t <= batch.duration[:, None])

    def best(allowed):
        scores = np.where(allowed, candidate - PENALTY * distance, -np.inf)
        improved = scores.max(2) > confidence + MIN_GAIN
        moved = np.where(improved, t[scores.argmax(2)], start)
        return policy.fallback(moved, start)

    coarse = best(eligible & (ticks % 2 == 0))
    i, side, pos = np.where(eligible & (ticks % 2 == 1))
    reads = np.zeros(n, int)
    if len(i):
        x, reads = edges.matrix(batch, prior, i, side, pos)
        candidate[i, side, pos] = model.predict_proba(x)[:, 1]
    fine = best(eligible)
    return {"Recheck2": coarse, "Recheck4": fine}, reads, weak, confidence
