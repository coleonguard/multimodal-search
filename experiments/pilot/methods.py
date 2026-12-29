"""Label-free retrieval and local interval proposals on a one-second grid."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

ARMS = ("M1", "M2", "M3", "M1+M2", "M1+M3", "M2+M3", "M1+M2+M3")


@dataclass(frozen=True)
class Hit:
    start: int
    end: int
    score: float


def windows(x, q, stride=1, width=5, mode="mean"):
    """Rank by cosine of the pooled embedding. Always include a full tail window."""
    width = min(len(x), width)
    starts = np.unique(np.r_[np.arange(0, len(x) - width + 1, stride), len(x) - width])
    if mode == "max":
        scores = np.lib.stride_tricks.sliding_window_view(x @ q, width).max(axis=1)[
            starts
        ]
    else:
        c = np.vstack([np.zeros(x.shape[1]), np.cumsum(x, axis=0, dtype=np.float64)])
        sums = c[starts + width] - c[starts]
        scores = (sums @ q) / np.maximum(np.linalg.norm(sums, axis=1), 1e-12)
    order = np.argsort(-scores, kind="stable")[:10]
    return [
        Hit(int(starts[i]), int(starts[i]) + width, float(scores[i])) for i in order
    ]


def nms(hits):
    """Remove overlapping duplicates after scoring, with stable ties."""
    keep = []
    for h in sorted(hits, key=lambda x: -x.score):
        for k in keep:
            overlap = min(h.end, k.end) - max(h.start, k.start)
            if overlap >= 0.5 * (max(h.end, k.end) - min(h.start, k.start)):
                break
        else:
            keep.append(h)
    return keep


def fixed(hits, n, width):
    out = []
    w = min(width, n)
    for h in hits:
        a = max(0, min((h.start + h.end - w) // 2, n - w))
        out.append(Hit(a, a + w, h.score))
    return nms(out)


def limits(scores, h, context):
    width = h.end - h.start
    half = ((21 if context == "adaptive" else int(context)) - width) // 2
    cap = (65 - width) // 2
    n = len(scores)
    a, b = max(0, h.start - half), min(n, h.end + half)
    if context == "adaptive":
        cutoff = np.quantile(scores[a:b], 0.6)
        if np.ptp(scores[a:b]) > 1e-7:
            while a > max(0, h.start - cap) and scores[a : a + 2].mean() >= cutoff:
                a -= 1
            while b < min(n, h.end + cap) and scores[b - 2 : b].mean() >= cutoff:
                b += 1
    return a, b


def smooth(s, k):
    if k == 1:
        return s
    x = np.pad(s, 1, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(x, 3), axis=1)


def grow(scores, peak, high, low):
    # Hysteresis around a peak in the raw hit.
    lo, hi = np.quantile(scores, [low, high])
    if scores[peak] < hi or hi - lo < 1e-8:
        return None
    a, b = peak, peak + 1
    while a > 0 and scores[a - 1] >= lo:
        a -= 1
    while b < len(scores) and scores[b] >= lo:
        b += 1
    return a, b


@lru_cache(maxsize=512)
def anchored(n, peak):
    return (
        np.repeat(np.arange(peak + 1), n - peak),
        np.tile(np.arange(peak + 1, n + 1), peak + 1),
    )


def contrast(scores, a, b, flank, weight, prior):
    """Prefix sums for a set of intervals. Missing flanks get no artificial zeros."""
    length = b - a
    f = np.maximum(1, np.ceil(length / 3).astype(int)) if flank == "scaled" else flank
    l, r = np.maximum(0, a - f), np.minimum(len(scores), b + f)
    center = float(np.median(scores))
    cum = np.r_[0.0, np.cumsum(scores - center, dtype=np.float64)]
    inside = (cum[b] - cum[a]) / length
    outside = (cum[a] - cum[l] + cum[r] - cum[b]) / np.maximum(1, a - l + r - b)
    return center + (inside - weight * outside) * np.sqrt(length / (length + prior))


def standardize(x):
    return (x - np.mean(x)) / max(float(np.std(x)), 1e-7)


def visual(x, s, peak, span, mix, level):
    # A maximum-sum interval must contain the anchor. In a combination
    # allow the existing edges to move by at most four seconds each.
    evidence = mix * standardize(x @ x[peak]) + (1 - mix) * standardize(s)
    cumulative = np.r_[0.0, np.cumsum(evidence - np.quantile(evidence, level))]
    a, b, c, d = 0, peak, peak + 1, len(s)
    if span is not None:
        i, j = span
        a, b = max(0, i - 4), min(peak, i + 4)
        c, d = max(peak + 1, j - 4), min(len(s), j + 4)
    return (
        a + int(np.argmin(cumulative[a : b + 1])),
        c + int(np.argmax(cumulative[c : d + 1])),
    )


def refine(x, s, hits, arm, params, context="adaptive"):
    """The same ordered top ten hits feed every arm. No labels are passed in."""
    proposals = []
    used = np.zeros(len(x), bool)
    for h in hits:
        a, b = limits(s, h, context)
        used[a:b] = True
        raw = s[a:b]
        if np.ptp(raw) < 1e-7:
            continue
        signal = smooth(raw, params["M1"]["kernel"]) if "M1" in arm else raw
        p = h.start - a + int(np.argmax(signal[h.start - a : h.end - a]))
        score = h.score
        span = None
        if "M1" in arm:
            cfg = params["M1"]
            span = grow(signal, p, cfg["high"], cfg["low"])
            if span is None:
                continue
        if "M2" in arm:
            starts, ends = (
                anchored(len(raw), p)
                if span is None
                else (np.array([span[0]]), np.array([span[1]]))
            )
            values = contrast(raw, starts, ends, **params["M2"])
            i = int(np.argmax(values))
            span = int(starts[i]), int(ends[i])
            score = 0.5 * (score + float(values[i]))
        if "M3" in arm:
            span = visual(x[a:b], raw, p, span, **params["M3"])
        left, right = span
        proposals.append(Hit(a + left, a + right, score))
    return nms(proposals), int(used.sum())
