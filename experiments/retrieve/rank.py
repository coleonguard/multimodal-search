"""Return up to three ranked intervals in seconds. No knowledge of reference times."""

import numpy as np

WIDTHS = (2, 3, 5, 8, 12, 16, 24)
GAP = 4.0


def grid(duration, width, stride=1.0):
    """Full tail window, even when the stride misses the end of the clip."""
    if (
        min(duration, width, stride) <= 0
        or not np.isfinite([duration, width, stride]).all()
    ):
        raise ValueError("Positive duration, width and stride required")
    d = min(width, duration)
    x = np.unique(np.r_[np.arange(0, duration - d, stride), duration - d])
    return np.stack([x, x + d], axis=1)


def top(spans, scores, gap=0.0):
    """Use the same stable first choice, then prefer peaks separated in time."""
    p = np.full((3, 2), np.nan)
    centers = spans.mean(1)
    chosen = []
    for i in np.argsort(-scores, kind="stable"):
        if all(abs(centers[i] - centers[j]) >= gap for j in chosen):
            p[len(chosen)] = spans[i]
            chosen.append(i)
            if len(chosen) == 3:
                break
    return p


def fixed_windows(frames, query, stride_s=1, fps=4, width_s=5, gap=0):
    """Independent frame vectors → fixed windows → cosine of their mean."""
    if (
        fps <= 0
        or frames.ndim != 2
        or query.shape != (frames.shape[1],)
        or not np.isfinite(frames).all()
        or not np.isfinite(query).all()
    ):
        raise ValueError("Expected a valid frame matrix and matching query")
    spans = grid(len(frames) / fps, width_s, stride_s)
    ticks = spans * fps
    if not np.allclose(ticks, np.round(ticks)):
        raise ValueError("Window must align with the sample grid")
    a, b = np.round(ticks).astype(int).T
    c = np.vstack([np.zeros(frames.shape[1]), np.cumsum(frames, axis=0, dtype=float)])
    x = c[b] - c[a]
    scores = (x @ query) / np.maximum(np.linalg.norm(x, axis=1), 1e-12)
    return top(spans, scores, gap)


def standard(x):
    return (x - x.mean()) / max(1e-7, x.std())


def terms(signal, step, duration, prior):
    """Integrate piecewise constant similarities, clipping the last bin to the actual duration."""
    spans = np.concatenate(
        [grid(duration, w) for w in sorted({min(duration, w) for w in WIDTHS})]
    )
    a, b = spans.T
    t = np.minimum(np.arange(len(signal) + 1) * step, duration)
    if t[-1] != duration or np.any(np.diff(t) <= 0):
        raise ValueError("Bad feature clock")
    dt = np.diff(t)
    x = standard(np.asarray(signal, dtype=float))
    cum = np.r_[0.0, np.cumsum(x * dt)]

    def integral(z):
        return np.interp(z, t, cum)

    mean = (integral(b) - integral(a)) / (b - a)
    left, right = np.maximum(a - 3, 0), np.minimum(b + 3, duration)
    flanks = (
        integral(a) - integral(left) + integral(right) - integral(b)
    ) / np.maximum(1e-6, a - left + right - b)
    pos = np.interp(
        (a + b) / (2 * duration), (np.arange(32) + 0.5) / 32, standard(prior[:32])
    )
    width = np.log((b - a) / 8)
    return spans, mean, flanks, pos, width, np.log(b - a) - prior[-1]


def formula(parts, alpha, contrast, penalty, weight, use_query):
    _, mean, flanks, pos, width, adjusted = parts
    value = (mean - contrast * flanks) * np.exp(width * alpha)
    return value - penalty * np.abs(adjusted if use_query else width) + weight * pos


def rank(parts, settings):
    return top(parts[0], formula(parts, **settings), GAP)


def controls(duration, prior):
    w = min(8, duration)
    mid = duration / 2
    center = np.array([[mid - w / 2, mid + w / 2], [0, w], [duration - w, duration]])
    # Fixed, uniformly spaced centers with an eight-second window when feasible.
    center[1:, 0] = np.clip(
        np.array([1 / 6, 5 / 6]) * duration - w / 2, 0, duration - w
    )
    center[1:, 1] = center[1:, 0] + w
    peak = grid(duration, np.exp(prior[-1]))
    val = np.interp(peak.mean(1) / duration, (np.arange(32) + 0.5) / 32, prior[:32])
    return {"Uniform": top(center, np.zeros(3), GAP), "PriorOnly": top(peak, val, GAP)}


def methods(signal, step, duration, prior, plan):
    parts = terms(signal, step, duration, prior)
    return {
        "Multi": rank(parts, plan["visual"]),
        "MultiPrior": rank(parts, plan["combined"]),
    }
