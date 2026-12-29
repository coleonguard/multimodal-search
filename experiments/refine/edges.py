"""Estimate event onset and offset confidence on the same real-time feature grid."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

OFFSETS = np.arange(-7, 8, 2)
STEP = 0.5


def grid(batch, stride=1):
    sizes = np.rint(batch.duration / STEP).astype(int)
    ii, tt = np.where(np.arange(sizes.max())[None, :] < sizes[:, None])
    if stride > 1:
        # Rotate which candidate times are sampled for each example, independently of labels.
        offset = np.random.default_rng(93).integers(stride, size=len(sizes))
        use = (tt % stride) == offset[ii]
        ii, tt = ii[use], tt[use]
    return (
        np.tile(ii, 2),
        np.repeat([0, 1], len(ii)),
        np.r_[tt * 2, (sizes[ii] - tt) * 2],
    )


def interleaved(batch, i, times):
    """Compute only additional 4 Hz observations requested by the refinement pass."""
    vals = np.empty(times.shape, np.float32)
    motion = np.empty(len(times), np.float32)
    read = np.zeros(len(batch.x), int)
    for j in np.unique(i):
        ids = np.flatnonzero(i == j)
        samples = batch.extra[j]
        indices = np.clip(times[ids] // 2, 0, len(samples) - 1)
        loc, inv = np.unique(indices, return_inverse=True)
        features = samples[loc]
        vals[ids] = (features @ batch.words[j])[inv.reshape(indices.shape)]
        motion[ids] = 1 - (samples[indices[:, 3]] * samples[indices[:, 4]]).sum(1)
        read[j] = len(loc)
    return vals, motion, read


def matrix(batch, prior, i, side, pos):
    """Reverse the time axis for offsets so 'after' points inside the event."""
    x = batch.x[i]
    p = prior[i]
    duration = x[:, 0]
    t = pos / 4.0
    sign = 1 - 2 * side
    inside = t + sign * (OFFSETS[-1] / 4)
    local = pos[:, None] + sign[:, None] * OFFSETS
    if (pos % 2 == 0).all():
        indices = np.minimum(
            np.maximum(0, local // 2), duration[:, None].astype(float) * 2 - 1
        ).astype(int)
        vals = batch.sim[i[:, None], indices]
        motion = batch.motion[i, np.minimum(pos // 2, (2 * duration).astype(int) - 1)]
        motion = np.where((t == 0) | (t == duration), 0, motion)
        read = np.zeros(len(batch.x), int)
    elif (pos % 2 == 1).all():
        vals, motion, read = interleaved(batch, i, local)
    else:
        raise ValueError("Separate the two temporal sampling phases")
    z = (vals - x[:, 13, None]) / np.maximum(x[:, 14, None], 1e-6)
    within = np.where(side == 0, t, duration - t)
    expected = np.where(side == 0, p[:, 0], 1 - p[:, 1])
    k = np.clip((8 * t / duration).astype(int), 0, 7)
    approx = p[np.arange(len(k)), 3 + k]
    m2 = np.where(side == 0, x[:, 1], x[:, 2])
    other = np.where(side == 0, x[:, 2], x[:, 1])
    prior_inside = np.where(side == 0, p[:, 3], p[:, -1])
    features = [
        side,
        within,
        duration - within,
        within / duration,
        duration,
        expected,
        expected * duration - within,
        p[:, 2],
        approx,
        prior_inside,
        (m2 - t) * sign,
        (other - t) * sign,
        (x[:, 5] - t) * sign,
        (x[:, 6] - t) * sign,
        (x[np.arange(len(i)), 18 + side] - t) * sign,
        x[:, 3],
        x[:, 8],
        x[:, 14],
        x[:, 17],
        motion,
        (inside < 0) | (inside > duration),
        z[:, 3],
        z[:, 4],
        z[:, :4].mean(1),
        z[:, 4:].mean(1),
        z[:, 4:].max(1),
        z[:, :4].max(1),
        z[:, 4] - z[:, 3],
        z[:, 4:6].mean(1) - z[:, 2:4].mean(1),
        z[:, 4:].mean(1) - z[:, :4].mean(1),
    ]
    return np.column_stack(features).astype(np.float32), read


def train(batch, prior, y):
    i, side, pos = grid(batch, stride=4)
    x, _ = matrix(batch, prior, i, side, pos)
    delta = (y[i, side] - pos / 4) * (1 - 2 * side)
    print("training grid", x.shape, flush=True)
    models = []
    for target in (np.abs(delta) <= 1, delta <= 0):
        model = HistGradientBoostingClassifier(
            learning_rate=0.095,
            max_iter=75,
            max_leaf_nodes=17,
            min_samples_leaf=70,
            max_bins=100,
            l2_regularization=1.5,
            early_stopping=False,
            random_state=44,
        )
        model.fit(x, target)
        models.append(model)
        print("fitted", len(models), flush=True)
    return models


def score(models, batch, prior):
    i, side, pos = grid(batch)
    x, _ = matrix(batch, prior, i, side, pos)
    shape = (len(batch.x), 2, int(batch.duration.max() * 2) + 1)
    near = np.zeros(shape, np.float32)
    cdf = np.zeros(shape, np.float32)
    near[i, side, pos // 2] = models[0].predict_proba(x)[:, 1]
    cdf[i, side, pos // 2] = models[1].predict_proba(x)[:, 1]
    return near, cdf


if __name__ == "__main__":
    from experiments.bounds import data

    from . import features
    from .corpus import OUT

    a = features.cached(2)
    b = features.cached(1)
    with np.load(data.OUT / "char2.npz") as f:
        y = f["y"]
    prior, cp = features.priors(a, y, b)
    models = train(a, prior, y)
    near, cdf = score(models, b, cp)
    p = features.baseline(a, y, b, prior, cp)
    np.savez(OUT / "cal.npz", near=near, cdf=cdf, **p)
    print("saved", near.shape)
