"""Generate candidate pairs. Produce honest predictions for training the selector."""

import numpy as np
from sklearn.model_selection import GroupKFold

from experiments.bounds import data, language
from experiments.refine import corpus, features

from .reserve import OUT


def subset(batch, ix):
    return features.Batch(
        *(
            v[ix]
            for v in (batch.x, batch.p, batch.words, batch.sim, batch.motion, batch.who)
        )
    )


def candidates(train, y, sample):
    if set(train.who) & set(sample.who):
        raise ValueError("Participants overlap")
    priors, prior = features.priors(train, y, sample)
    result = features.baseline(train, y, sample, priors, prior)
    return np.stack([result["Query"], result["5s"]], axis=1), prior


def crossfit(train, y, keys):
    pairs = np.empty((len(y), 2, 2))
    priors = np.empty((len(y), 11))
    folds = np.full(len(y), -1)
    info = []
    for j, (left, right) in enumerate(GroupKFold(5).split(y, groups=train.who)):
        blocked = set(keys[right])
        fit = left[[key not in blocked for key in keys[left]]]
        a, b = subset(train, fit), subset(train, right)
        pairs[right], priors[right] = candidates(a, y[fit], b)
        folds[right] = j
        info.append(
            {
                "fit": len(fit),
                "held": len(right),
                "removed": len(left) - len(fit),
                "people": len(set(b.who)),
            }
        )
        print("out of fold", j, info[-1], flush=True)
    if np.any(folds < 0):
        raise AssertionError("Incomplete out-of-fold predictions")
    return pairs, priors, folds, info


def training():
    batch = features.cached(2)
    with np.load(data.OUT / "char2.npz") as f:
        y, ids = f["y"], f["ids"]
    rows = language.annotations(False)
    keys = np.array([corpus.phrase(rows[i][2]) for i in ids])
    return batch, y, keys


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    train, y, keys = training()
    pairs, prior, fold, info = crossfit(train, y, keys)
    np.savez(OUT / "fit.npz", pairs=pairs, prior=prior, fold=fold)
    data.write(OUT / "folds.json", info)
    for k, name in [(1, "cal"), (0, "replay")]:
        sample = features.cached(k)
        pairs, prior = candidates(train, y, sample)
        if k == 0:
            with np.load(data.OUT / "estimates.npz") as original:
                np.testing.assert_allclose(pairs[:, 0], original["Query"], atol=1e-7)
                np.testing.assert_array_equal(pairs[:, 1], original["5s"])
        np.savez(OUT / (name + ".npz"), pairs=pairs, prior=prior)
        print(name, len(pairs), "predicted", flush=True)


if __name__ == "__main__":
    main()
