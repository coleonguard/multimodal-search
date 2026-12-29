"""Make the same 16 observations per interval available to all visual selectors."""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments.bounds import data, language
from experiments.refine import corpus, features, text

from . import proposals, reserve
from .reserve import FRAMES, OUT

SLOTS = 16
RANK = 24


@dataclass
class Evidence:
    pairs: np.ndarray
    prior: np.ndarray
    duration: np.ndarray
    tape: np.ndarray
    text_pc: np.ndarray
    reads: np.ndarray
    who: np.ndarray

    def save(self, panel):
        np.savez(OUT / f"evidence_{panel}.npz", **vars(self))


def load(panel):
    with np.load(OUT / f"evidence_{panel}.npz") as f:
        return Evidence(**f)


def indices(pairs, n):
    start, stop = pairs[..., :1], pairs[..., 1:]
    offset = (np.arange(4) + 0.5) / 2
    t = np.concatenate(
        [
            start - offset[::-1],
            start + (stop - start) * ((np.arange(8) + 0.5) / 8),
            stop + offset,
        ],
        axis=-1,
    )
    i = np.floor(t * 2).astype(int)
    return i.clip(0, n - 1), (i >= 0) & (i < n)


def projection(visuals, ids):
    # Only fitting clips determine the frame subspace. Center within each video.
    samples = []
    for v in sorted(set(ids)):
        x = visuals[v]
        samples.append(x[np.linspace(0, len(x) - 1, 8).round().astype(int)] - x.mean(0))
    a = np.vstack(samples).astype(float)
    _, vectors = np.linalg.eigh(a.T @ a)
    axes = vectors[:, -RANK:]
    # Resolve the arbitrary sign of eigenvectors.
    signs = np.sign(axes[np.abs(axes).argmax(0), np.arange(RANK)])
    return (axes * signs).astype(np.float32)


def collect(visuals, ids, batch, pairs, prior, axes):
    tapes, reads = [], []
    for i, v in enumerate(ids):
        x = visuals[v]
        if 2 * batch.duration[i] != len(x):
            raise ValueError("Feature clock mismatch")
        ix, valid = indices(pairs[i], len(x))
        reads.append(len(np.unique(ix)))
        grid = x[ix]
        z = grid @ batch.words[i]
        # These clip-level statistics are already available to the Query model.
        mean, sd = batch.x[i, 13:15]
        relative = (z - mean) / max(1e-6, sd)
        # An unordered reference shared between candidates avoids encoding position.
        context = grid.reshape(-1, x.shape[1]).mean(0)
        centered = grid - context
        residual = np.linalg.norm(centered, axis=-1)
        basic = np.stack([z, relative, residual, valid], axis=-1).astype(np.float32)
        tapes.append(np.concatenate([basic, centered @ axes], axis=-1))
    return Evidence(
        pairs,
        prior,
        batch.duration,
        np.stack(tapes),
        batch.words @ axes,
        np.array(reads),
        batch.who,
    )


def historical():
    rows = language.annotations(False)
    visuals, _ = language.visual(False)
    for k, name in [(2, "fit"), (1, "cal"), (0, "replay")]:
        with np.load(data.OUT / f"char{k}.npz") as parts:
            ids = [rows[j][0] for j in parts["ids"]]
        if k == 2:
            axes = projection(visuals, ids)
            np.save(OUT / "axes.npy", axes)
        batch = features.cached(k)
        with np.load(OUT / f"{name}.npz") as pred:
            e = collect(visuals, ids, batch, pred["pairs"], pred["prior"], axes)
        e.save(name)
        print(name, e.tape.shape, e.reads.mean(), flush=True)


def vectors(folder: Path, ids, stride=False):
    x, hashes = {}, []
    for v in ids:
        with np.load(folder / f"{v}.npz") as z:
            x[v] = z["x"][1::2] if stride else z["x"]
            hashes.append(str(z["sha"]))
    return x, hashes


def means(x):
    return corpus.unit(np.stack([v.mean(0) for v in x.values()]))


def screen(ids):
    old, _ = corpus.cohort()
    prev, ph = vectors(corpus.OUT / "frames4", old, True)
    fresh, fh = vectors(FRAMES, ids)
    with np.load(corpus.OUT / "seen.npz") as s:
        original, hashes = s["means"], set(s["sha"])
    vec = means(fresh)
    past = vec @ means(prev).T
    fit = vec @ original.T
    known = hashes | set(ph)
    mutual = vec @ vec.T
    keep = []
    dropped = []
    for i, h in enumerate(fh):
        if (
            h in known
            or max(fit[i].max(), past[i].max()) >= 0.98
            or np.any(mutual[i, keep] >= 0.98)
        ):
            dropped.append(ids[i])
            continue
        keep.append(i)
        known.add(h)
    report = {
        "screened_out": len(dropped),
        "max_cosine_training_archive": float(fit.max()),
        "max_cosine_previous_test": float(past.max()),
        "max_cosine_within_retained": float(
            np.tril(mutual[np.ix_(keep, keep)], -1).max()
        ),
        "frames_indexed": sum(len(x) for x in fresh.values()),
    }
    return {ids[i]: fresh[ids[i]] for i in keep}, report


def query_vectors(rows):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(corpus.asset("tokenizer.json", False)))
    tokenizer.enable_padding(pad_id=49407, pad_token="<|endoftext|>")
    model = corpus.session(corpus.asset("text_model_fp16.onnx", False))
    return text.encode(model, tokenizer, [r[2] for r in rows])


def fresh_panel():
    ids, rows = reserve.reserve()
    visuals, report = screen(ids)
    kept = [r for r in rows if r[0] in visuals]
    report.update(reserve.fingerprint(list(visuals), kept))
    print("Screened sample", report, flush=True)
    q = query_vectors(kept)
    build("fresh", visuals, kept, q)
    np.save(OUT / "accepted.npy", np.array([r[3] for r in kept]))
    data.write(OUT / "cohort.json", report)


def earlier_panel():
    ids, rows = corpus.cohort()
    visuals, _ = vectors(corpus.OUT / "frames4", ids, True)
    with np.load(corpus.OUT / "text.npz") as text_cache:
        q = text_cache["x"]
    build("previous", visuals, rows, q)
    ev = load("previous")
    with np.load(corpus.OUT / "test.npz") as original:
        np.testing.assert_allclose(ev.pairs[:, 0], original["Query"], atol=1e-7)
        np.testing.assert_array_equal(ev.pairs[:, 1], original["5s"])


def build(panel, visuals, kept, q):
    vids = [r[0] for r in kept]
    frames = [visuals[v] for v in vids]
    x, p = zip(
        *(language.design(x, w) for x, w in zip(frames, q, strict=True)), strict=True
    )
    who = np.array([r[1] for r in kept])
    sim, motion = features.signals(frames, q, max(map(len, frames)))
    batch = features.Batch(np.stack(x), np.stack(p), q, sim, motion, who)
    al, y, _ = proposals.training()
    pairs, prior = proposals.candidates(al, y, batch)
    evidence = collect(visuals, vids, batch, pairs, prior, np.load(OUT / "axes.npy"))
    evidence.save(panel)


if __name__ == "__main__":
    {"prepare": historical, "previous": earlier_panel, "fresh": fresh_panel}[
        sys.argv[1]
    ]()
