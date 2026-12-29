"""Apply frozen methods to both panels, with no access to reference boundaries."""

import argparse
import json
from collections import defaultdict

import numpy as np

from experiments.bounds import data, language
from experiments.refine import corpus, features
from experiments.selector import proposals, reserve

from . import bridge, calibrate, learned, panel, rank
from .panel import OUT


def index_name(name):
    return name + "_predictions.npz"


def validate(pred, duration):
    for key, values in pred.items():
        if values.shape != (len(duration), 3, 2):
            raise ValueError("Wrong dimensions " + key)
        valid = np.isfinite(values).all(2)
        a, b = values.transpose(2, 0, 1)
        if not (
            valid[:, 0].all()
            and np.all(np.isnan(values[~valid]))
            and not np.any(valid[:, 1:] & ~valid[:, :-1])
            and (a[valid] >= 0).all()
            and (b[valid] > a[valid]).all()
            and not (b > duration[:, None] + 1e-7).any()
        ):
            raise ValueError("Invalid intervals " + key)


def save(name, pred, duration, vid, who, line, checks):
    validate(pred, duration)
    np.savez(OUT / index_name(name), **pred)
    np.savez(OUT / f"{name}_index.npz", duration=duration, vid=vid, who=who, line=line)
    hashes = {
        f: data.digest(OUT / f)
        for f in (index_name(name), name + "_index.npz", "lock.json")
    }
    data.write(OUT / f"{name}_sealed.json", {"hashes": hashes, "checks": checks})
    print(name, len(line), sorted(pred))


def load_sealed(name):
    info = json.loads((OUT / f"{name}_sealed.json").read_text())
    for f, sha in info["hashes"].items():
        if data.digest(OUT / f) != sha:
            raise ValueError("Changed after prediction " + f)
    return calibrate.load(index_name(name)), calibrate.load(name + "_index.npz"), info


def broad(plan, model):
    z = calibrate.load("fresh.npz")
    signals = []
    out = defaultdict(list)
    for i, d in enumerate(z["duration"]):
        parts = z["sim"][i, :d], 1, d, z["prior"][i]
        signals.append(parts)
        candidates = rank.grid(d, 5)
        scores = z["pooled"][i, : len(candidates)]
        if not np.isfinite(scores).all():
            raise ValueError("Invalid control")
        row = {
            "IV5": rank.top(candidates, scores),
            "IV5Diverse": rank.top(candidates, scores, rank.GAP),
            **rank.controls(d, parts[-1]),
            **rank.methods(*parts, plan),
        }
        for k, p in row.items():
            out[k].append(p)
    pred = {k: np.stack(x) for k, x in out.items()}
    pred["Learned"] = learned.rerank(model, signals)
    save("broad", pred, z["duration"], z["vid"], z["who"], z["line"], plan["sample"])


def clip_check(ids, videos):
    """An additional raw-hash and CLIP near-duplicate check on decoded videos."""
    prev, _ = corpus.cohort()
    prev2, _ = reserve.reserve()
    with np.load(corpus.OUT / "seen.npz") as z:
        hashes = set(z["sha"])
        means = list(z["means"])
    for group, folder, sub in [
        (prev, corpus.OUT / "frames4", True),
        (prev2, reserve.FRAMES, False),
    ]:
        for v in group:
            with np.load(folder / f"{v}.npz") as f:
                x = f["x"][1::2] if sub else f["x"]
                means.append(bridge.unit(x.mean(0)))
                hashes.add(str(f["sha"]))
    keep = []
    matrix = np.stack(means)
    for v in ids:
        vec = bridge.unit(videos[v]["clip"].mean(0))
        sha = str(videos[v]["sha"])
        if sha in hashes or (matrix @ vec).max() >= 0.98:
            continue
        matrix = np.vstack([matrix, vec])
        hashes.add(sha)
        keep.append(v)
    return keep


def previous(rows, frames, words):
    x, p = zip(
        *(language.design(v, w) for v, w in zip(frames, words, strict=True)),
        strict=True,
    )
    s, m = features.signals(frames, words, max(map(len, frames)))
    batch = features.Batch(
        np.stack(x), np.stack(p), words, s, m, np.array([r[1] for r in rows])
    )
    train, y, _ = proposals.training()
    pairs, _ = proposals.candidates(train, y, batch)
    out = np.full((len(rows), 3, 2), np.nan)
    out[:, 0] = pairs[:, 0]
    return out


def direct(plan, model):
    rows, dur, _ = panel.reserve_rows()
    z = calibrate.load("fresh.npz")
    ids = [v for v in panel.subset(rows, dur) if v in z["vid"]]
    videos = {v: calibrate.load(v + ".npz") for v in ids}
    selected = clip_check(ids, videos)
    ix = np.flatnonzero(np.isin(z["vid"], selected))
    lines = z["line"][ix]
    refs = {r[3]: r for r in rows}
    test = [refs[k] for k in lines]
    controls, _, _ = load_sealed("broad")
    out = defaultdict(list)
    seq, clips, matched, frames = [], [], [], []
    durations = []
    counters = defaultdict(int)
    for i, (v, person, phrase, _) in zip(ix, test, strict=True):
        video = videos[v]
        j = counters[v]
        counters[v] += 1
        if z["vid"][i] != v or z["who"][i] != person or phrase != video["phrases"][j]:
            raise ValueError("Query order mismatch")
        raw, clip, q, prior = (
            video["frame"],
            video["clip"],
            video["words"][j],
            z["prior"][i],
        )
        for block in [raw, clip, video["video"], video["words"], video["plain"]]:
            if not np.allclose(np.linalg.norm(block, axis=1), 1.0, atol=1.0e-4):
                raise ValueError("Invalid embeddings")
        d = len(raw) / 4.0
        durations.append(d)
        frames.append(clip)
        if len(clip) != len(raw) // 2 or len(video["video"]) != (len(raw) + 7) // 8:
            raise ValueError("Index clock mismatch")
        paired = bridge.unit(
            np.stack(
                [
                    np.mean(f[1::2] if len(f) > 1 else f, axis=0)
                    for f in [raw[a : a + 8] for a in range(0, len(raw), 8)]
                ]
            )
        )
        signal = raw @ q, 0.25, d, prior
        joint = video["video"] @ q, 2.0, d, prior
        pooled = paired @ q, 2.0, d, prior
        seq.append(signal)
        clips.append(joint)
        matched.append(pooled)
        estimates = {
            "Baseline": rank.fixed_windows(raw, q),
            "Diverse": rank.fixed_windows(raw, q, gap=rank.GAP),
            "Stride5": rank.fixed_windows(raw, q, stride_s=5),
            "StrideQuarter": rank.fixed_windows(raw, q, stride_s=0.25),
            "Plain": rank.fixed_windows(raw, video["plain"][j]),
            "Fixed8": rank.fixed_windows(raw, q, width_s=8, gap=rank.GAP),
            "CLIP5": rank.fixed_windows(clip, z["words"][i], fps=2),
            **rank.controls(d, prior),
            **rank.methods(*signal, plan),
            "Joint": rank.methods(*joint, plan)["MultiPrior"],
            "Matched": rank.methods(*pooled, plan)["MultiPrior"],
        }
        for k, p in estimates.items():
            out[k].append(p)
    pred = {k: np.stack(x) for k, x in out.items()}
    pred["Learned"] = learned.rerank(model, seq)
    pred["JointLearned"] = learned.rerank(model, clips)
    pred["MatchedLearned"] = learned.rerank(model, matched)
    pred["Query"] = previous(test, frames, z["words"][ix])
    # The two public archives differ in their last partial second. Keep each on its own clock.
    iv = {k: controls[k][ix] for k in ["IV5", "MultiPrior", "Learned"]}
    validate(iv, z["duration"][ix])
    info = dict(
        reserve.fingerprint(selected, test),
        frames_4fps=sum(len(videos[v]["frame"]) for v in selected),
        joint_vectors=sum(len(videos[v]["video"]) for v in selected),
        excluded_clip=len(ids) - len(selected),
        max_iv_clock_delta=float(
            np.max(np.abs(z["duration"][ix] - np.array(durations)))
        ),
    )
    save("direct", pred, np.array(durations), z["vid"][ix], z["who"][ix], lines, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["broad", "direct"])
    args = parser.parse_args()
    plan = calibrate.verify()
    m = learned.fit()
    {"broad": broad, "direct": direct}[args.stage](plan, m)
