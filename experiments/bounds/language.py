"""Prepare the train-only, participant-disjoint Charades-STA search experiment."""

import argparse
import csv
import hashlib
import io
import re
import zipfile
from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d

from experiments.pilot.methods import anchored, contrast, windows

from .data import META, OUT, checked, write


def annotations(fetch):
    with zipfile.ZipFile(checked("char.zip", fetch)) as z:
        actors = {
            r["id"]: r["subject"]
            for r in csv.DictReader(
                io.StringIO(z.read("Charades/Charades_v1_train.csv").decode())
            )
        }
    rows = []
    for line in checked("char.txt", fetch).read_text().splitlines():
        meta, phrase = line.split("##")
        v, a, b = meta.split()
        if float(a) < float(b):
            rows.append((v, actors[v], phrase.strip().casefold(), float(a), float(b)))
    # The cache assigns consecutive IDs after dropping four inverted windows.
    if len(rows) != 12404 or len({(v, q) for v, _, q, *_ in rows}) != len(rows):
        raise ValueError("Unexpected annotations")
    return rows


def texts(rows, fetch):
    x = np.empty((len(rows), 512), np.float32)
    available = []
    for part in ("train", "validation"):
        with np.load(checked(part + ".npz", fetch), allow_pickle=False) as d:
            x[d["qid"]] = d["text"]
            available.extend(d["qid"].tolist())
    if sorted(available) != list(range(len(rows))) or not np.allclose(
        np.linalg.norm(x, axis=1), 1, atol=0.001
    ):
        raise ValueError("Invalid query cache")
    idx = defaultdict(list)
    for i, row in enumerate(rows):
        idx[row[2]].append(i)
    repeats = [v for v in idx.values() if len(v) > 1]
    if len(repeats) != 1152 or any(np.min(x[v] @ x[v[0]]) < 0.9999 for v in repeats):
        raise ValueError("Query IDs do not align with the annotations")
    return x


def visual(fetch):
    x = {}
    hashes = {}
    for file in sorted(META["packs"]):
        with zipfile.ZipFile(checked("b32/" + file, fetch)) as z:
            for member in z.namelist():
                with np.load(io.BytesIO(z.read(member)), allow_pickle=False) as d:
                    name = str(d["vid"])
                    if name in x or not np.allclose(
                        d["time_sec"], 0.25 + 0.5 * np.arange(len(d["embedding"]))
                    ):
                        raise ValueError(
                            "Unexpected visual clock or duplicate ID " + name
                        )
                    v = d["embedding"].astype(np.float32)
                    x[name] = v / np.linalg.norm(v, axis=1, keepdims=True)
                    hashes[name] = str(d["source_sha"])
    return x, hashes


def split(rows, visuals, hashes):
    video = sorted({r[0] for r in rows})
    if set(visuals) != set(video):
        raise ValueError("Inconsistent coverage")
    who = {v: a for v, a, *_ in rows}
    order = sorted(
        set(who.values()),
        key=lambda a: hashlib.sha256(("bounds-v1:" + a).encode()).digest(),
    )
    # Preserve holdout, then calibration. Drop conflicting sources on the fitting side.
    n = round(len(order) * 0.2)
    actor_to_fold = {a: min(2, i // n) for i, a in enumerate(order)}
    folds = {v: actor_to_fold[who[v]] for v in video}
    avg = np.stack([visuals[v].mean(0) for v in video])
    avg /= np.linalg.norm(avg, axis=1, keepdims=True)
    rejected = set()
    for i in range(0, len(video), 256):
        scores = avg[i : i + 256] @ avg.T
        l, r = np.where(scores >= 0.98)
        for a, b in zip(l + i, r, strict=True):
            if folds[video[a]] > folds[video[b]]:
                rejected.add(video[a])
    assigned = {}
    for v in sorted(video, key=folds.get):
        if assigned.setdefault(hashes[v], folds[v]) != folds[v]:
            rejected.add(v)
    split = np.full(len(rows), -1, np.int16)
    seen = {}
    for fold in range(3):
        for i, (v, _, q, *_) in enumerate(rows):
            if folds[v] != fold or v in rejected:
                continue
            phrase = " ".join(re.findall(r"\w+", q))
            if seen.setdefault(phrase, fold) == fold:
                split[i] = fold
    return split, len(rejected)


def span(signals, hit):
    # M2 from the pilot, with the same durations in seconds on the 2 Hz grid.
    start, end = hit.start, hit.end
    n = len(signals)
    a, b = max(0, start - 16), min(n, end + 16)
    limit = np.quantile(signals[a:b], 0.6)
    while a > max(0, start - 60) and signals[a : a + 4].mean() >= limit:
        a -= 1
    while b < min(n, end + 60) and signals[b - 4 : b].mean() >= limit:
        b += 1
    p = start + int(np.argmax(signals[start:end]))
    l, r = anchored(b - a, p - a)
    scores = contrast(signals[a:b], l, r, 2, 0.75, 60)
    i = int(scores.argmax())
    return (hit.score + float(scores[i])) * 0.5, (a + l[i]) * 0.5, (a + r[i]) * 0.5


def design(x, q):
    s = x @ q
    dur = len(s) * 0.5
    hits = windows(x, q, stride=2, width=10)
    h = hits[0]
    scored = sorted([span(s, h) for h in hits], key=lambda r: -r[0])
    top, a, b = scored[0]
    peak = (int(np.argmax(s)) + 0.5) * 0.5
    center = (h.start + h.end) * 0.25
    change = np.r_[0, 1 - np.sum(x[1:] * x[:-1], axis=1), 0]
    change = gaussian_filter1d(change, 0.7)

    def nearby(t):
        k = int(t * 2)
        grid = np.arange(max(0, k - 4), min(len(change), k + 5))
        nearness = change[grid] - 0.018 * np.abs(grid - k)
        return grid[np.argmax(nearness)] * 0.5

    left, right = nearby(a), nearby(b)
    if right - left < 0.5:
        left, right = a, b
    # A fixed number of relative-time samples keeps the learner independent of clip length.
    grid = (np.arange(24) + 0.5) / 24
    curve = np.interp(grid, (np.arange(len(s)) + 0.5) / len(s), s)
    jumps = np.interp(grid, np.arange(len(change)) / len(s), change)
    z = (curve - s.mean()) / max(1e-6, s.std())
    fields = [
        dur,
        a,
        b,
        b - a,
        dur - b,
        center,
        peak,
        top,
        h.score,
        center / dur,
        peak / dur,
        a / dur,
        b / dur,
        np.mean(s),
        np.std(s),
        s.min(),
        s.max(),
        h.score - hits[-1].score,
        np.mean([t[1] for t in scored[:3]]),
        np.mean([t[2] for t in scored[:3]]),
        left,
        right,
    ]
    return np.r_[fields, z, jumps], np.array(
        [h.start * 0.5, h.end * 0.5, a, b, left, right]
    )


def main(fetch):
    rows = annotations(fetch)
    q = texts(rows, fetch)
    v, keys = visual(fetch)
    folds, rejected = split(rows, v, keys)
    report = {
        "invalid_intervals_removed": 4,
        "duplicate_videos_removed": rejected,
        "excluded_queries": int((folds < 0).sum()),
        "items": {},
    }
    for k, stage in enumerate(("holdout", "calibration", "fit")):
        ids = np.flatnonzero(folds == k)
        report["items"][stage] = {
            "queries": len(ids),
            "videos": len({rows[i][0] for i in ids}),
            "participants": len({rows[i][1] for i in ids}),
            "id_sha256": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
        }
    print(report, flush=True)
    write(OUT / "split.json", report)
    for k in (2, 1, 0):
        ids = np.flatnonzero(folds == k)
        features, proposals = zip(
            *(design(v[rows[i][0]], q[i]) for i in ids), strict=True
        )
        np.savez(
            OUT / f"char{k}.npz",
            ids=ids,
            who=np.array([rows[i][1] for i in ids]),
            x=np.stack(features),
            p=np.stack(proposals),
            y=np.array([rows[i][3:] for i in ids]),
        )
        print("features ready", k, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    main(p.parse_args().download)
