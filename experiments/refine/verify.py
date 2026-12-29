"""Check the timestamp convention and feature compatibility using fitting clips only."""

import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from experiments.bounds import data, language

from . import corpus


def check():
    rows = language.annotations(False)
    with np.load(data.OUT / "char2.npz") as d:
        candidates = {rows[j][0] for j in d["ids"]}
    ids = sorted(
        candidates, key=lambda v: hashlib.sha256(("verify-v1:" + v).encode()).digest()
    )[:8]
    members = corpus.directory()
    with ThreadPoolExecutor(4) as pool:
        pending = [pool.submit(corpus.video, members[v]) for v in ids]
        cache, _ = language.visual(False)
        model = corpus.session(corpus.asset("vision_model.onnx", False))
        same = []
        offsets = []
        identity = []
        ref = np.vstack([cache[v] for v in ids])
        owners = np.repeat(ids, [len(cache[v]) for v in ids])
        for v, f in zip(ids, pending, strict=True):
            decoded = corpus.frames(f.result())[1::2]
            n = min(len(decoded), len(cache[v]))
            times = np.linspace(1, n - 2, 5).round().astype(int)
            probe = corpus.encode(model, decoded[times])
            sim = probe @ cache[v].T
            same.extend(sim[np.arange(len(times)), times].tolist())
            offsets.extend(np.abs(sim.argmax(1) - times).tolist())
            identity.extend((owners[(probe @ ref.T).argmax(1)] == v).tolist())
    r = {
        "training_videos": len(ids),
        "frames": len(same),
        "same_clip": sum(identity),
        "nearest_exact_index": offsets.count(0),
        "nearest_within_one_sample": sum(o <= 1 for o in offsets),
        "median_cosine": float(np.median(same)),
        "min_cosine": min(same),
    }
    print(r)
    data.write(corpus.OUT / "verify.json", r)


if __name__ == "__main__":
    check()
