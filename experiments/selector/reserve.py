"""Reserve new videos before fitting. Save only hashes and normalized frame vectors."""

import argparse
import csv
import hashlib
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from experiments.bounds import data, language
from experiments.refine import corpus

OUT = Path("runs/selector")
FRAMES = OUT / "frames"
CAP = 8


def reserve(fetch=False):
    previous, old = corpus.cohort(fetch)
    training = language.annotations(fetch)
    exclude = {corpus.phrase(r[2]) for r in training + old}
    with zipfile.ZipFile(data.checked("char.zip", fetch)) as z:
        actors = {
            r["id"]: r["subject"]
            for r in csv.DictReader(
                io.StringIO(z.read("Charades/Charades_v1_test.csv").decode())
            )
        }
    if set(actors.values()) & {r[1] for r in training}:
        raise ValueError("Fitting or calibration actor in test")
    rows = []
    for i, line in enumerate(
        corpus.asset("raw_test.txt", fetch).read_text().splitlines()
    ):
        meta, q = line.split("##")
        v, a, b = meta.split()
        if float(b) <= float(a) or v in previous or corpus.phrase(q) in exclude:
            continue
        rows.append((v, actors[v], q.strip().casefold(), i))

    def order(v):
        return hashlib.sha256(("selector-v1:" + v).encode()).digest()

    chosen = []
    for person in sorted(set(actors.values())):
        videos = {v for v, a, *_ in rows if a == person}
        chosen.extend(sorted(videos, key=order)[:CAP])
    return sorted(chosen, key=order), [r for r in rows if r[0] in chosen]


def fingerprint(videos, rows):
    return {
        "videos": len(videos),
        "queries": len(rows),
        "participants": len({r[1] for r in rows}),
        "video_digest": hashlib.sha256(" ".join(videos).encode()).hexdigest(),
        "query_digest": hashlib.sha256(
            np.array([r[3] for r in rows], dtype="<i8").tobytes()
        ).hexdigest(),
    }


def extract(fetch, workers):
    FRAMES.mkdir(exist_ok=True, parents=True)
    videos, rows = reserve(fetch)
    plan = fingerprint(videos, rows)
    print("Reserved", plan, flush=True)
    data.write(OUT / "reservation.json", plan)
    todo = [v for v in videos if not (FRAMES / f"{v}.npz").exists()]
    if not todo:
        return
    if not fetch:
        raise ValueError("Use --download for uncached videos")
    members = corpus.directory()
    model = corpus.session(corpus.asset("vision_model.onnx", fetch))
    start = time.monotonic()

    def process(v):
        raw = corpus.video(members[v])
        # Same phase and normalization as the previous study. Skip interleaved frames.
        x = corpus.encode(model, corpus.frames(raw)[1::2])
        tmp = FRAMES / f"{v}.part.npz"
        np.savez(tmp, x=x, sha=hashlib.sha256(raw).hexdigest())
        tmp.replace(FRAMES / f"{v}.npz")
        return len(x)

    failed = []
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(process, v): v for v in todo}
        for i, future in enumerate(as_completed(jobs), 1):
            try:
                length = future.result()
                print(
                    i,
                    len(todo),
                    jobs[future],
                    length,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            except (OSError, ValueError, RuntimeError) as err:
                print("Failed", jobs[future], repr(err), flush=True)
                failed.append(jobs[future])
    if failed:
        raise RuntimeError(f"Retry missing videos before prediction: {failed}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", default=4, type=int)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    extract(args.download, args.workers)
