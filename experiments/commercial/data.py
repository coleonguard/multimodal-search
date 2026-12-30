"""Only CC BY 4.0 inputs. Fetch pinned artifacts with --download, offline otherwise."""

import argparse
import hashlib
import tarfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pyarrow.parquet as pq

DATA = Path("data/licensed")
BREAKFAST = (
    "Serrelab/breakfast-actions/resolve/fff79078e53e2ad6524d1a716bba06f0edb4fb58"
)
FINEART = "lerobot/FineART/resolve/15746b76ddc21ffd38d73888fefe2e7a1496385b"
BASE = "https://huggingface.co/datasets/"
BF = {
    "segmentation_coarse.tar.gz": (
        291172,
        "b9929b596a84f92622c2bf690b24b68ccf399cc7edd7254ac3e3fb0848217945",
    ),
    "breakfast_data.tar.gz": (
        998401265,
        "0546d796d683cc1f42bdd9e5944523ae1f4e0f573bf108b913c1f3100a4363e9",
    ),
}
ART = {
    "file-070.parquet": (
        115647957,
        "4732f1a3b4bba392282ea04f39dbce727e2f52bfbe86eaeb5616abb3e4bd45be",
    ),
    "file-140.parquet": (
        113433713,
        "852f9da02df86e6e931757df488ca6e963932e71eb6023e2b2d6094dc2591aa0",
    ),
    "file-210.parquet": (
        77521971,
        "ddc46138853e697a492705f01a3d6427fd90538358d8ac41deb12b855a229df5",
    ),
}
SMOKE = {
    "data/chunk-000/file-000.parquet": (
        115974783,
        "97fee4d6cc20084656b2e972c37b60d9ce390edc34efb719eb67d2eac63f79c2",
    ),
    "videos/observation.images.cam_high/chunk-000/file-000.mp4": (
        2558513,
        "3ebbb940c11a58bea87cac3d7c8d0060a1a9079096c6aca50723c3e18d5f6401",
    ),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(source, files, download=False):
    for name, (size, sha) in files.items():
        path = DATA / Path(name).name
        if download and not path.exists():
            DATA.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".part")
            with tmp.open("ab") as out:
                while out.tell() < size:
                    start = out.tell()
                    end = min(start + (16 << 20), size) - 1
                    req = Request(
                        f"{BASE}{source}/{name}",
                        headers={"Range": f"bytes={start}-{end}"},
                    )
                    with urlopen(req, timeout=120) as response:
                        if response.status == 206:
                            if (
                                response.headers.get("Content-Range")
                                != f"bytes {start}-{end}/{size}"
                            ):
                                raise ValueError(f"Wrong byte range for {name}")
                        elif response.status != 200 or start:
                            raise ValueError(f"Could not resume {name}")
                        while block := response.read(1 << 20):
                            out.write(block)
                        if out.tell() <= start:
                            raise ValueError(f"Empty response for {name}")
            if digest(tmp) != sha:
                tmp.unlink()
                raise ValueError(f"Bad download for {name}")
            tmp.replace(path)
        if path.stat().st_size != size or digest(path) != sha:
            raise ValueError(f"Unexpected input {path}")


def subtasks(shard):
    """Read one persistent annotation per episode, never the repeated frame copies."""
    p = pq.ParquetFile(DATA / shard)
    for i in range(p.num_row_groups):
        batch = next(
            p.iter_batches(
                1,
                row_groups=[i],
                columns=["frame_index", "episode_index", "language_persistent"],
            )
        )
        row = batch.to_pylist()[0]
        n = p.metadata.row_group(i).num_rows
        labels = [r for r in row["language_persistent"] if r["style"] == "subtask"]
        times = np.array([r["timestamp"] for r in labels] + [n / 30])
        if (
            row["frame_index"] != 0
            or not labels
            or times[0] < 0
            or not np.all(np.diff(times) > 0)
        ):
            raise ValueError(f"Invalid timeline in {shard} group {i}")
        yield row["episode_index"], times, labels


def fineart():
    verify(FINEART + "/data/chunk-000", ART)
    rows = {}
    for shard in ART:
        for episode, times, _ in subtasks(shard):
            if episode == 0 or episode in rows:
                raise ValueError("Duplicate or reserved episode")
            rows[episode] = np.diff(times)
    return len(rows), np.concatenate(list(rows.values()))


def annotations(people):
    result = {}
    with tarfile.open(DATA / "segmentation_coarse.tar.gz") as archive:
        for item in archive:
            name = Path(item.name).name
            if not (
                name.endswith(".txt") and "_cam01_" in name and int(name[1:3]) in people
            ):
                continue
            segments = []
            for line in archive.extractfile(item).read().decode().splitlines():
                bounds, label = line.split()
                a, b = map(int, bounds.split("-"))
                segments.append((label, (a - 1) / 15, b / 15))
            result[name] = segments
    return result


def sample(raw):
    """Four samples/s from 15 Hz Fisher features. Fill empty tracking bins."""
    data = np.fromstring(raw, dtype=np.float32, sep=" ").reshape(-1, 65)
    if not np.array_equal(data[:, 0], np.arange(len(data))):
        raise ValueError("Unexpected frame numbers")
    x = data[:, 1:]
    valid = np.flatnonzero(x.any(axis=1))
    if not len(valid):
        raise ValueError("No visual features")
    ticks = np.arange(0, len(x) * 4, 15) // 4
    # Use the nearest valid observation, including at the beginning of a track.
    indices = np.searchsorted(valid, ticks)
    before, after = (
        valid[np.maximum(0, indices - 1)],
        valid[np.minimum(len(valid) - 1, indices)],
    )
    frames = x[np.where(ticks - before <= after - ticks, before, after)]
    return frames / np.linalg.norm(frames, axis=1, keepdims=True), len(x) / 15


def breakfast(people):
    verify(BREAKFAST, BF)
    labels = annotations(people)
    clips = {}
    dropped = []
    with tarfile.open(
        DATA / "breakfast_data.tar.gz", mode="r|gz", bufsize=1 << 20
    ) as archive:
        for item in archive:
            name = Path(item.name).name
            if name not in labels or not item.name.startswith("breakfast_data/s1/"):
                continue
            segments = labels.pop(name)
            frames, duration = sample(archive.extractfile(item).read())
            if abs(segments[-1][-1] - duration) > 1:
                dropped.append(name)
                continue
            clips[name] = (
                frames,
                duration,
                [(l, a, b) for l, a, b in segments if l != "SIL"],
            )
    if labels or {int(k[1:3]) for k in clips} != set(people):
        raise ValueError("Incomplete Breakfast split")
    return clips, sorted(dropped)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Also fetch the separate end-to-end example",
    )
    args = parser.parse_args()
    verify(BREAKFAST, BF, args.download)
    verify(FINEART + "/data/chunk-000", ART, args.download)
    if args.smoke:
        verify(FINEART, SMOKE, args.download)
