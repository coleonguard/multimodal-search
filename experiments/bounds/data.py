"""Download pinned visual data, validate files and pool dense features."""

import argparse
import hashlib
import io
import json
import os
import time
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

HERE = Path(__file__).parent
ROOT = Path(os.getenv("BOUNDS_DATA", "data/bounds"))
OUT = Path("runs/bounds")
OUT.mkdir(exist_ok=True, parents=True)
META = json.loads((HERE / "assets.json").read_text())
SPECS = {"gtea": (15, 4, 10), "50salads": (30, 5, 17)}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def download(path, url, size):
    part = path.with_suffix(path.suffix + ".part")
    path.parent.mkdir(exist_ok=True, parents=True)
    with part.open("ab") as out:
        fails = 0
        while out.tell() < size:
            start = out.tell()
            end = min(size, start + (24 << 20))
            try:
                req = Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
                with urlopen(req, timeout=90) as response:
                    if response.status == 206:
                        if (
                            response.headers["Content-Range"]
                            != f"bytes {start}-{end - 1}/{size}"
                        ):
                            raise ValueError("Unexpected byte range")
                    elif start:
                        raise ValueError("Server cannot resume partial file")
                    while chunk := response.read(1 << 18):
                        out.write(chunk)
                if out.tell() == start:
                    raise OSError("Empty download")
                fails = 0
            except OSError:
                fails += 1
                if fails > 4:
                    raise
                time.sleep(fails)
    part.replace(path)


def checked(name, fetch=False):
    if name.startswith("b32/"):
        file = name.split("/")[1]
        url = META["packs_url"] + file
        size, expected = META["packs"][file]
    else:
        url, size, expected = META["assets"][name]
    p = ROOT / name
    if fetch and not p.exists():
        download(p, url, size)
    if p.stat().st_size != size or digest(p) != expected:
        raise ValueError(f"Invalid data file {p}")
    return p


def prepare(ds, fetch):
    fps, folds, _labels = SPECS[ds]
    step = fps // 5
    dest = OUT / ds
    dest.mkdir(exist_ok=True)
    seen = {}
    records = []
    with zipfile.ZipFile(checked(ds + ".zip", fetch)) as z:

        def read(key):
            return z.read(ds + "/" + key).decode().splitlines()

        classes = {name: int(i) for i, name in (r.split() for r in read("mapping.txt"))}
        for fold in range(folds):
            names = read(f"splits/test.split{fold + 1}.bundle")
            for name in names:
                vid = name[:-4]
                actor = vid.split("_")[0] if ds == "gtea" else vid.split("-")[1]
                if seen.setdefault(actor, fold) != fold:
                    raise ValueError("Actor shared across folds")
                y = np.asarray(
                    [classes[k] for k in read("groundTruth/" + name)], np.int16
                )
                x = np.load(
                    io.BytesIO(z.read(ds + "/features/" + vid + ".npy")),
                    allow_pickle=False,
                ).T
                if len(y) != len(x) or x.shape[1] != 2048 or not np.isfinite(x).all():
                    raise ValueError((vid, len(y), x.shape))
                # Average features only, leaving references at the native frame rate.
                x = np.add.reduceat(x, np.arange(0, len(x), step), axis=0)
                x /= np.maximum(1e-8, np.linalg.norm(x, axis=1, keepdims=True))
                np.savez(dest / (vid + ".npz"), x=x, y=y)
                records.append(
                    {"vid": vid, "actor": actor, "fold": fold, "frames": len(y)}
                )
            print(ds, "fold", fold + 1, len(records), flush=True)
    if len({r["vid"] for r in records}) != {"50salads": 50, "gtea": 28}[ds]:
        raise ValueError("Incomplete archive")
    write(dest / "manifest.json", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=SPECS)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    prepare(a.dataset, a.download)
