"""Sample fresh participants, decode timestamped frames and cache only their vectors."""

import argparse
import csv
import hashlib
import io
import re
import struct
import subprocess
import tempfile
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from experiments.bounds import data, language

OUT = Path("runs/refine")
OUT.mkdir(parents=True, exist_ok=True)
ZIP = "https://huggingface.co/datasets/linxxx3/Charades_v1_480/resolve/c70dca6f8edd3e8b9c0f7ba861de42441159b7e5/Charades/Charades_v1_480.zip"
SIZE = 16339546533
TAIL = "6b81d5b113b3419a173e6a23cf5ae4e175927bed432cada65474c8bbe6ed05d7"
MODEL = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/"
LABEL = "https://huggingface.co/datasets/yeliudev/VideoMind-Dataset/resolve/main/charades_sta/charades_sta_test.txt"
ASSETS = {
    "vision_model.onnx": (
        MODEL + "onnx/vision_model.onnx",
        351685709,
        "fd6e1402a588279d1723c7534d4bcba5bc0b14b47dfab0e46f8c47b8270d7d40",
    ),
    "text_model_fp16.onnx": (
        MODEL + "onnx/text_model_fp16.onnx",
        127339794,
        "df587ffbf248bf20d44fa6e16adc5ebc27ead691860e5333dbdaab5fd6bf3f6e",
    ),
    "tokenizer.json": (
        MODEL + "tokenizer.json",
        2224119,
        "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    ),
    "raw_test.txt": (
        LABEL,
        None,
        "fab341679c20b0917173dcffffde367a71113fe63f3a645558cef2ebfbfefb55",
    ),
}


def asset(name, fetch):
    url, size, digest = ASSETS[name]
    path = OUT / name
    if not path.exists() and fetch:
        if size is None:
            with urlopen(url, timeout=90) as r:
                path.write_bytes(r.read())
        else:
            data.download(path, url, size)
    if data.digest(path) != digest:
        raise ValueError("Bad input " + name)
    return path


def phrase(x):
    return " ".join(re.findall(r"\w+", x.casefold()))


def cohort(fetch=False):
    train = language.annotations(fetch)
    seen = {phrase(q) for _, _, q, *_ in train}
    with zipfile.ZipFile(data.checked("char.zip", fetch)) as z:
        actors = {
            r["id"]: r["subject"]
            for r in csv.DictReader(
                io.StringIO(z.read("Charades/Charades_v1_test.csv").decode())
            )
        }
    if set(actors.values()) & {r[1] for r in train}:
        raise ValueError("Participant overlap")
    rows = []
    for r in asset("raw_test.txt", fetch).read_text().splitlines():
        meta, q = r.split("##")
        v, a, b = meta.split()
        if phrase(q) not in seen and float(b) > float(a):
            rows.append((v, actors[v], q.strip().casefold(), float(a), float(b)))
    ids = []
    for person in sorted(set(actors.values())):
        vids = {v for v, s, *_ in rows if s == person}
        ids.extend(
            sorted(
                vids, key=lambda v: hashlib.sha256(("edge-v1:" + v).encode()).digest()
            )[:4]
        )
    return ids, [r for r in rows if r[0] in ids]


def remote(start, length):
    end = start + length - 1
    for trial in range(5):
        try:
            req = Request(ZIP, headers={"Range": f"bytes={start}-{end}"})
            with urlopen(req, timeout=90) as r:
                if (
                    r.status != 206
                    or r.headers["Content-Range"] != f"bytes {start}-{end}/{SIZE}"
                ):
                    raise ValueError("Invalid range")
                block = r.read()
            if len(block) == length:
                return block
        except OSError:
            if trial == 4:
                raise
        time.sleep(1 + trial)
    raise OSError("Truncated range")


def directory():
    path = OUT / "tail"
    if not path.exists():
        path.write_bytes(remote(SIZE - (2 << 20), 2 << 20))
    if data.digest(path) != TAIL:
        raise ValueError("Bad archive manifest")
    # zip64 addresses are relative to the start of the complete archive.
    with tempfile.TemporaryFile() as f:
        f.seek(SIZE - path.stat().st_size)
        f.write(path.read_bytes())
        with zipfile.ZipFile(f) as z:
            return {Path(i.filename).stem: i for i in z.infolist() if not i.is_dir()}


def video(info):
    block = remote(
        info.header_offset, min(SIZE - info.header_offset, info.compress_size + 512)
    )
    name, extra = struct.unpack_from("<HH", block, 26)
    start = 30 + name + extra
    if (
        block[:4] != b"PK\x03\x04"
        or block[30 : 30 + name].decode() != info.filename
        or info.compress_type != 8
    ):
        raise ValueError("Unsupported archive member")
    raw = zlib.decompress(block[start : start + info.compress_size], -15)
    if len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
        raise ValueError("Video integrity failure")
    return raw


def session(file):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    if file.name.endswith("fp16.onnx"):
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(file), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def unit(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not (norm > 0).all() or not np.isfinite(norm).all() or x.shape[1] != 512:
        raise ValueError("Bad output")
    return x / norm


def frames(raw):
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(raw)
        f.flush()
        vf = "fps=fps=4:start_time=0:round=up,scale=224:224:force_original_aspect_ratio=decrease:flags=area,pad=224:224:(ow-iw)/2:(oh-ih)/2:black"
        buf = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-threads",
                "1",
                "-filter_threads",
                "1",
                "-i",
                f.name,
                "-an",
                "-vf",
                vf,
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
        )
    return np.frombuffer(buf, np.uint8).reshape(-1, 224, 224, 3)


def encode(model, images):
    mean = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
    out = []
    for i in range(0, len(images), 16):
        x = (images[i : i + 16].astype(np.float32) / 255 - mean) / std
        out.append(
            model.run(
                None, {"pixel_values": np.ascontiguousarray(x.transpose(0, 3, 1, 2))}
            )[0]
        )
    return unit(np.concatenate(out).astype(np.float32))


def visual(download, workers=4):
    ids, rows = cohort(download)
    print("reserved", len(ids), len(rows), len({r[1] for r in rows}), flush=True)
    path = OUT / "frames4"
    path.mkdir(exist_ok=True)
    pending = [v for v in ids if not (path / (v + ".npz")).exists()]
    if not pending:
        return
    if not download:
        raise ValueError("Use --download for uncached videos")
    members = directory()
    start = time.perf_counter()
    model = session(asset("vision_model.onnx", download))

    def process(v):
        raw = video(members[v])
        x = encode(model, frames(raw))
        final = path / (v + ".npz")
        part = path / (v + ".part.npz")
        np.savez(part, x=x, sha=hashlib.sha256(raw).hexdigest())
        part.replace(final)
        return v, len(x)

    with ThreadPoolExecutor(workers) as pool:
        for i, (v, n) in enumerate(pool.map(process, pending), 1):
            print(i, v, n, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    visual(args.download, args.workers)
