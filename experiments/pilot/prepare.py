"""Prepare paired text/visual vectors from pinned files without executing pickle."""

import argparse
import hashlib
import io
import json
import tarfile
import time
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from experiments import audit

CACHE = "https://huggingface.co/datasets/shaunmarvell/qvhighlights-1fps/resolve/cd31e6ce6a55d8018b35a142f0e20a770ce5be94/"
MODEL = "https://huggingface.co/onnx-community/siglip2-so400m-patch14-384-ONNX/resolve/8ecf3f2bbb135bec33f4bb721c11479bf6a8a254/onnx/"
TOKENIZER = "https://huggingface.co/google/siglip2-so400m-patch14-384/resolve/e8e487298228002f3d8a82e0cd5c8ea9c567f57f/tokenizer.json"
ASSETS = {
    "sig.tar": (
        CACHE + "cache_embeddings.tar",
        "1ff4bf593f96af0aec2c67444ac3c480fe0b3636fc6bf1e72ccb0e80ac326d58",
    ),
    "text_fp16.onnx": (
        MODEL + "text_model_fp16.onnx",
        "21086ca63010a7f9a4310c362ff351f26499f64461c942a0a71732daaba226ac",
    ),
    "vision_fp16.onnx": (
        MODEL + "vision_model_fp16.onnx",
        "7eff9ceb868eceea1aed8d9c5fa3da358eec042abf3f2c8bced5d97de065f9f3",
    ),
    "tokenizer.json": (
        TOKENIZER,
        "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
    ),
}
RUN = Path("runs")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def asset(folder, name, download):
    url, digest = ASSETS[name]
    path = folder / name
    if download and not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        part = folder / (name + ".part")
        with urlopen(url, timeout=180) as src, part.open("wb") as dest:
            while block := src.read(1 << 20):
                dest.write(block)
        if sha(part) != digest:
            raise ValueError(f"Invalid download for {name}")
        part.replace(path)
    elif sha(path) != digest:
        raise ValueError(f"Invalid digest for {name}")
    return path


def splits(download=False):
    rows = audit.read_file(Path("data"), "qv.train.jsonl", download)
    pilot = audit.pilot(rows)
    sources = {audit.source(r) for r in pilot}
    queries = {r["query"].strip().casefold() for r in pilot}
    remaining = [
        r
        for r in rows
        if audit.source(r) not in sources
        and r["query"].strip().casefold() not in queries
    ]
    return {"calibration": audit.pilot(remaining, 32), "pilot": pilot}


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if (norm == 0).any() or not np.isfinite(norm).all() or x.shape[-1] != 1152:
        raise ValueError("Invalid vector")
    return x / norm


def session(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    # Avoid the fp16 SimplifiedLayerNormFusion failure in ORT 1.23 CPU.
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    s = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    print(
        [(v.name, v.shape, v.type) for v in s.get_inputs() + s.get_outputs()],
        flush=True,
    )
    return s


def text(rows, tokenizer, model):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer))
    tok.enable_truncation(max_length=64)
    tok.enable_padding(length=64, pad_id=0, pad_token="<pad>")
    ids = np.asarray(
        [v.ids for v in tok.encode_batch([r["query"].strip().lower() for r in rows])],
        np.int64,
    )
    del tok
    s = session(model)
    out = []
    start = time.perf_counter()
    for i in range(0, len(rows), 8):
        y = s.run(["pooler_output"], {"input_ids": ids[i : i + 8]})[0]
        out.append(y.astype(np.float32))
        if i % 40 == 0:
            print(i + len(y), round(time.perf_counter() - start, 2), flush=True)
    vectors = unit(np.concatenate(out))
    np.savez(
        RUN / "text.npz",
        **{str(r["qid"]): x for r, x in zip(rows, vectors, strict=True)},
    )


def unpack(raw):
    # The specific release stores contiguous fp16 frames and fp32 timestamps.
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        (prefix,) = [k[:-6] for k in z.namelist() if k.endswith("/data/0")]
        if z.read(prefix + "byteorder") != b"little":
            raise ValueError("Unexpected byte order")
        x = np.frombuffer(z.read(prefix + "data/0"), "<f2").reshape(-1, 1152)
        t = np.frombuffer(z.read(prefix + "data/1"), "<f4")
        if not np.array_equal(t, np.arange(len(x))):
            raise ValueError("Unexpected timestamps")
        return unit(x.astype(np.float32))


def frames(groups, path):
    durations = {r["vid"]: r["duration"] for rows in groups.values() for r in rows}
    wanted = {"cache/" + vid + ".pt": vid for vid in durations}
    found = {}
    with tarfile.open(path, "r:") as tar:
        for m in tar:
            if m.name in wanted and m.isfile():
                vid = wanted[m.name]
                if vid in found:
                    raise ValueError(f"Duplicate {vid}")
                found[vid] = unpack(tar.extractfile(m).read())
    sizes = {k: len(v) for k, v in found.items()}
    print("clips", len(found), "absent", durations.keys() - found.keys())
    print(
        "different lengths",
        [(v, n, durations[v]) for v, n in sizes.items() if n != durations[v]],
    )
    np.savez(RUN / "visual.npz", **{v: x[: durations[v]] for v, x in found.items()})
    manifest = {
        k: [[r["qid"], r["vid"], r["duration"], sizes.get(r["vid"], 0)] for r in rows]
        for k, rows in groups.items()
    }
    (RUN / "availability.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, default=Path("data/siglip2"))
    p.add_argument("--download", action="store_true")
    p.add_argument("--step", choices=["text", "frames", "both"], default="both")
    args = p.parse_args()
    RUN.mkdir(exist_ok=True)
    groups = splits(args.download)

    def get(name):
        return asset(args.assets, name, args.download)

    if args.step in ("text", "both"):
        text(
            groups["calibration"] + groups["pilot"],
            get("tokenizer.json"),
            get("text_fp16.onnx"),
        )
    if args.step in ("frames", "both"):
        frames(groups, get("sig.tar"))


if __name__ == "__main__":
    main()
