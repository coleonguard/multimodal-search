"""Pinned model and feature files. Read contiguous half-precision tensors as data only."""

import argparse
import io
import pickletools
import tarfile
import zipfile
from pathlib import Path

import numpy as np

from experiments.bounds import data

from .panel import CACHE

REPO = "https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/resolve/daa72c51243991dfcaf9f9137d2c573d8f7790c0/"
IV = "https://huggingface.co/datasets/cg1177/charade_sta_internvideo2_videoclip_1b_w1s/resolve/2378c8a05383efdbfd39ed267006f25088712685/charade_sta_internvideo2_videoclip_1b_w1s.tar.gz"
FILES = {
    "iv.tar": (
        IV,
        460646400,
        "338cc62d184ea5d262a049008a8281b8bdf929a3cc3b9cf78819d65e1fff3842",
    ),
    "vision_encoder_quantized.onnx": (
        REPO + "onnx/vision_encoder_quantized.onnx",
        162495,
        "bb0de2df53a2448a32dc7908a187c168c8afd514d4d6f674f7f46024875fa4e3",
    ),
    "vision_encoder_quantized.onnx_data": (
        REPO + "onnx/vision_encoder_quantized.onnx_data",
        195228672,
        "3dabd69c0a36e9a8771ad82030dde74daa5a0e02b7047a5d3f3382b1137bab89",
    ),
    "model_quantized.onnx": (
        REPO + "onnx/model_quantized.onnx",
        495165,
        "d06edd601f851c633a2519304cbeb8dc6170d7ceb61b436625c17fb9b6e74953",
    ),
    "model_quantized.onnx_data": (
        REPO + "onnx/model_quantized.onnx_data",
        313724928,
        "278a7ff1248c3618e4bd11a607fc54f7bdc7778854230f3956d3f86bd9db4f3b",
    ),
    "tokenizer.json": (
        REPO + "tokenizer.json",
        32170510,
        "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4",
    ),
}


def checked(name, fetch=False):
    url, size, sha = FILES[name]
    path = CACHE / name
    if not path.exists() and fetch:
        data.download(path, url, size)
    if path.stat().st_size != size or data.digest(path) != sha:
        raise ValueError(f"Bad checksum for {name}")
    return path


def matrix(buf):
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        # Never call pickle.load or torch.load on the third-party archive.
        ops = list(pickletools.genops(z.read("archive/data.pkl")))
        dims = [v for op, v, _ in ops if op.name.startswith("BININT")]
        if not any(v == "torch HalfStorage" for _, v, _ in ops) or len(dims) != 6:
            raise ValueError("Unexpected dtype or shape")
        n = dims[2]
        if dims != [n * 768, 0, n, 768, 768, 1] or not 1 <= n <= 500:
            raise ValueError("Expected contiguous half matrix")
        x = np.frombuffer(z.read("archive/data/0"), dtype="<f2").reshape(n, 768)
        mag = np.linalg.norm(x.astype("f"), axis=1)
        if not np.isfinite(mag).all() or mag.min() <= 0:
            raise ValueError("Bad features")
        return x


def load():
    videos = {}
    with tarfile.open(checked("iv.tar"), "r:") as f:
        for m in f:
            if not m.isfile() or not m.name.endswith(".pt"):
                continue
            name = Path(m.name).stem
            if name in videos:
                raise ValueError("Repeated video")
            videos[name] = matrix(f.extractfile(m).read())
    if len(videos) != 9848:
        raise ValueError("Missing videos")
    return videos


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    for name in FILES:
        print(checked(name, args.download))
