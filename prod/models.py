"""Explicit setup for the pinned EmbeddingGemma 2 export. Inference stays offline."""

import hashlib
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

DEFAULT = Path(__file__).with_name("models")
REVISION = "daa72c51243991dfcaf9f9137d2c573d8f7790c0"
BASE = (
    f"https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/resolve/{REVISION}/"
)
FILES = {
    "vision_encoder_quantized.onnx": (
        162495,
        "bb0de2df53a2448a32dc7908a187c168c8afd514d4d6f674f7f46024875fa4e3",
    ),
    "vision_encoder_quantized.onnx_data": (
        195228672,
        "3dabd69c0a36e9a8771ad82030dde74daa5a0e02b7047a5d3f3382b1137bab89",
    ),
    "model_quantized.onnx": (
        495165,
        "d06edd601f851c633a2519304cbeb8dc6170d7ceb61b436625c17fb9b6e74953",
    ),
    "model_quantized.onnx_data": (
        313724928,
        "278a7ff1248c3618e4bd11a607fc54f7bdc7778854230f3956d3f86bd9db4f3b",
    ),
    "tokenizer.json": (
        32170510,
        "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4",
    ),
}


def _verify(path, name):
    size, digest = FILES[name]
    with path.open("rb") as f:
        if (
            path.stat().st_size != size
            or hashlib.file_digest(f, "sha256").hexdigest() != digest
        ):
            raise ValueError(f"Incorrect model file: {path}")


def checked(directory, name):
    """Validate graph and external tensor data before creating an ONNX session."""
    for part in (name, name + "_data"):
        if part in FILES:
            _verify(Path(directory) / part, part)
    return Path(directory) / name


def install(directory=DEFAULT):
    """Download missing files, verifying each before publishing. Never replace bad files."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, (size, _) in FILES.items():
        path = directory / name
        if path.exists():
            _verify(path, name)
            continue
        url = BASE + ("" if name == "tokenizer.json" else "onnx/") + name
        print(f"Downloading {name}", flush=True)
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            pending = Path(tmp) / name
            with pending.open("wb") as f:
                while f.tell() < size:
                    start = f.tell()
                    end = min(start + (24 << 20), size) - 1
                    req = Request(url, headers={"Range": f"bytes={start}-{end}"})
                    with urlopen(req, timeout=120) as response:
                        if response.status == 206:
                            if (
                                response.headers.get("Content-Range")
                                != f"bytes {start}-{end}/{size}"
                            ):
                                raise ValueError(f"Unexpected range for {name}")
                        elif start or response.status != 200:
                            raise ValueError(f"Unexpected response for {name}")
                        while chunk := response.read(1 << 20):
                            f.write(chunk)
                            if f.tell() > size:
                                raise ValueError(f"Oversized file: {name}")
                    if f.tell() <= start:
                        raise OSError(f"Incomplete download: {name}")
            _verify(pending, name)
            pending.replace(path)
