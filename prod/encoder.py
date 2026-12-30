"""CPU EmbeddingGemma 2 adapter for local media and text. No network calls."""

import json
import subprocess
from contextlib import closing
from functools import cached_property
from pathlib import Path

import numpy as np

from . import models

ENCODER_ID = f"embeddinggemma-2/{models.REVISION}/image-70"
_PIXELS = 528 * 288 * 3
_POSITIONS = np.stack(np.meshgrid(np.arange(33), np.arange(18)), axis=-1).reshape(
    1, 594, 2
)
_IMAGE = np.array([[2, 255999] + [258880] * 66 + [258882, 1]], dtype=np.int64)
_FILTER = (
    "setpts=PTS-STARTPTS,fps=fps=4:start_time=0:round=up,"
    "scale=640:360:force_original_aspect_ratio=decrease:flags=area,"
    "pad=640:360:(ow-iw)/2:(oh-ih)/2:black,scale=528:288:flags=bicubic"
)


def _decode(path):
    """Stream batches. Keep only eight RGB frames in the decoder buffer."""
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("Expected a local video file")
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(path),
        "-map",
        "0:V:0",
        "-an",
        "-vf",
        _FILTER,
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with subprocess.Popen(args, stdout=subprocess.PIPE) as process:
        try:
            while block := process.stdout.read(_PIXELS * 8):
                if len(block) % _PIXELS:
                    raise ValueError("Truncated RGB frame")
                yield np.frombuffer(block, np.uint8).reshape(-1, 288, 528, 3)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, args)
        finally:
            if process.poll() is None:
                process.kill()


def _duration_ms(path, count):
    """Clip the last 250 ms sample bin when the file provides a consistent end."""
    args = [
        "ffprobe",
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-select_streams",
        "V:0",
        "-show_entries",
        "stream=duration:format=duration",
        "-of",
        "json",
        str(Path(path).resolve(strict=True)),
    ]
    info = json.loads(subprocess.check_output(args))
    stream = next(iter(info.get("streams", [])), {})
    seconds = stream.get("duration") or info.get("format", {}).get("duration")
    end = count * 250
    if seconds is not None:
        ms = round(float(seconds) * 1000)
        if end - 250 < ms <= end:
            return ms
    return end


class Gemma:
    """Reuse one instance per process. Text queries never load the vision graph."""

    def __init__(self, directory=models.DEFAULT, *, threads=1):
        if type(threads) is not int or threads < 1:
            raise ValueError("Expected a positive CPU thread count")
        self.directory, self.threads = Path(directory), threads

    def _load(self, name):
        import onnxruntime as ort

        path = models.checked(self.directory, name)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    @cached_property
    def _vision(self):
        return self._load("vision_encoder_quantized.onnx")

    @cached_property
    def _model(self):
        return self._load("model_quantized.onnx")

    @cached_property
    def _tokenizer(self):
        from tokenizers import Tokenizer

        return Tokenizer.from_file(
            str(models.checked(self.directory, "tokenizer.json"))
        )

    def _embed(self, ids, images=None):
        empty = np.empty((0, 512), np.float32)
        inputs = {
            "input_ids": ids,
            "attention_mask": np.ones_like(ids),
            "image_features": empty if images is None else images.reshape(-1, 512),
            "video_features": empty,
            "audio_features": empty,
        }
        return self._model.run(["sentence_embedding"], inputs)[0]

    def text(self, query):
        """Return one text vector in the same space as this encoder's frames."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Expected a nonempty text query")
        ids = self._tokenizer.encode(
            "task: search result | query: " + query.strip()
        ).ids
        if len(ids) > 2048:
            raise ValueError("Query exceeds the worker limit of 2048 tokens")
        return self._embed(np.array([ids], dtype=np.int64))[0]

    def _patches(self, frames):
        batch = len(frames)
        pixels = (
            frames.reshape(batch, 18, 16, 33, 16, 3)
            .transpose(0, 1, 3, 2, 4, 5)
            .reshape(batch, 594, 768)
        )
        inputs = {
            "pixel_values": pixels.astype(np.float32) / 255,
            "pixel_position_ids": np.tile(_POSITIONS, (batch, 1, 1)),
        }
        return self._vision.run(None, inputs)[0].reshape(batch, 66, 512)

    def frames(self, path):
        """Encode independent frames in the same batches as the benchmark."""
        vectors = []
        with closing(_decode(path)) as stream:
            for batch in stream:
                features = [
                    self._patches(b) for b in np.array_split(batch, 4) if len(b)
                ]
                ids = np.tile(_IMAGE, (len(batch), 1))
                vectors.append(self._embed(ids, np.concatenate(features)))
        if not vectors:
            raise ValueError("Video has no decodable frames")
        return np.concatenate(vectors)

    def index(self, path, *, asset_id, asset_version, duration_ms=None):
        """Build a search index without persisting the video or its path."""
        from .search import VideoIndex

        vectors = self.frames(path)
        if duration_ms is None:
            duration_ms = _duration_ms(path, len(vectors))
        return VideoIndex(
            vectors,
            asset_id=asset_id,
            asset_version=asset_version,
            encoder=ENCODER_ID,
            duration_ms=duration_ms,
        )

    def search(self, index, query, *, profile=None, **options):
        """Select a Multi profile per request without changing the frame index."""
        if index.encoder != ENCODER_ID:
            raise ValueError("This index requires its original query encoder")
        return index.search(self.text(query), profile=profile, **options)
