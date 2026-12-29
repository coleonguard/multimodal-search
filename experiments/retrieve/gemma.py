"""Compute isolated frame vectors and joint video vectors from shared Gemma patches."""

import argparse
import hashlib
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from tokenizers import Tokenizer

from experiments.refine import corpus

from .assets import checked
from .panel import OUT, reserve_rows, subset


def frames(raw):
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(raw)
        f.flush()
        filters = (
            "fps=fps=4:start_time=0:round=up,"
            "scale=640:360:force_original_aspect_ratio=decrease:flags=area,"
            "pad=640:360:(ow-iw)/2:(oh-ih)/2:black,scale=528:288:flags=bicubic"
        )
        buf = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-threads",
                "1",
                "-filter_threads",
                "1",
                "-i",
                f.name,
                "-an",
                "-vf",
                filters,
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
        )
    return np.frombuffer(buf, dtype=np.uint8).reshape(-1, 288, 528, 3)


def patches(model, x):
    batch = len(x)
    rgb = (
        x.reshape(batch, 18, 16, 33, 16, 3)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(batch, 594, 768)
    )
    pos = np.stack(np.meshgrid(np.arange(33), np.arange(18)), axis=-1).reshape(-1, 2)
    f = model.run(
        None,
        {
            "pixel_values": rgb.astype(np.float32) / 255,
            "pixel_position_ids": np.tile(pos[None], (batch, 1, 1)),
        },
    )[0]
    return f.reshape(batch, 66, 512)


def embed(model, ids, media=None, kind="image_features"):
    empty = np.empty((0, 512), np.float32)
    kw = {
        "input_ids": ids,
        "attention_mask": np.ones_like(ids),
        "image_features": empty,
        "video_features": empty,
        "audio_features": empty,
    }
    if media is not None:
        kw[kind] = np.ascontiguousarray(media.reshape(-1, 512))
    return model.run(["sentence_embedding"], kw)[0]


def visual(model, f, video):
    frame = [255999] + [258884 if video else 258880] * 66 + [258882]
    ids = [2] + frame * f.shape[1] + [1]
    return embed(
        model,
        np.tile(ids, (len(f), 1)),
        f,
        "video_features" if video else "image_features",
    )


def process(v, info, vision, model, words, tokenizer, clip):
    dest = OUT / f"{v}.npz"
    if dest.exists():
        return
    raw = corpus.video(info)
    x = frames(raw)
    print(v, "frames", len(x))
    clip_path = OUT / f"{v}_clip.npz"
    if not clip_path.exists():
        clip_x = corpus.encode(clip, corpus.frames(raw)[1::2])
        np.savez(clip_path, x=clip_x)
    with np.load(clip_path) as z:
        clip_x = z["x"]
    print(v, "clip", time.monotonic())
    singles = []
    videos = []
    for start in range(0, len(x), 8):
        cache = OUT / f"{v}_{start}.npz"
        if not cache.exists():
            f = np.concatenate(
                [
                    patches(vision, b)
                    for b in np.array_split(x[start : start + 8], 4)
                    if len(b)
                ]
            )
            frame = visual(model, f[:, None], False)
            video = visual(model, f[None, 1::2] if len(f) > 1 else f[None], True)
            tmp = cache.with_suffix(".part.npz")
            np.savez(tmp, frame=frame, video=video)
            tmp.replace(cache)
        with np.load(cache) as z:
            singles.append(z["frame"])
            videos.append(z["video"])
        print(v, start + len(singles[-1]), round(time.monotonic(), 2))

    def query(prefix):
        return np.concatenate(
            [embed(model, np.array([tokenizer.encode(prefix + q).ids])) for q in words]
        )

    tmp = dest.with_suffix(".part.npz")
    np.savez(
        tmp,
        frame=np.vstack(singles),
        video=np.vstack(videos),
        clip=clip_x,
        sha=hashlib.sha256(raw).hexdigest(),
        words=query("task: search result | query: "),
        plain=query(""),
        phrases=words,
    )
    tmp.replace(dest)
    print(v, "done")


def session(name):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    return ort.InferenceSession(
        str(name), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def extract(workers):
    rows, dur, _ = reserve_rows()
    ids = subset(rows, dur)
    print(ids)
    members = corpus.directory()
    checked("vision_encoder_quantized.onnx_data")
    checked("model_quantized.onnx_data")
    vision = session(checked("vision_encoder_quantized.onnx"))
    model = session(checked("model_quantized.onnx"))
    tokenizer = Tokenizer.from_file(str(checked("tokenizer.json")))
    clip = session(corpus.asset("vision_model.onnx", False))

    def run(v):
        process(
            v,
            members[v],
            vision,
            model,
            [r[2] for r in rows if r[0] == v],
            tokenizer,
            clip,
        )

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    extract(parser.parse_args().workers)
