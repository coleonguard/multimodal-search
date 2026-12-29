"""Optional check of the visual feature provenance on nine sources."""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image

from .prepare import CACHE, RUN, asset, session, splits, unit

# One 30s frame per distinct source found in the initial HF file listing.
SAMPLE = [35, 120, 187, 128, 31, 123, 25, 160, 14]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, default=Path("data/siglip2"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    model = asset(args.assets, "vision_fp16.onnx", args.download)
    folder = args.assets / "checks"
    folder.mkdir(exist_ok=True)
    s = session(model)
    pilot = splits()["pilot"]
    scores = []
    nearest = []
    with np.load(RUN / "visual.npz") as cache:
        for i in SAMPLE:
            vid = pilot[i]["vid"]
            path = folder / (vid + ".jpg")
            if not path.exists() and args.download:
                with urlopen(
                    CACHE + f"frames/{vid}/0030.000.jpg", timeout=60
                ) as response:
                    path.write_bytes(response.read())
            with Image.open(path) as im:
                x = np.asarray(im.convert("RGB"), dtype=np.float32) / 127.5 - 1
            if x.shape != (384, 384, 3):
                raise ValueError("Unexpected image dimensions")
            x = x.transpose(2, 0, 1)[None, ...]
            dtype = (
                np.float16
                if s.get_inputs()[0].type == "tensor(float16)"
                else np.float32
            )
            emb = s.run(
                [next(o.name for o in s.get_outputs() if len(o.shape) == 2)],
                {"pixel_values": x.astype(dtype)},
            )[0]
            similarities = cache[vid] @ unit(emb[0].astype(np.float32))
            scores.append(float(similarities[30]))
            nearest.append(bool(np.argmax(similarities) == 30))
    report = {
        "n": len(scores),
        "top1_same_second": sum(nearest),
        "min_cosine": round(min(scores), 6),
        "median_cosine": round(float(np.median(scores)), 6),
    }
    print(report)
    (RUN / "check.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
