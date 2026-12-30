"""Portable Multi settings and shared training/inference features."""

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).with_name("rankers")
DIGESTS = {
    "commercial": "5207764ac9017d01ff14b0875dbc7ab72b22b4dc81ba9615b929a91848ecc8a8",
    "research": "4b858265b20989b646f9a304e9900cb86c3ceca88372b69c0f49543884c806ec",
}
WIDTHS_S = (2, 3, 5, 8, 12, 16, 24)


@dataclass(frozen=True)
class Ranker:
    id: str
    profile: str
    center_s: float
    alpha: float
    contrast: float
    penalty: float

    def score(self, mean, flank, seconds):
        ratio = seconds / self.center_s
        scale = np.sqrt(ratio) if self.alpha == 0.5 else ratio**self.alpha
        return (mean - self.contrast * flank) * scale - self.penalty * np.abs(
            np.log(ratio)
        )


@lru_cache(maxsize=len(DIGESTS))
def load(profile: str) -> Ranker:
    if not isinstance(profile, str) or profile not in DIGESTS:
        raise ValueError("Expected profile 'commercial' or 'research'")
    path = ROOT / profile / "multi.json"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGESTS[profile]:
        raise ValueError(f"Invalid {profile} ranker checksum")
    model = Ranker(**json.loads(data))
    if model.profile != profile:
        raise ValueError("Ranker profile mismatch")
    return model


def resolve(mode, profile):
    if mode is None:
        mode = "fixed" if profile is None else "multi"
    if mode == "fixed":
        if profile is not None:
            raise ValueError("A ranker profile requires multi mode")
        return None
    if mode != "multi":
        raise ValueError("Expected mode 'fixed' or 'multi'")
    return load("research" if profile is None else profile)


def windows(n, width, stride):
    """Full windows including a final one flush with the last sample."""
    width = min(n, width)
    start = np.r_[np.arange(0, n - width, stride, dtype=np.int64), n - width]
    return start, start + width


def features(signal, fps, *, context=True):
    """One-second stride, standardized similarity and up to 3 s on either side."""
    n = len(signal)
    widths = sorted({min(n, w * fps) for w in WIDTHS_S})
    start, stop = np.hstack([windows(n, w, fps) for w in widths])
    x = signal.astype(float)
    z = (x - x.mean()) / max(1e-7, x.std())
    sums = np.r_[0.0, np.cumsum(z)]
    mean = (sums[stop] - sums[start]) / (stop - start)
    flank = 0.0
    if context:
        left, right = np.maximum(0, start - 3 * fps), np.minimum(n, stop + 3 * fps)
        total = sums[start] - sums[left] + sums[right] - sums[stop]
        flank = total / np.maximum(1, start - left + right - stop)
    return start, stop, mean, flank, (stop - start) / fps
