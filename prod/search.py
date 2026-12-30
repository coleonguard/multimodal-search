"""Rank visual previews within one asset version. NumPy is the only dependency."""

import json
import math
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .intervals import Hit, previews


def _normalize(x):
    if np.asarray(x).dtype.kind not in "iuf":
        raise ValueError("Expected real embeddings")
    x = np.array(x, dtype=np.float32, order="C", copy=True)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("Embeddings must be finite and nonzero")
    # Preserve already normalized encoder outputs across index reloads.
    np.divide(x, norm, out=x, where=abs(norm - 1) > 1e-6)
    return x


def _windows(n, width, stride):
    """Full windows including a final one flush with the last sample."""
    width = min(n, width)
    start = np.r_[np.arange(0, n - width, stride, dtype=np.int64), n - width]
    return start, start + width


def _pool(frames, starts, stops):
    """Cache five-second vectors. Bound prefix-sum scratch space on long takes."""
    out = np.empty((len(starts), frames.shape[1]), dtype=np.float32)
    for i in range(0, len(starts), 512):
        sel = slice(i, i + 512)
        a, b = starts[sel], stops[sel]
        offset = a[0]
        sums = np.empty((b[-1] - offset + 1, frames.shape[1]), dtype=np.float64)
        sums[0] = 0
        np.cumsum(frames[offset : b[-1]], axis=0, dtype=np.float64, out=sums[1:])
        x = sums[b - offset] - sums[a - offset]
        out[sel] = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return out


def _multi(signal, fps):
    """Visual-only Multi from the frozen calibration. Scores are not cosines."""
    n = len(signal)
    widths = sorted({min(n, w * fps) for w in (2, 3, 5, 8, 12, 16, 24)})
    start, stop = np.hstack([_windows(n, w, fps) for w in widths])
    x = signal.astype(float)
    z = (x - x.mean()) / max(1e-7, x.std())
    sums = np.r_[0.0, np.cumsum(z)]
    mean = (sums[stop] - sums[start]) / (stop - start)
    width = (stop - start) / (8 * fps)
    return start, stop, mean * np.sqrt(width) - 0.5 * np.abs(np.log(width))


class VideoIndex:
    """One row per uniformly sampled frame, starting at source time zero."""

    def __init__(
        self,
        frames,
        *,
        asset_id: str,
        asset_version: int,
        step_ms: int = 250,
        duration_ms: int | None = None,
        encoder: str = "external",
    ):
        if not all(isinstance(v, str) and v.strip() for v in (asset_id, encoder)):
            raise ValueError("Expected nonempty asset and encoder IDs")
        if type(asset_version) is not int or asset_version < 0:
            raise ValueError("Expected a nonnegative integer asset version")
        if type(step_ms) is not int or step_ms <= 0 or 1000 % step_ms:
            raise ValueError(
                "Frame step must divide one second in integer milliseconds"
            )
        frames = np.asarray(frames)
        if frames.ndim != 2 or not all(frames.shape):
            raise ValueError("Expected a nonempty [frames, dimensions] matrix")
        end = len(frames) * step_ms
        duration_ms = end if duration_ms is None else duration_ms
        if type(duration_ms) is not int or not end - step_ms < duration_ms <= end:
            raise ValueError("Duration must end within the final sample bin")
        self.asset_id, self.asset_version, self.encoder = (
            asset_id,
            asset_version,
            encoder,
        )
        self.step_ms, self.duration_ms = step_ms, duration_ms
        self._frames = _normalize(frames)
        self._frames.flags.writeable = False
        self._fps = 1000 // step_ms
        self._start, self._stop = _windows(len(frames), 5 * self._fps, self._fps)
        self._windows = _pool(self._frames, self._start, self._stop)

    def _metadata(self):
        return {
            "asset_id": self.asset_id,
            "asset_version": self.asset_version,
            "step_ms": self.step_ms,
            "duration_ms": self.duration_ms,
            "encoder": self.encoder,
        }

    def save(self, path: str | Path) -> None:
        """Atomically store vectors and metadata only. Never serialize media or Python objects."""
        path = Path(path)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            pending = Path(tmp) / "index.npz"
            np.savez(
                pending,
                schema=1,
                metadata=json.dumps(self._metadata()),
                frames=self._frames,
            )
            pending.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "VideoIndex":
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != {"schema", "metadata", "frames"}:
                raise ValueError("Expected a worker video index")
            if data["schema"].item() != 1:
                raise ValueError("Unsupported video index version")
            return cls(data["frames"], **json.loads(data["metadata"].item()))

    def _query(self, query):
        if np.shape(query) != (self._frames.shape[1],):
            raise ValueError("Expected one query vector matching the index dimension")
        return _normalize(query)

    def _rank(self, query, mode, min_score):
        if min_score is not None and (
            type(min_score) not in (float, int) or not math.isfinite(min_score)
        ):
            raise ValueError("Expected a finite score threshold")
        if mode == "fixed":
            start, stop = self._start, self._stop
            scores = self._windows @ query
        elif mode == "multi":
            start, stop, scores = _multi(self._frames @ query, self._fps)
        else:
            raise ValueError("Expected mode 'fixed' or 'multi'")
        for i in np.argsort(-scores, kind="stable"):
            if min_score is not None and float(scores[i]) < min_score:
                break
            yield Hit(
                int(start[i]) * self.step_ms,
                min(int(stop[i]) * self.step_ms, self.duration_ms),
                float(scores[i]),
            )

    def ranked(self, query, *, mode="fixed", min_score=None) -> Iterator[Hit]:
        """Iterate in score order without spacing, for review of repeated occurrences."""
        return self._rank(self._query(query), mode, min_score)

    def search(
        self, query, *, limit=3, min_gap_ms=4000, mode="fixed", min_score=None
    ) -> dict:
        """Select previews and attach small verification regions on the source timeline."""
        query = self._query(query)
        hits = self._rank(query, mode, min_score)
        step = self.step_ms
        matches = []
        for rank, hit in previews(hits, limit, min_gap_ms):
            a, b = hit.start_ms, hit.end_ms
            first, last = a // step, (b + step - 1) // step
            peak = first + int((self._frames[first:last] @ query).argmax())
            matches.append(
                {
                    "rank": rank,
                    "start_ms": a,
                    "end_ms": b,
                    "score": hit.score,
                    "evidence": {"kind": "visual", "peak_ms": peak * step},
                    "verify_ms": [
                        [max(0, t - step), min(self.duration_ms, t + step)]
                        for t in (a, b)
                    ],
                }
            )
        return {**self._metadata(), "mode": mode, "matches": matches}
