"""Candidate choice uses one complete interval. Refinement is a separate decision."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .evidence import SLOTS

SEEDS = (47, 137, 233)
EPOCHS = 12


def targets(pairs, y):
    left, right = y[:, 0, None], y[:, 1, None]
    mid = pairs.mean(-1)
    start, end = pairs[:, :, 0], pairs[:, :, 1]
    overlap = np.maximum(0, np.minimum(end, right) - np.maximum(start, left))
    union = np.maximum(right, end) - np.minimum(start, left)
    center = (left <= mid) & (mid < right)
    span = overlap >= 0.5 * union
    error = np.abs(pairs - y[:, None]).mean(-1)
    reward = 0.60 * center + 0.18 * span + 0.22 * np.exp(-error / 5.5)
    return np.column_stack([center, span, reward[:, 1] - reward[:, 0]]).astype(
        np.float32
    )


def geometry(e):
    length = e.duration[:, None]
    left, right = e.pairs[:, :, 0], e.pairs[:, :, 1]
    mid = (left + right) / 2
    delta = mid[:, 1] - mid[:, 0]
    inter = np.maximum(0, right.min(1) - left.max(1))
    prior_mid = e.prior[:, :2].mean(1, keepdims=True)
    return np.column_stack(
        [
            length,
            left,
            length - right,
            right - left,
            mid / length,
            delta,
            np.abs(delta),
            inter,
            e.prior,
            np.abs(mid - prior_mid * length),
        ]
    ).astype(np.float32)


def tabular(e, variant):
    geo = geometry(e)
    if variant == "Geometry":
        return geo
    # The pooled control is invariant to permutations of the 16 slots.
    b = e.tape[:, :, :, :4]
    pooled = np.concatenate([b.mean(2), b.std(2), b.min(2), b.max(2)], axis=-1)
    summary = [geo, pooled.reshape(len(geo), -1), pooled[:, 1] - pooled[:, 0]]
    if variant == "Pool":
        return np.column_stack(summary)
    if variant != "OrderedTree":
        raise ValueError(variant)
    state = e.tape[..., 4:]
    step = np.linalg.norm(np.diff(state, axis=2), axis=-1)
    parts = b[:, :, :, :3].reshape(len(geo), 2, 4, 4, 3).mean(3)
    contrast = parts[:, :, 1:3].mean(2) - parts[:, :, [0, 3]].mean(2)
    details = [
        parts,
        contrast,
        np.diff(parts, axis=2),
        b[:, :, :, 1],
        step[:, :, [2, 3, 4, 10, 11, 12]],
    ]
    return np.column_stack(summary + [d.reshape(len(geo), -1) for d in details])


def tree(x, y, absolute=False):
    return HistGradientBoostingRegressor(
        loss="absolute_error" if absolute else "squared_error",
        learning_rate=0.066,
        max_iter=72,
        max_leaf_nodes=9,
        min_samples_leaf=65,
        l2_regularization=3.0,
        early_stopping=False,
        random_state=19,
    ).fit(x, y)


def sequence(e, shuffled, seed):
    x = e.tape
    if shuffled:
        # Shuffle independently before deriving any temporal differences.
        ranks = np.random.default_rng(seed).random(x.shape[:3]).argsort(2)
        x = np.take_along_axis(x, ranks[..., None], axis=2)
    steps = np.diff(x, axis=2, prepend=x[:, :, :1])
    speed = np.linalg.norm(steps[..., 4:], axis=-1, keepdims=True)
    return np.concatenate([x, steps[..., :3], speed], axis=-1)


def standardize(a):
    dims = tuple(range(a.ndim - 1))
    mean = a.mean(dims, dtype=np.float64).astype(np.float32)
    sd = a.std(dims, dtype=np.float64).astype(np.float32).clip(1e-5)

    def transform(x):
        return np.clip((x - mean) / sd, -5, 5).astype(np.float32)

    return transform


def temporal(train, target, shuffled):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    def metadata(e):
        return np.column_stack([geometry(e), e.text_pc])

    frames = sequence(train, shuffled, 831)
    meta = metadata(train)
    normalize = standardize(frames)
    normalize_meta = standardize(meta)
    x, u, y = map(torch.from_numpy, [normalize(frames), normalize_meta(meta), target])

    class Verifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.temporal = nn.Sequential(
                nn.Conv1d(x.shape[-1], 32, 3, padding=1),
                nn.GELU(),
                nn.Conv1d(32, 24, 3, dilation=2, padding=2),
                nn.GELU(),
                nn.AvgPool1d(4),
                nn.Flatten(),
            )
            self.head = nn.Sequential(
                nn.Linear(2 * 24 * (SLOTS // 4) + u.shape[-1], 64),
                nn.GELU(),
                nn.Dropout(0.23),
                nn.Linear(64, 5),
            )

        def forward(self, frames, meta):
            batch = len(meta)
            x = frames.flatten(0, 1).transpose(1, 2)
            shared = self.temporal(x).reshape(batch, -1)
            return self.head(torch.cat([shared, meta], 1))

    ensemble = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Verifier()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.03)
        for _ in range(EPOCHS):
            for i in torch.randperm(len(y)).split(128):
                optimizer.zero_grad(set_to_none=True)
                out = model(x[i], u[i])
                loss = nn.functional.binary_cross_entropy_with_logits(
                    out[:, :4], y[i, :4]
                )
                loss += 1.2 * nn.functional.mse_loss(out[:, -1], y[i, -1])
                loss.backward()
                optimizer.step()
        model.eval()
        ensemble.append(model)
        print("temporal", "shuffled" if shuffled else "ordered", seed, flush=True)

    @torch.inference_mode()
    def evaluate(sample):
        z = torch.from_numpy(normalize(sequence(sample, shuffled, 744)))
        w = torch.from_numpy(normalize_meta(metadata(sample)))
        estimates = []
        for model in ensemble:
            out = model(z, w)
            prob = torch.sigmoid(out[:, :4])
            advantage = 0.60 * (prob[:, 1] - prob[:, 0]) + 0.18 * (
                prob[:, 3] - prob[:, 2]
            )
            estimates.append((0.5 * (out[:, -1] + advantage)).numpy())
        return np.mean(estimates, axis=0)

    return evaluate


class Rankers:
    """Fit once. Share the same frozen networks and regressors across all panels."""

    def __init__(self, train, y):
        target = targets(train.pairs, y)
        self.trees = {
            k: tree(tabular(train, k), target[:, -1])
            for k in ("Geometry", "Pool", "OrderedTree")
        }
        x = tabular(train, "OrderedTree")
        self.cuts = []
        for arm in (0, 1):
            # A local repair learns only from training hits for this candidate.
            hit = target[:, arm] == 1
            residual = y - train.pairs[:, arm]
            width = y[:, 1] - y[:, 0]
            targets_for_arm = np.column_stack([residual, width])
            self.cuts.append([tree(x[hit], t[hit], True) for t in targets_for_arm.T])
        print("trees ready", x.shape, flush=True)
        self.shuffled = temporal(train, target, True)
        self.ordered = temporal(train, target, False)

    def predict(self, e):
        output = {}
        for k, model in self.trees.items():
            output[k] = model.predict(tabular(e, k))
        x = tabular(e, "OrderedTree")
        cuts = np.stack(
            [np.column_stack([model.predict(x) for model in arm]) for arm in self.cuts],
            axis=1,
        )
        output["offsets"] = cuts[:, :, :2]
        output["widths"] = cuts[:, :, 2]
        output["Shuffle"] = self.shuffled(e)
        output["Temporal"] = self.ordered(e)
        output["Fusion"] = 0.5 * (output["OrderedTree"] + output["Temporal"])
        return output

    def select_one(self, e, plan):
        """Evaluate just the chosen path on one prepared request for the timing test."""
        from .policy import allowed

        if not allowed(e.pairs, plan["cap_s"])[0] and plan["repair"] in (
            "BackupEdges",
            "BackupWidth",
            "None",
        ):
            return e.pairs[0, 0].copy()
        name = plan["selected"]
        if name in ("Temporal", "Fusion"):
            advantage = self.ordered(e)[0]
        if name in ("OrderedTree", "Fusion"):
            v = self.trees["OrderedTree"].predict(tabular(e, "OrderedTree"))[0]
            advantage = v if name == "OrderedTree" else 0.5 * (v + advantage)
        arm = int(advantage > plan["threshold"] and allowed(e.pairs, plan["cap_s"])[0])
        cut = e.pairs[0, arm].copy()
        mode = plan["repair"]
        if mode == "None" or (mode.startswith("Backup") and not arm):
            return cut
        x = tabular(e, "OrderedTree")
        m = self.cuts[arm]
        if mode.endswith("Width"):
            w = m[2].predict(x)[0]
            center = cut.mean()
            previous = cut[1] - cut[0]
            h = 0.5 * (previous + np.clip(w - previous, -3, 3))
            h = np.clip(h, 0.25, min(center, e.duration[0] - center))
            return center + np.array([-h, h])
        delta = np.array([tree.predict(x)[0] for tree in m[:2]]).clip(-1.5, 1.5)
        moved = (cut + delta).clip(0, e.duration[0])
        return moved if moved[1] - moved[0] >= 0.5 else cut
