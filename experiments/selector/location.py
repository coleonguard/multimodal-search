"""Check whether gains transfer from clip edges to interior moments."""

import csv
import io
import json
import zipfile

import numpy as np
from matplotlib.patches import Rectangle

from experiments.bounds import data, regression
from experiments.bounds.plot import BLUE, DARK, GRID, PALE, SLATE, TEAL, page, plt

from . import evidence, report, reserve
from .reserve import OUT

ROSE = "#B4473D"


def partition(y, duration):
    valid = (y[:, 0] >= 0) & (y[:, 1] <= duration)
    interior = (y[:, 0] >= 1) & (y[:, 1] <= duration - 1)
    return {"interior": interior, "near": valid & ~interior, "outside": ~valid}


def analyze():
    e = evidence.load("fresh")
    y = report.references("fresh", e)
    with zipfile.ZipFile(data.checked("char.zip", False)) as z:
        lengths = {
            r["id"]: float(r["length"])
            for r in csv.DictReader(
                io.StringIO(z.read("Charades/Charades_v1_test.csv").decode())
            )
        }
    ids = {i: v for v, _, _, i in reserve.reserve()[1]}
    source_duration = np.array([lengths[ids[j]] for j in np.load(OUT / "accepted.npy")])
    with np.load(OUT / "pred_fresh.npz") as p:
        v = {
            k: regression.scores(y, p[k]) for k in ("Query", "Five", "Fusion", "Final")
        }
    masks = partition(y, e.duration)
    assert np.all(sum(m.astype(int) for m in masks.values()) == 1)
    masks["all"] = np.ones(len(y), bool)
    groups = {}
    for key, mask in masks.items():
        groups[key] = {
            k: {
                **regression.metric(x[mask]),
                "hits": int(x[mask, 0].sum()),
                "spans": int(x[mask, 1].sum()),
                "tight": int(x[mask, 6].sum()),
            }
            for k, x in v.items()
        }
    return {
        "groups": groups,
        "beyond_archive_length": int((y[:, 1] > source_duration).sum()),
        "beyond_index_by_over_one_second": int((y[:, 1] > e.duration + 1).sum()),
        "max_index_overrun_s": float((y[:, 1] - e.duration).max()),
        "max_abs_clock_difference_s": round(
            float(np.abs(source_duration - e.duration).max()), 3
        ),
    }


def plot(out):
    groups = out["groups"]
    fig, ax, txt = page(873)
    txt(45, 38, "MULTIMODAL SEARCH     /     CLIP POSITION", 10, TEAL, True)
    txt(45, 82, "Where did the extra hits come from?", 22, DARK, True)
    txt(
        45,
        128,
        "The same predictions, split by the reference interval’s distance from the ends of the indexed video.",
        11,
        SLATE,
    )
    txt(45, 190, "Reference position", 11, DARK, True)
    for x, h in [
        (426, "Queries"),
        (560, "Previous"),
        (687, "Final"),
        (835, "Net hits"),
        (1015, "Mean error"),
        (1199, "p95 error"),
    ]:
        txt(x, 190, h, 11, DARK, True, "right")
    ax.plot([45, 1200], [214, 214], color=GRID)
    for j, (k, lab, sub) in enumerate(
        [
            ("interior", "Interior", "At least 1 s from both ends"),
            ("near", "Near an edge", "Inside, within 1 s of an end"),
            ("outside", "Extends past the index", "Label ends after indexed video"),
            ("all", "All queries", "Primary evaluation"),
        ]
    ):
        y = 255 + 82 * j
        a, b = groups[k]["Query"], groups[k]["Final"]
        if k == "all":
            ax.add_patch(Rectangle((34, y - 35), 1180, 70, color=PALE))
        txt(45, y - 10, lab, 11.5, DARK, True)
        txt(45, y + 14, sub, 9.8, SLATE)
        for x, val, c in [
            (426, a["n"], SLATE),
            (560, a["hits"], BLUE),
            (687, b["hits"], DARK),
        ]:
            txt(x, y, str(val), 12, c, True, "right")
        for x, v, unit in [
            (835, b["hits"] - a["hits"], ""),
            (1015, b["mean_ms"] - a["mean_ms"], " ms"),
            (1199, b["p95_ms"] - a["p95_ms"], " ms"),
        ]:
            improved = v < 0 if unit else v > 0
            txt(
                x,
                y,
                ("0" if not round(v) else f"{v:+,.0f}".replace("-", "−")) + unit,
                11.7,
                SLATE if not round(v) else TEAL if improved else ROSE,
                True,
                "right",
            )
    txt(
        45,
        572,
        "Previous and Final count moment hits. The last three columns are changes. Lower timing errors are better.",
        10.4,
        SLATE,
    )
    txt(45, 635, "Both edges within one second", 15, DARK, True)
    for j, (k, label) in enumerate(
        [
            ("interior", "Interior"),
            ("near", "Near an edge"),
            ("outside", "Past the index"),
        ]
    ):
        a, b = groups[k]["Query"], groups[k]["Final"]
        x = 45 + 396 * j
        ax.add_patch(Rectangle((x, 666), 366, 98, color="#F2F6F9"))
        txt(x + 15, 693, label, 10.4, SLATE, True)
        txt(
            x + 15,
            733,
            f"{a['tight']} → {b['tight']} of {b['n']}",
            16,
            TEAL if b["tight"] > a["tight"] else ROSE,
            True,
        )
    txt(
        45,
        805,
        "The index follows the sampled 2 fps clock. We kept every reference unchanged, including overruns. These subgroups are descriptive.",
        10.4,
        SLATE,
    )
    txt(
        45,
        837,
        "Interior moments are a closer proxy for an edit in the middle of a longer recording. No subgroup was used for tuning.",
        10.4,
        SLATE,
    )
    fig.savefig(OUT / "location.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    stats = analyze()
    reference = json.loads((OUT / "results.json").read_text())["fresh"]
    for k in ("Query", "Final"):
        for sub in ("interior", "all"):
            assert all(
                stats["groups"][sub][k][m] == v for m, v in reference[sub][k].items()
            )
    data.write(OUT / "location.json", stats)
    plot(stats)
