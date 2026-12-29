"""Create a comparison graphic directly from aggregate output."""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY = "#132C43"
SLATE = "#51697F"
SEA = "#007B74"
BLUE = "#365ABB"
GRID = "#DEE7EE"


def main():
    report = json.loads(Path("runs/results.json").read_text())
    scores = report["comparison"]
    names = {
        "B0": "Original 5 s windows",
        "NMS": "5 s, duplicates removed",
        "Fixed": f"Fixed {report['params']['width']} s windows",
        "M1": "M1   Adaptive threshold",
        "M2": "M2   Interval contrast",
        "M3": "M3   Visual anchor",
        "M1+M2": "M1 + M2",
        "M1+M3": "M1 + M3",
        "M2+M3": "M2 + M3",
        "M1+M2+M3": "M1 + M2 + M3",
    }
    chosen = report["chosen"]
    fig = plt.figure(figsize=(13, 8.25), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1300), ylim=(825, 0))
    ax.axis("off")

    def label(x, y, s, size=11, c=NAVY, bold=False, align="left"):
        ax.text(
            x,
            y,
            s,
            va="center",
            ha=align,
            color=c,
            fontsize=size,
            weight="bold" if bold else "normal",
        )

    label(49, 40, "MULTIMODAL SEARCH    /    QVHIGHLIGHTS PILOT", 10, SEA, True)
    label(49, 86, "How often does search return the right interval?", 23, NAVY, True)
    n = report["scope"]
    label(
        49,
        127,
        f"{n['queries']} queries across {n['sources']} source videos   ·   {n['events']} labeled moments   ·   Visual search within one clip   ·   SigLIP 2 at 1 fps",
        11.5,
        SLATE,
    )
    ys = [246, 294, 342, 400, 448, 496, 554, 602, 650, 698]
    for (k, stats), y in zip(scores.items(), ys, strict=True):
        if k == chosen:
            ax.axhspan(
                y - 21, y + 21, xmin=0.029, xmax=0.97, color="#E6F6F2", zorder=-3
            )
        label(
            49,
            y,
            names[k] + ("  *" if k == chosen else ""),
            11,
            SEA if k == chosen else NAVY,
            k == chosen,
        )
    label(49, 201, "Method", 11, NAVY, True)
    scale = max(40, math.ceil(max(v["r3_50"] for v in scores.values()) / 10) * 10)
    for origin, threshold in [(360, 50), (832, 70)]:
        label(origin, 176, f"Temporal IoU ≥ {threshold}%", 12, NAVY, True)
        for value in (0, scale // 2, scale):
            x = origin + value * 270 / scale
            label(x, 205, f"{value}%", 9, SLATE, False, "center")
            ax.plot([x, x], [226, 718], color=GRID, lw=0.9, zorder=-1)
        label(origin + 336, 204, "Top 1", 10, SEA, True, "right")
        label(origin + 412, 204, "Top 3", 10, BLUE, True, "right")
        for stats, y in zip(scores.values(), ys, strict=True):
            first, third = stats[f"r1_{threshold}"], stats[f"r3_{threshold}"]
            u, v = origin + 270 * first / scale, origin + 270 * third / scale
            ax.plot([u, v], [y, y], color="#A5B9D2", lw=3, solid_capstyle="round")
            ax.scatter(v, y, s=52, color=BLUE, marker="s", zorder=4)
            ax.scatter(
                u, y, s=62, color=SEA, edgecolors="white", linewidths=0.8, zorder=5
            )
            label(origin + 336, y, f"{first:.1f}%", 10.5, SEA, True, "right")
            label(origin + 412, y, f"{third:.1f}%", 10.5, BLUE, False, "right")
    for y in [222, 371, 525, 730]:
        ax.plot([45, 1250], [y, y], color=GRID, lw=1)
    label(
        49,
        759,
        "* Selected on separate calibration footage. Top 3 counts a query once if any of its first three results qualifies.",
        10.5,
        SLATE,
    )
    label(
        49,
        790,
        "Temporal IoU is the duration of overlap divided by the duration of the union. Labels use a two-second grid.",
        10.5,
        SLATE,
    )
    fig.savefig("runs/pilot.png", dpi=150)


if __name__ == "__main__":
    main()
