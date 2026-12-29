"""Convert the aggregate scorecards and saved top-one predictions to static figures."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import OUT, write

DARK = "#102E43"
SLATE = "#486176"
TEAL = "#00766B"
BLUE = "#3E5BB9"
GOLD = "#AF5516"
GRID = "#DDE6EB"
PALE = "#E4F5F0"
NAMES = {
    "M2": "Previous interval scorer",
    "Anchor": "Fixed width at hit",
    "5s": "Original 5 s hit",
    "Query": "Query-aware model",
    "Blend": "Blended estimate",
    "Median": "Visual median model",
}


def read(name):
    return json.loads((OUT / name).read_text())


def page(height):
    fig = plt.figure(figsize=(12.6, height / 100), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1260), ylim=(height, 0))
    ax.axis("off")

    def txt(x, y, s, size=11, c=DARK, weight=False, align="left"):
        ax.text(
            x,
            y,
            s,
            fontsize=size,
            ha=align,
            va="center",
            color=c,
            fontweight="bold" if weight else "normal",
        )

    return fig, ax, txt


def language():
    report = read("language.json")
    data = report["by_subset"]["all"]
    people = report["split"]["items"]["holdout"]["participants"]
    curves = {}
    xs = np.arange(0, 10001, 100)
    with np.load(OUT / "char0.npz") as d, np.load(OUT / "estimates.npz") as pred:
        for k in pred.files:
            err = np.max(np.abs(d["y"] - pred[k]), axis=1) * 1000
            curves[k] = [round(100 * float((err <= x).mean()), 3) for x in xs]
    write(
        OUT / "tolerances.json", {"tolerance_ms": xs.tolist(), "both_edges_pct": curves}
    )
    fig, ax, txt = page(1080)
    txt(46, 36, "MULTIMODAL SEARCH     /     LANGUAGE TO VIDEO", 10, TEAL, True)
    txt(46, 80, "Finding a moment and placing the cut", 24, DARK, True)
    txt(
        46,
        120,
        f"Charades-STA    /    {data['M2']['n']:,} held-out queries    /    {people} participants    /    One prediction per query, including misses",
        11.2,
        SLATE,
    )
    headers = [
        (442, "Moment hit", "center inside"),
        (617, "Span hit", "IoU ≥ 50%"),
        (813, "Mean error", "per edge"),
        (998, "p95 error", "per edge"),
        (1200, "Both edges", "within 1 s"),
    ]
    for x, h, sub in headers:
        txt(x, 173, h, 11, DARK, True, "right")
        txt(x, 196, sub, 10, SLATE, False, "right")
    txt(48, 183, "Method", 11, DARK, True)
    ax.plot([44, 1210], [219, 219], color=GRID)
    for i, k in enumerate(("5s", "M2", "Anchor", "Median", "Blend", "Query")):
        r = data[k]
        y = 245 + i * 42
        if k == "Query":
            ax.axhspan(y - 20, y + 20, xmin=0.028, xmax=0.968, color=PALE)
        c = TEAL if k == "Query" else DARK
        txt(48, y, NAMES[k], 11.3, c, k == "Query")
        for (x, *_), name in zip(
            headers, ("center", "iou50", "mean_ms", "p95_ms", "both1000"), strict=True
        ):
            v = f"{r[name]:,.0f} ms" if name.endswith("ms") else f"{r[name]:.2f}%"
            highlight = k == "Anchor" and name == "both1000"
            txt(
                x,
                y,
                v,
                11.3,
                GOLD if highlight else c,
                highlight or k == "Query",
                "right",
            )
    txt(46, 518, "How close are both edges?", 16, DARK, True)
    txt(
        46,
        552,
        "Share of queries where both start and end land within the allowed error",
        10.5,
        SLATE,
    )
    plot = fig.add_axes([0.079, 263 / 1080, 0.56, 225 / 1080])
    plot.spines[:].set_visible(False)
    plot.set_axisbelow(True)
    plot.grid(axis="y", color=GRID, linewidth=0.85)
    plot.set(xlim=(0, 10000), ylim=(0, 80))
    plot.set_yticks([0, 20, 40, 60, 80], [f"{i}%" for i in (0, 20, 40, 60, 80)])
    plot.set_xticks(
        [0, 1000, 2500, 5000, 7500, 10000], ["0", "1s", "2.5s", "5s", "7.5s", "10s"]
    )
    plot.tick_params(axis="both", colors=SLATE, labelsize=10, length=0, pad=8)
    plot.axvline(1000, color="#8597A4", linestyle=":", lw=1.2)
    for i, (key, color) in enumerate((("Query", TEAL), ("Anchor", GOLD), ("M2", BLUE))):
        plot.plot(xs, curves[key], lw=2.3, color=color)
        plot.scatter(1000, curves[key][10], color=color, s=22, zorder=4)
        y = 615 + i * 34
        ax.plot([867, 897], [y, y], lw=2.6, color=color)
        txt(910, y, NAMES[key], 10.5, color, True)
    txt(867, 755, "At a 1 s tolerance, fixed width", 11, DARK, True)
    txt(867, 779, "leads. The query-aware model", 11, DARK)
    txt(867, 803, "reduces the largest misses.", 11, DARK)
    diag = read("diagnostics.json")["charades"]["center"]
    old, new = diag["common"]["M2"], diag["common"]["Query"]
    ax.axhspan(877, 1000, xmin=0.028, xmax=0.968, color="#F1F5F9")
    txt(
        49,
        906,
        f"Timing on the {diag['both']:,} moments both methods found",
        14,
        DARK,
        True,
    )
    txt(50, 942, "Previous interval scorer  →  Query-aware model", 10.5, SLATE)
    for x, name, key in [
        (50, "Mean error", "mean_ms"),
        (445, "p95 error", "p95_ms"),
        (837, "Both within 1 s", "both1000"),
    ]:
        fmt = ",.0f" if key.endswith("ms") else ".2f"
        unit = " ms" if key.endswith("ms") else "%"
        txt(
            x,
            975,
            f"{name}    {old[key]:{fmt}}{unit}  →  {new[key]:{fmt}}{unit}",
            11.5,
            TEAL,
            True,
        )
    txt(
        46,
        1041,
        "Visual features are sampled every 500 ms. Most reference times use 100 ms steps. Scores measure agreement with those labels.",
        10,
        SLATE,
    )
    fig.savefig(OUT / "timing.png", dpi=145)
    plt.close(fig)


def export():
    d = read("language.json")
    rows = [
        {"subset": n, "model": k, **v}
        for n, methods in d["by_subset"].items()
        for k, v in methods.items()
    ]
    common = read("diagnostics.json")["charades"]["center"]["common"]
    rows.extend(
        {"subset": "both_center_hit", "model": k, **v} for k, v in common.items()
    )
    with (OUT / "timing.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def structure():
    qv = read("multi.json")
    actions = read("actions.json")["all"]
    repair = read("repair.json")["all"]
    rows = {}
    for k, r in qv["methods"].items():
        rows[("QVHighlights", k)] = {
            "events": r["events"],
            "predictions": r["predictions"],
            "matches": r["matches"],
            "misses": r["misses"],
            "extra": r["extra"],
            "splits": r["split_refs"],
            "merges": r["merge_predictions"],
            "f1": r["f1"],
        }
    for k, r in {**actions["methods"], "Reopen": repair["Reopen"]}.items():
        rows[("actions", k)] = {
            "events": r["events"],
            "predictions": r["proposals"],
            "matches": r["matched"],
            "misses": r["missed"],
            "extra": r["extra"],
            "splits": r["splits"],
            "merges": r["merges"],
            "f1": r["f1"],
        }
    with (OUT / "structure.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "task",
                "method",
                *next(iter(rows.values())),
                "precision_pct",
                "recall_pct",
                "merges_per100_predictions",
                "splits_per100_events",
            ]
        )
        for (ds, k), r in rows.items():
            g, p, m = r["events"], r["predictions"], r["matches"]
            writer.writerow(
                [
                    ds,
                    k,
                    *r.values(),
                    round(100 * m / p, 2),
                    round(100 * m / g, 2),
                    round(100 * r["merges"] / p, 2),
                    round(100 * r["splits"] / g, 2),
                ]
            )
    fig, ax, txt = page(1070)
    txt(46, 36, "MULTIMODAL SEARCH     /     REPEATED EVENTS", 10, TEAL, True)
    txt(46, 80, "What gets lost when we remove duplicates?", 23, DARK, True)
    txt(
        46,
        123,
        "One-to-one matches require at least 50% temporal IoU. Bars compare counts within a column and panel.",
        11,
        SLATE,
    )
    columns = [
        (423, "Matches", "matches"),
        (585, "Missed", "misses"),
        (747, "Extra", "extra"),
        (909, "Splits", "splits"),
        (1071, "Merges", "merges"),
        (1199, "F1", "f1"),
    ]

    def panel(y, ds, title, sub, models, picked):
        txt(46, y, title, 15, DARK, True)
        txt(46, y + 33, sub, 10.6, SLATE)
        txt(46, y + 78, "Method", 11, DARK, True)
        for x, h, _ in columns:
            txt(x, y + 78, h, 11, DARK, True, "right")
        ax.plot([45, 1210], [y + 100, y + 100], color=GRID)
        for i, (k, label) in enumerate(models):
            cy = y + 125 + i * 39
            chosen = k == picked
            if chosen:
                ax.axhspan(cy - 19, cy + 19, xmin=0.028, xmax=0.968, color=PALE)
            c = TEAL if chosen else DARK
            txt(48, cy, label, 11, c, chosen)
            for x, _, key in columns:
                val = rows[ds, k][key]
                if key != "f1":
                    cap = max(rows[ds, name][key] for name, _ in models)
                    start = x - 131
                    if val:
                        ax.plot(
                            [start, start + 79 * val / cap],
                            [cy, cy],
                            lw=6,
                            solid_capstyle="butt",
                            color=TEAL
                            if key == "matches"
                            else GOLD
                            if key in ("splits", "merges")
                            else "#8BA1B7",
                        )
                txt(
                    x,
                    cy,
                    f"{val:.2f}%" if key == "f1" else f"{val:,}",
                    11,
                    c,
                    chosen,
                    "right",
                )

    profile = qv["profile"]
    chosen = rows["QVHighlights", qv["lock"]["selected"]]
    base = rows["QVHighlights", "M2"]
    smooth = rows["actions", "Smooth"]
    picked = rows["actions", "Selected"]
    panel(
        185,
        "QVHighlights",
        f"Text search   /   {profile['events']:,} moments",
        f"QVHighlights    •    {profile['queries']} queries, {profile['sources']} new sources    •    {profile['multi_queries']} queries have multiple answers",
        [
            ("M2", "Previous scorer"),
            ("TopOne", "Top result only"),
            ("Suppress", "Suppress overlaps"),
            ("Valleys", "Suppress + split dips"),
            ("Path", "Sequence model"),
        ],
        qv["lock"]["selected"],
    )
    txt(
        46,
        515,
        f"The selected repair removes {base['extra'] - chosen['extra']} extra predictions and loses {base['matches'] - chosen['matches']} matches. Its effect on merges is uncertain.",
        11,
        DARK,
        True,
    )
    panel(
        584,
        "actions",
        f"Repeated actions   /   {picked['events']:,} events",
        f"GTEA and 50 Salads    •    {actions['videos']} videos, {actions['subjects']} people    •    Fixed action vocabulary, scored separately from language search",
        [
            ("Smooth", "Smooth scores"),
            ("Switch", "Penalize switches"),
            ("Gated", "Allow visual changes"),
            ("Snap", "Move to transitions"),
            ("Selected", "Selected by fold"),
            ("Reopen", "Reopen gaps*"),
        ],
        "Selected",
    )
    txt(
        46,
        955,
        f"Compared with smoothing, the selected decoder produces {smooth['splits'] - picked['splits']} fewer splits and {picked['merges'] - smooth['merges']} more merges.",
        11,
        DARK,
        True,
    )
    txt(
        46,
        1004,
        "Green rows show calibration choices. *Reopening gaps was exploratory. Split and merge counts can overlap other errors.",
        10,
        SLATE,
    )
    txt(
        46,
        1034,
        "A split links one event to multiple predictions. A merge links one prediction to multiple events. Links cover ≥ 50% of the shorter span.",
        10,
        SLATE,
    )
    fig.savefig(OUT / "structure.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    language()
    structure()
    export()
