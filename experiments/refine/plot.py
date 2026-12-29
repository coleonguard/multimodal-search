"""Render aggregate evidence only. No frames, labels or per-query traces in figures."""

import json

import numpy as np

from experiments.bounds.plot import BLUE, DARK, GOLD, GRID, PALE, SLATE, TEAL, page, plt

from .corpus import OUT

METHODS = {
    "5s": "Original 5 s hit",
    "M2": "Interval scorer",
    "Anchor": "Fixed 7.4 s window",
    "Query": "Previous query model",
    "Gate": "Choose existing edge",
    "Median": "Median estimate",
    "Local": "Local scan",
    "Scan": "Full scan",
    "Balanced": "Shrink uncertain edges",
    "Tail": "Penalize large misses",
    "Recheck2": "Recheck at 2 fps",
    "Recheck4": "Recheck at 4 fps",
}


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def intervals(folder):
    results = read(folder, "results")
    test = results["test"]
    picked = results["selected"]
    profile = results["cohort"]
    fig, ax, txt = page(1120)
    txt(45, 38, "MULTIMODAL SEARCH     /     HELD-OUT VIDEO", 10, TEAL, True)
    txt(45, 83, "Did we find the moment and both edges?", 23, DARK, True)
    txt(
        45,
        126,
        f"Charades-STA    /    {profile['queries']} new queries    /    {profile['videos']} videos    /    {profile['people']} participants    /    First prediction, including misses",
        11.4,
        SLATE,
    )
    txt(46, 194, "Method", 11, DARK, True)
    columns = [
        (398, "Moment", "center inside", "center"),
        (548, "Span", "IoU ≥ 50%", "iou50"),
        (716, "Mean error", "per edge", "mean_ms"),
        (884, "p95 error", "per edge", "p95_ms"),
        (1040, "Both edges", "≤ 500 ms", "both500"),
        (1200, "Both edges", "≤ 1,000 ms", "both1000"),
    ]
    for x, h, s, _ in columns:
        txt(x, 180, h, 11, DARK, True, "right")
        txt(x, 204, s, 10, SLATE, False, "right")
    ax.plot([43, 1212], [223, 223], color=GRID)
    for i, (method, name) in enumerate(METHODS.items()):
        y = 248 + i * 34
        bold = method in (picked, "Query")
        c = TEAL if method == picked else BLUE if method == "Query" else DARK
        if bold:
            ax.axhspan(
                y - 16.5,
                y + 16.5,
                xmin=0.027,
                xmax=0.968,
                color=PALE if method == picked else "#EFF3FC",
            )
        txt(45, y, name, 10.9, c, bold)
        for x, _, _, k in columns:
            v = test["all"][method][k]
            cell = f"{v:,.0f} ms" if k.endswith("ms") else f"{v:.2f}%"
            txt(x, y, cell, 10.9, c, bold, "right")
    txt(
        45,
        673,
        "Blue marks the previous method. Green marks the method selected before test scoring. The last two rows use identical read rules.",
        10,
        SLATE,
    )
    txt(45, 728, "How accurate are the cuts at different tolerances?", 16, DARK, True)
    txt(
        45,
        766,
        "Share of all queries with both edges within the allowed error",
        10.8,
        SLATE,
    )
    chart = fig.add_axes([0.08, 0.105, 0.535, 0.168])
    chart.spines[:].set_visible(False)
    chart.grid(axis="y", color=GRID)
    chart.tick_params(axis="both", length=0, labelsize=10, pad=8, colors=SLATE)
    chart.set_xticks(
        [0, 1, 2, 4, 6, 8, 10], ["0", "1 s", "2 s", "4 s", "6 s", "8 s", "10 s"]
    )
    chart.set_yticks(np.arange(0, 101, 20), [f"{i}%" for i in range(0, 101, 20)])
    chart.set_xlim(0, 10)
    chart.set_ylim(0, 100)
    chart.axvline(1, color="#9FAFBC", linestyle=":", lw=1)
    for j, (k, c) in enumerate([("Query", BLUE), ("Anchor", GOLD), (picked, TEAL)]):
        curve = test["both_within_ms"][k]
        x = np.arange(101) / 10
        y = [curve[str(100 * i)] for i in range(101)]
        chart.plot(x, y, color=c, lw=2.2)
        chart.scatter(1, y[10], s=20, color=c, zorder=4)
        yy = 817 + 32 * j
        ax.plot([837, 870], [yy, yy], color=c, lw=2.6)
        txt(884, yy, METHODS[k], 10.6, c, True)
    subset = test["pairs"][picked + "-Query"]["common_moments"]
    txt(836, 930, f"On {subset['old']['n']} shared moment hits", 11, DARK, True)
    for j, (label, key) in enumerate([("Mean", "mean_ms"), ("p95", "p95_ms")]):
        txt(837, 963 + 29 * j, label, 10.5, SLATE)
        txt(
            917,
            963 + 29 * j,
            f"{subset['old'][key]:,.0f} → {subset['new'][key]:,.0f} ms",
            11,
            DARK,
            True,
        )
    txt(
        45,
        1083,
        "The general index uses 2 fps. The 4 fps recheck can read extra frames near uncertain boundaries. Times measure label agreement.",
        10,
        SLATE,
    )
    fig.savefig(OUT / "timing.png", dpi=145)
    plt.close(fig)


def diagnosis(folder):
    data = read(folder, "results")["test"]
    breakdown = data["error_breakdown"]["Query"]
    baseline = data["all"]["Query"]
    backup = data["query_with_5s"]
    n = baseline["n"]
    fig, ax, txt = page(842)
    txt(45, 38, "MULTIMODAL SEARCH     /     ERROR ANALYSIS", 10, TEAL, True)
    txt(45, 83, "Where do the largest timing errors come from?", 21, DARK, True)
    txt(
        45,
        127,
        f"Previous query model    /    {n} held-out queries    /    A miss means the predicted midpoint fell outside the reference.",
        11,
        SLATE,
    )

    def bar(y, left, right, color):
        for a, b, c in [(0, 100, "#EFF3F6"), (0, left, BLUE), (left, right, color)]:
            ax.plot(
                [338 + 5.45 * a, 338 + 5.45 * b],
                [y, y],
                lw=13,
                color=c,
                solid_capstyle="butt",
            )

    txt(45, 186, "Share attributable to moment misses", 15, DARK, True)
    txt(1040, 186, "Misses", 11, GOLD, True, "right")
    txt(1200, 186, "Hits", 11, BLUE, True, "right")
    rows = [
        ("Queries", 100 * breakdown["misses"]["n"] / n),
        ("Total absolute edge error", breakdown["miss_share_abs_error_pct"]),
        (
            "Edges at or above p95",
            100 * breakdown["tail_edges_from_misses"] / breakdown["tail_edges"],
        ),
    ]
    for j, (label, share) in enumerate(rows):
        y = 238 + 47 * j
        txt(45, y, label, 11.3)
        bar(y, 100 - share, 100, GOLD)
        txt(1040, y, f"{share:.2f}%", 11.5, GOLD, True, "right")
        txt(1200, y, f"{100 - share:.2f}%", 11.5, BLUE, True, "right")
    txt(
        45,
        388,
        f"Mean error per edge was {breakdown['hits']['mean_ms']:,.0f} ms on {breakdown['hits']['n']} hits and {breakdown['misses']['mean_ms']:,.0f} ms on {breakdown['misses']['n']} misses. The p95 threshold was {baseline['p95_ms']:,.0f} ms.",
        10.8,
        SLATE,
    )
    ax.plot([45, 1200], [427, 427], color=GRID)
    txt(45, 478, "How often does either candidate work?", 15, DARK, True)
    txt(995, 478, "First", 11, BLUE, True, "right")
    txt(1100, 478, "Added", 11, TEAL, True, "right")
    txt(1200, 478, "Either", 11, DARK, True, "right")
    for j, (label, key, alt) in enumerate(
        [
            ("Moment hit", "center", "moment"),
            ("Span IoU ≥ 50%", "iou50", "iou50"),
            ("Both edges ≤ 1,000 ms", "both1000", "both1000"),
        ]
    ):
        y = 536 + 50 * j
        a = baseline[key]
        b = backup[alt]["either_pct"]
        txt(45, y, label, 11.3)
        bar(y, a, b, TEAL)
        txt(995, y, f"{a:.2f}%", 11.2, BLUE, True, "right")
        txt(1100, y, f"+{backup[alt]['recovered']}", 11.2, TEAL, True, "right")
        txt(1200, y, f"{b:.2f}%", 11.2, DARK, True, "right")
    txt(
        45,
        710,
        f"The original five-second hit covers {backup['moment']['recovered']} of the {breakdown['misses']['n']} missed moments.",
        13,
        TEAL,
        True,
    )
    txt(
        45,
        763,
        "Added counts queries rescued by a second complete interval. Each row assumes a perfect choice for that specific metric.",
        10.6,
        SLATE,
    )
    txt(
        45,
        794,
        "This exploratory comparison sets a ceiling for a two-candidate selector. An agent still needs to choose the better result.",
        10.6,
        SLATE,
    )
    fig.savefig(OUT / "diagnosis.png", dpi=145)
    plt.close(fig)


def repeated(folder):
    report = read(folder, "repeats")
    qv = report["methods"]
    p = report["profile"]
    costs = read(folder, "compact")
    fig, ax, txt = page(966)
    txt(45, 38, "MULTIMODAL SEARCH     /     REPEATED MOMENTS", 10, TEAL, True)
    txt(45, 82, "Fewer tokens with every candidate visible", 22, DARK, True)
    txt(
        45,
        127,
        f"QVHighlights    /    {p['queries']} new queries    /    {p['sources']} sources    /    {p['events']} labeled events    /    {p['multi_queries']} multi-answer queries",
        11,
        SLATE,
    )
    txt(45, 184, "What changes when overlapping results are hidden?", 15, DARK, True)
    headers = [
        (432, "Visible", "predictions"),
        (570, "Matched", "matches"),
        (687, "Missed", "misses"),
        (814, "Splits", "split_refs"),
        (938, "Merges", "merge_predictions"),
        (1055, "Top 3", "r3_50"),
        (1200, "Event F1", "f1"),
    ]
    txt(46, 236, "Results kept separate", 11, DARK, True)
    for x, h, _ in headers:
        txt(x, 236, h, 11, DARK, True, "right")
    ax.plot([44, 1206], [260, 260], color=GRID)
    for i, (k, label) in enumerate(
        [
            ("Flat", "All results"),
            ("Protect1", "First result"),
            ("Protect2", "First two results"),
            ("Protect3", "First three results"),
        ]
    ):
        y = 286 + i * 42
        if i == 0:
            ax.axhspan(y - 19, y + 19, xmin=0.027, xmax=0.968, color=PALE)
        c = TEAL if i == 0 else DARK
        txt(46, y, label, 11.3, c, i == 0)
        for x, _, field in headers:
            v = qv[k][field]
            txt(
                x,
                y,
                f"{v:.2f}%" if field in ("f1", "r3_50") else str(v),
                11.3,
                c,
                i == 0,
                "right",
            )
    txt(
        45,
        457,
        "Top 3 counts queries with at least one IoU ≥ 50% in the first three results. Event F1 counts all one-to-one matches.",
        10.5,
        SLATE,
    )
    txt(
        45,
        488,
        f"Expanding the groups reproduced the original ranking on all {p['queries']} queries. Hidden candidates still need a second read.",
        10.5,
        SLATE,
    )
    txt(45, 555, "What does the agent have to read?", 15, DARK, True)
    txt(45, 594, "Mean tokens per query for the result list alone", 11, SLATE)
    txt(1025, 593, "Tokens", 10.7, SLATE, True, "right")
    txt(1200, 593, "Visible hits", 10.7, SLATE, True, "right")
    methods = costs["methods"]
    for j, (k, label, c) in enumerate(
        [
            ("objects", "Full JSON objects", BLUE),
            ("grouped_heads", "Only group leaders", GOLD),
            ("compact_linked", "Compact with group links", TEAL),
            ("compact", "Compact ranked list", TEAL),
        ]
    ):
        r = methods[k]
        y = 644 + 52 * j
        txt(46, y, label, 11.2, c, k == "compact_linked")
        width = 572 * r["per_query"] / methods["objects"]["per_query"]
        ax.plot([348, 920], [y, y], lw=11, color="#EFF3F6", solid_capstyle="butt")
        ax.plot([348, 348 + width], [y, y], lw=11, color=c, solid_capstyle="butt")
        txt(1025, y, f"{r['per_query']:.2f}", 11.4, c, True, "right")
        count = qv["Protect1" if k == "grouped_heads" else "Flat"]["predictions"]
        txt(1200, y, str(count), 11.4, c, k == "compact_linked", "right")
    txt(
        45,
        868,
        f"Compact rows with links preserve all {costs['hits']} hits and use {methods['compact_linked']['reduction_pct']:.1f}% fewer result tokens.",
        13,
        TEAL,
        True,
    )
    txt(
        45,
        906,
        f"Counts use {costs['tokenizer']}. The shared schema costs {costs['once_per_session_schema_tokens']} tokens once per session. Timings, frames and model reasoning are excluded.",
        10.2,
        SLATE,
    )
    txt(
        45,
        934,
        "This is a serialization comparison. The agent’s ability to interpret a compact response still needs a separate test.",
        10.2,
        SLATE,
    )
    fig.savefig(OUT / "repeats.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    repeated(OUT)
    intervals(OUT)
    diagnosis(OUT)
