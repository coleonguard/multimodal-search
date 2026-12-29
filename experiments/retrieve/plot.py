"""Render the paired search, timing and example views from the sealed measurements."""

import json

import numpy as np
from matplotlib.patches import Rectangle

from experiments.bounds import regression
from experiments.bounds.plot import BLUE, DARK, GOLD, GRID, SLATE, TEAL, page, plt

from . import calibrate, measure
from .panel import OUT

LIGHT = "#F3F6F8"
FAINT = "#E6ECF1"
MINT = "#63C9B5"
CLAY = "#B94032"
HIGHLIGHT = "#E3F6EE"
NAVY = "#153D60"
PRIMARY = "MultiPrior"


def band(ax, x, y, w, h, color):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none", zorder=0))


def finish(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=155, facecolor="white")
    plt.close(fig)


def mast(ax, txt, num, headline, sub):
    band(ax, 0, 0, 1260, 8, TEAL)
    txt(50, 44, "VIDEO SEARCH     /     CHARADES-STA", 11, TEAL, True)
    txt(1210, 44, "HELD-OUT RESULTS      •      " + num, 10, SLATE, True, "right")
    txt(48, 95, headline, 25, DARK, True)
    txt(50, 143, sub, 13, SLATE)


def scorecard(result):
    a, b = result["direct"], result["broad"]
    fig, ax, txt = page(1443)
    mast(
        ax,
        txt,
        "01",
        f"Top-3 hit rate   ·   {a['results']['all']['Baseline']['top3']:.1f}% baseline → {a['results']['all']['Diverse']['top3']:.1f}% spaced",
        "Each query searches one known video. A hit means the predicted midpoint falls inside the labeled moment.",
    )
    band(ax, 50, 183, 15, 15, BLUE)
    txt(76, 191, "First result", 12, DARK, True)
    band(ax, 235, 183, 15, 15, MINT)
    txt(261, 191, "Additional hits in the top three", 12, DARK, True)
    txt(
        1210,
        191,
        "Span and timing use the first result only.",
        11,
        SLATE,
        False,
        "right",
    )

    def section(y, title, sub, table, rows):
        txt(50, y, title, 17, DARK, True)
        txt(50, y + 33, sub, 11.4, SLATE)
        band(ax, 48, y + 57, 1164, 37, NAVY)
        txt(62, y + 76, "METHOD", 10, "white", True)
        txt(348, y + 76, "HITS     /     FIRST  →  TOP 3", 10, "white", True)
        for x, label in [
            (719, "SPAN ≥ 50%"),
            (867, "MEAN MS"),
            (1010, "P95 MS"),
            (1153, "BOTH ≤ 1 s"),
        ]:
            txt(x, y + 76, label, 9.8, "white", True, "center")
        for i, (k, label) in enumerate(rows):
            r = table[k]
            n = r["n"]
            y0 = y + 117 + 46 * i
            bold = k in ["Baseline", "IV5"]
            if bold or i % 2 == 0:
                band(ax, 48, y0 - 22, 1164, 44, "#E8EEF9" if bold else LIGHT)
            txt(62, y0, label, 11.4, DARK, bold)
            band(ax, 348, y0 - 6, 169, 12, FAINT)
            band(ax, 348, y0 - 6, 169 * r["top3_hits"] / n, 12, MINT)
            band(ax, 348, y0 - 6, 169 * r["moment_hits"] / n, 12, BLUE)
            count = (
                f"{r['moment_hits']} → {r['top3_hits']}"
                if k != "Query"
                else f"{r['moment_hits']} → —"
            )
            txt(637, y0, count, 11, DARK, True, "right")
            for x, metric in [
                (719, "iou50"),
                (867, "mean_ms"),
                (1010, "p95_ms"),
                (1153, "both1000"),
            ]:
                value = r[metric]
                s = f"{value:,.0f}" if metric.endswith("ms") else f"{value:.1f}%"
                txt(x, y0, s, 11.7, DARK, bold, "center")

    section(
        251,
        f"Reconstructed baseline   ·   {a['queries']} queries on {a['videos']} videos",
        "Reconstructed with EmbeddingGemma 2 at 360p and 4 fps. The main baseline moves its five-second window by one second.",
        a["results"]["all"],
        [
            ("Baseline", "Baseline · 1 s step"),
            ("Diverse", "Spaced alternatives"),
            ("Stride5", "Baseline · 5 s step"),
            ("Query", "Earlier CLIP model"),
            ("Multi", "Multi-scale"),
            ("MultiPrior", "Multi-scale + text prior"),
            ("Learned", "Learned ranker"),
            ("Matched", "Matched frames + text"),
            ("Joint", "Joint video + text prior"),
            ("IV5", "InternVideo2 · 5 s"),
            ("IV-MultiPrior", "InternVideo2 + text prior"),
            ("IV-Learned", "InternVideo2 + ranker"),
        ],
    )
    section(
        970,
        f"Larger check   ·   {b['queries']} queries on {b['videos']} videos",
        "All rows below use the same InternVideo2 features and fitted text projection. The smaller sample above is included here.",
        b["results"]["all"],
        [
            ("IV5", "Five-second control"),
            ("IV5Diverse", "Spaced alternatives"),
            ("Multi", "Multi-scale"),
            ("MultiPrior", "Multi-scale + text prior"),
            ("Learned", "Learned ranker"),
        ],
    )
    ax.hlines(1328, 48, 1212, color=GRID)
    txt(
        50,
        1357,
        "Span requires at least 50% temporal intersection over union. Both ≤ 1 s requires both edges to be within one second.",
        11,
        SLATE,
    )
    txt(
        50,
        1389,
        "Mean and p95 pool absolute start and end errors, including missed moments. A dash means a single answer was available.",
        11,
        SLATE,
    )
    txt(
        50,
        1419,
        "The baseline follows the described method. The editor’s deployed worker was unavailable for verification.",
        10.5,
        SLATE,
    )
    finish(fig, "scorecard")


def timing(result, panels):
    fig, ax, txt = page(1128)
    mast(
        ax,
        txt,
        "02",
        "How close were both cuts?",
        "Each point uses the larger of the two endpoint errors. A miss stays in the denominator at every tolerance.",
    )
    choices = [
        ("Baseline", "Baseline · 1 s step", NAVY),
        ("MultiPrior", "Multi-scale + text", TEAL),
        ("Learned", "Learned ranker", GOLD),
        ("IV-Learned", "InternVideo2 + ranker", BLUE),
    ]
    for j, (name, title, fields) in enumerate(
        [
            ("direct", "Paired comparison", choices),
            (
                "broad",
                "Larger InternVideo2 check",
                [
                    ("IV5", "Five-second control", NAVY),
                    ("MultiPrior", "Multi-scale + text", TEAL),
                    ("Learned", "Learned ranker", GOLD),
                ],
            ),
        ]
    ):
        start = 50 + 604 * j
        pred, index, _ = panels[name]
        y = measure.references(index)
        txt(start, 203, title, 16, DARK, True)
        txt(
            start,
            236,
            f"{len(y)} queries   /   {len(set(index['who']))} participants",
            11.5,
            SLATE,
        )
        x0 = start + 54
        x1 = start + 527
        tol = np.arange(0, 10001, 50)
        for val in range(0, 101, 20):
            ypos = 530 - 2.5 * val
            ax.hlines(ypos, x0, x1, color=GRID, lw=0.8)
            txt(x0 - 10, ypos, str(val) + "%", 10, SLATE, False, "right")
        for val in [0, 1000, 3000, 5000, 7500, 10000]:
            xx = x0 + (x1 - x0) * val / 10000
            if val == 1000:
                ax.vlines(xx, 280, 530, color=SLATE, lw=1.1, linestyle="dotted")
            txt(xx, 552, f"{val:,}", 9.4, SLATE, False, "center")
        txt(
            (x0 + x1) / 2, 580, "Tolerance at each end (ms)", 11, SLATE, False, "center"
        )
        for x, label in [
            (start + 362, "500 ms"),
            (start + 449, "1,000 ms"),
            (start + 540, "3,000 ms"),
        ]:
            txt(x, 620, label, 10.5, SLATE, True, "right")
        for i, (k, label, color) in enumerate(fields):
            err = np.abs(y - pred[k][:, 0]).max(1) * 1000
            curve = (err[:, None] <= tol).mean(0)
            ax.step(
                x0 + (x1 - x0) * tol / 10000,
                530 - 250 * curve,
                where="post",
                color=color,
                lw=2.4,
            )
            yy = 656 + i * 36
            ax.plot([start + 3, start + 27], [yy, yy], lw=3, color=color)
            txt(start + 40, yy, label, 11.4, DARK)
            for z, c in [(start + 362, 500), (start + 449, 1000), (start + 540, 3000)]:
                txt(z, yy, f"{(err <= c).mean():.1%}", 11.4, DARK, True, "right")
    ax.hlines(814, 48, 1212, color=GRID)
    txt(50, 856, "Change in timing error from the five-second baseline", 16, DARK, True)
    txt(
        50,
        893,
        "Negative values favor the alternative. Brackets show paired 95% intervals from resampling participants.",
        11.5,
        SLATE,
    )
    for x, label in [
        (63, "COMPARISON"),
        (677, "MEAN CHANGE (ms)"),
        (1030, "P95 CHANGE (ms)"),
    ]:
        txt(x, 933, label, 10.4, SLATE, True, "left" if x == 63 else "center")
    for i, (name, k, label) in enumerate(
        [
            ("direct", "MultiPrior_vs_Baseline", "Multi-scale + text vs. baseline"),
            ("direct", "IV-Learned_vs_Baseline", "InternVideo2 ranker vs. baseline"),
            ("broad", "MultiPrior_vs_IV5", "Larger sample · multi-scale + text"),
            ("broad", "Learned_vs_IV5", "Larger sample · learned ranker"),
        ]
    ):
        z = result[name]["comparisons"]["all"][k]["delta"]
        yy = 969 + 40 * i
        if i % 2 == 0:
            band(ax, 48, yy - 19, 1164, 38, LIGHT)
        txt(62, yy, label, 11.2, DARK, True)
        for x, key in [(677, "mean_ms"), (1030, "p95_ms")]:
            pt, lo, hi = z[key]
            s = f"{pt:+,.0f}   [{lo:+,.0f}, {hi:+,.0f}]".replace("-", "−")
            txt(
                x,
                yy,
                s,
                11.3,
                TEAL if hi < 0 else CLAY if lo > 0 else DARK,
                False,
                "center",
            )
    finish(fig, "timing")


def examples(pred, index):
    y = measure.references(index)
    pa = pred["Baseline"][:, 0]
    pb = pred[PRIMARY][:, 0]
    a, b = [regression.scores(y, p)[:, 0].astype(bool) for p in (pa, pb)]
    change = np.abs(pa - y).mean(1) - np.abs(pb - y).mean(1)
    chosen = []
    for group, label in [
        (~a & b, "Only multi-scale + text found it"),
        (a & ~b, "Only the baseline found it"),
        (a & b, "Both found the moment"),
        (~a & ~b, "Both missed the moment"),
    ]:
        eligible = np.flatnonzero(group)
        if not len(eligible):
            continue
        j = eligible[np.argmin(np.abs(change[eligible] - np.median(change[eligible])))]
        chosen.append((j, label))
    fig, ax, txt = page(300 + len(chosen) * 286)
    mast(
        ax,
        txt,
        "03",
        "Where the two searches placed the cuts",
        "Each row uses the same 4 fps frame vectors. Shading marks the reference. Dots show the predicted midpoints.",
    )
    for i, (j, label) in enumerate(chosen):
        ref = y[j]
        d = index["duration"][j]
        video = calibrate.load(index["vid"][j] + ".npz")
        q = int((index["vid"][:j] == index["vid"][j]).sum())
        s = video["frame"] @ video["words"][q]

        def xx(seconds, duration=d):
            return 220 + seconds * (670 / duration)

        top = 213 + 286 * i
        txt(50, top, label, 15, DARK, True)
        txt(
            889,
            top,
            f"Reference   {ref[0]:.2f}–{ref[1]:.2f} s",
            11,
            TEAL,
            True,
            "right",
        )
        txt(1022, top, "START", 10, SLATE, True, "center")
        txt(1154, top, "END", 10, SLATE, True, "center")
        band(ax, 220, top + 30, 670, 163, LIGHT)
        band(ax, xx(ref[0]), top + 30, xx(min(ref[1], d)) - xx(ref[0]), 163, "#CFECE4")
        for t in ref:
            if t <= d:
                ax.vlines(
                    xx(t), top + 30, top + 193, color=TEAL, lw=1.25, linestyle="dashed"
                )
        tx = xx((np.arange(len(s)) + 0.5) / 4)
        ty = top + 90 - 48 * (s - s.min()) / max(np.ptp(s), 1e-7)
        ax.plot(tx, ty, lw=1.7, color=SLATE)
        txt(52, top + 65, "Similarity", 11.6, SLATE, True)
        for row, (method, bar, c) in enumerate(
            [("Baseline", pa[j], NAVY), ("Multi + text", pb[j], GOLD)]
        ):
            base = top + 122 + 44 * row
            txt(52, base, method, 11.4, c, True)
            ax.plot(
                [xx(bar[0]), xx(bar[1])],
                [base, base],
                lw=10,
                color=c,
                solid_capstyle="butt",
            )
            ax.scatter(
                xx(np.mean(bar)),
                base,
                s=34,
                facecolor="white",
                edgecolor=c,
                linewidth=1,
                zorder=4,
            )
            for x, err in zip([1022, 1154], 1000 * (bar - ref), strict=True):
                txt(
                    x,
                    base,
                    (f"{err:+,.0f}" if abs(err) > 0.5 else "0").replace("-", "−"),
                    11.6,
                    c,
                    True,
                    "center",
                )
        txt(1088, top + 62, "Signed error (ms)", 11.2, SLATE, False, "center")
        for t in np.linspace(0, d, 5):
            ax.vlines(xx(t), top + 193, top + 201, color=SLATE, lw=1)
            txt(xx(t), top + 219, f"{t:.1f} s", 10, SLATE, False, "center")
        ax.hlines(top + 251, 48, 1212, color=GRID)
    y0 = 213 + 286 * len(chosen)
    txt(
        50,
        y0,
        "Negative means early. Similarity is rescaled within each video. The full reference is scored even if it runs past the clip.",
        10.7,
        SLATE,
    )
    txt(
        50,
        y0 + 32,
        "Each example is nearest the median change in mean boundary error for that outcome. The comparison uses the text prior.",
        10.7,
        SLATE,
    )
    finish(fig, "timelines")


def shortlist(result, pred, index):
    y = measure.references(index)
    first, spaced = pred["Baseline"], pred["Diverse"]
    np.testing.assert_equal(first[:, 0], spaced[:, 0])
    raw = measure.stats(y, first)[2]
    sep = measure.stats(y, spaced)[2]
    gains = sep & ~raw
    candidates = np.flatnonzero(gains if gains.any() else np.ones(len(y), bool))
    delta = np.array(
        [
            measure.stats(y[i : i + 1], spaced[i : i + 1])[0]["mean_union_s"]
            - measure.stats(y[i : i + 1], first[i : i + 1])[0]["mean_union_s"]
            for i in candidates
        ]
    )
    j = candidates[np.argmin(np.abs(delta - np.median(delta)))]
    rows = result["direct"]["results"]["all"]
    before, after = rows["Baseline"], rows["Diverse"]
    fig, ax, txt = page(1078)
    mast(
        ax,
        txt,
        "04",
        f"Top-3 hit rate rose from {before['top3']:.1f}% to {after['top3']:.1f}%",
        "Spacing preview midpoints at least four seconds apart kept the first result unchanged. Both runs used a one-second step.",
    )
    change = 100 * (sep.mean() - raw.mean())
    txt(1210, 204, f"{change:+.1f} percentage points", 15, TEAL, True, "right")
    txt(
        50,
        204,
        f"Five-second windows   ·   {len(y)} queries on {len(set(index['vid']))} videos",
        16,
        DARK,
        True,
    )
    band(ax, 48, 235, 1164, 40, NAVY)
    for x, label in [
        (62, "WINDOW STEP"),
        (384, "TOP-3 HIT RATE"),
        (551, "FIRST HIT"),
        (770, "TOP 3 SPAN"),
        (986, "UNIQUE SECONDS"),
        (1140, "RESULTS"),
    ]:
        txt(x, 255, label, 10, "white", True, "left" if x == 62 else "center")
    for i, (k, label) in enumerate(
        [
            ("StrideQuarter", "250 ms · baseline"),
            ("Baseline", "1 s · baseline"),
            ("Diverse", "1 s · spaced alternatives"),
            ("Stride5", "5 s · baseline"),
        ]
    ):
        yy = 299 + i * 48
        r = rows[k]
        if i in (0, 2):
            band(ax, 48, yy - 23, 1164, 46, HIGHLIGHT if i == 2 else LIGHT)
        txt(62, yy, label, 12, TEAL if i == 2 else DARK, True)
        txt(
            384,
            yy,
            f"{r['top3']:.1f}%",
            13,
            TEAL if k == "Diverse" else DARK,
            True,
            "center",
        )
        txt(551, yy, f"{r['moment_hits']} / {r['n']}", 12, DARK, True, "center")
        for x, val in [
            (770, f"{r['iou50_top3']:.1f}%"),
            (986, f"{r['mean_union_s']:.1f} s"),
            (1140, f"{r['mean_returned']:.2f}"),
        ]:
            txt(x, yy, val, 12, DARK, False, "center")
    txt(
        50,
        510,
        "A rescued moment" if gains.any() else "A paired example",
        16,
        DARK,
        True,
    )
    txt(
        1210, 510, f"Reference   {y[j, 0]:.2f}–{y[j, 1]:.2f} s", 12, TEAL, True, "right"
    )
    d = index["duration"][j]
    x0, x1 = 288, 1200

    def xt(t):
        return x0 + t * (x1 - x0) / d

    band(ax, x0, 555, x1 - x0, 284, LIGHT)
    band(ax, xt(y[j, 0]), 555, xt(min(y[j, 1], d)) - xt(y[j, 0]), 284, "#CFECE4")
    for t in np.linspace(0, d, 6):
        ax.vlines(xt(t), 555, 839, color=GRID, lw=0.7)
        txt(xt(t), 862, f"{t:.1f} s", 10, SLATE, False, "center")
    for t in y[j]:
        if t <= d:
            ax.vlines(xt(t), 555, 839, color=TEAL, linestyle="dashed", lw=1.4)
    for row, (label, hits, color) in enumerate(
        [("Baseline", first, NAVY), ("Spaced alternatives", spaced, TEAL)]
    ):
        offset = 582 + row * 149
        txt(50, offset + 28, label, 13, color, True)
        seconds = measure.stats(y[j : j + 1], hits[j : j + 1])[0]["mean_union_s"]
        txt(50, offset + 58, f"{seconds:.1f} unique seconds", 11, SLATE)
        for i, (lo, hi) in enumerate(hits[j]):
            if not np.isfinite(lo):
                continue
            mid = (lo + hi) / 2
            base = offset + 38 * i
            ax.plot(
                [xt(lo), xt(hi)],
                [base, base],
                lw=15,
                color=NAVY if not i else color,
                solid_capstyle="butt",
            )
            ax.scatter(
                xt(mid), base, s=44, facecolors="white", edgecolors=color, zorder=4
            )
            txt(xt(lo) + 14, base, str(i + 1), 10.5, "white", True, "center")
    ax.hlines(910, 48, 1212, color=GRID)
    txt(
        50,
        946,
        f"Top-3 hits    {before['top3_hits']}/{len(y)}  →  {after['top3_hits']}/{len(y)}",
        14,
        DARK,
        True,
    )
    txt(
        1210,
        946,
        f"{gains.sum()} gained     /     {(raw & ~sep).sum()} lost     /     {(sep & raw).sum()} kept     /     {(~sep & ~raw).sum()} missed by both",
        12,
        DARK,
        True,
        "right",
    )
    txt(
        50,
        989,
        "Unique seconds count overlapping footage once. The last two columns are averages. Actual agent viewing time was not measured.",
        11,
        SLATE,
    )
    txt(
        50,
        1027,
        "Numbers indicate rank. Dots show midpoints. The example is nearest the median change in coverage among rescues."
        if gains.any()
        else "Numbers indicate rank. Dots show midpoints. The example is nearest the median change in coverage.",
        11,
        SLATE,
    )
    finish(fig, "shortlist")


def main():
    calibrate.verify()
    result = json.loads((OUT / "results.json").read_text())
    panels = measure.panels()
    scorecard(result)
    timing(result, panels)
    examples(*panels["direct"][:2])
    shortlist(result, *panels["direct"][:2])


if __name__ == "__main__":
    main()
