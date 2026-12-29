"""Aggregate scorecard, a paired comparison, and anonymous example timelines."""

import json

import numpy as np
from matplotlib.patches import Rectangle

from experiments.bounds import regression
from experiments.bounds.plot import BLUE, DARK, GOLD, GRID, PALE, SLATE, TEAL, page, plt

from . import evidence, report
from .reserve import OUT

ROSE = "#B4473D"
LIGHT = "#F2F6F9"
LILAC = "#6156A3"


def scorecard(r):
    s = r["fresh"]
    data = s["all"]
    picked = r["selected"]
    n = s["queries"]
    fig, ax, txt = page(1170)
    txt(45, 38, "MULTIMODAL SEARCH     /     CANDIDATE SELECTION", 10, TEAL, True)
    txt(45, 85, "Does a second candidate improve the cut?", 22, DARK, True)
    txt(
        45,
        129,
        f"Charades-STA    /    {n} new queries    /    {r['cohort']['videos']} videos    /    {s['participants']} participants    /    All first predictions, including misses",
        11,
        SLATE,
    )
    for j, (label, key, unit) in enumerate(
        [
            ("Moment hits", "center_pp", "pp"),
            ("Span hits", "iou50_pp", "pp"),
            ("Mean edge error", "mean_ms", "ms"),
            ("p95 edge error", "p95_ms", "ms"),
        ]
    ):
        diff, lo, hi = s["effects"]["Final-Query"]["delta"][key]
        improved = diff < 0 if unit == "ms" else diff > 0
        x = 45 + 296 * j
        ax.add_patch(Rectangle((x, 165), 276, 132, color=LIGHT))
        txt(x + 17, 190, label, 10.8, SLATE, True)

        def signed(v, unit=unit):
            return (
                "0" if not v else f"{v:+,.0f}" if unit == "ms" else f"{v:+.2f}"
            ).replace("-", "−")

        txt(
            x + 17, 232, signed(diff) + " " + unit, 19, TEAL if improved else ROSE, True
        )
        txt(x + 17, 272, f"95% CI   {signed(lo)} to {signed(hi)}", 9.5, SLATE)
    txt(
        45,
        326,
        "Changes compare selection plus repair with the previous model. Intervals resample participants. pp = percentage points.",
        10.4,
        SLATE,
    )
    cols = [
        (400, "Moment", "center inside", "center"),
        (549, "Span", "IoU ≥ 50%", "iou50"),
        (719, "Mean", "per edge", "mean_ms"),
        (881, "p95", "per edge", "p95_ms"),
        (1043, "Both edges", "≤ 500 ms", "both500"),
        (1200, "Both edges", "≤ 1,000 ms", "both1000"),
    ]
    txt(45, 391, "Method", 11, DARK, True)
    for x, h, sub, _ in cols:
        txt(x, 378, h, 11, DARK, True, "right")
        txt(x, 403, sub, 10, SLATE, False, "right")
    ax.plot([45, 1210], [422, 422], color=GRID)
    methods = [
        ("Query", "Previous model"),
        ("Five", "Original 5 s hit"),
        ("Geometry", "Timing and text priors"),
        ("Pool", "Pooled frames"),
        ("Shuffle", "Shuffled frames · CNN"),
        ("Temporal", "Ordered frames · CNN"),
        ("OrderedTree", "Ordered frames · trees"),
        (picked, "Combined selector"),
        ("Final", "Selector + edge repair"),
        ("UnlimitedCut", "No jump limit + repair"),
        ("QueryEdges", "Previous + repair only"),
    ]
    for i, (name, label) in enumerate(methods):
        y = 447 + 33 * i
        bold = name in ("Query", "Final")
        c = {"Query": BLUE, "Final": TEAL, picked: LILAC}.get(name, DARK)
        if bold:
            ax.add_patch(
                Rectangle(
                    (34, y - 16), 1180, 32, color=PALE if name == "Final" else "#EEF2FC"
                )
            )
        txt(45, y, label, 10.7, c, bold)
        for x, _, _, k in cols:
            v = data[name][k]
            txt(
                x,
                y,
                f"{v:,.0f} ms" if k.endswith("ms") else f"{v:.2f}%",
                10.8,
                c,
                bold,
                "right",
            )
    txt(45, 824, "How close were both edges?", 15, DARK, True)
    txt(45, 860, "Share of queries where both errors fit the tolerance", 10.9, SLATE)
    chart = fig.add_axes([0.083, 0.083, 0.515, 0.148])
    chart.spines[:].set_visible(False)
    chart.grid(axis="y", color=GRID)
    chart.set_xlim(0, 10)
    chart.set_ylim(0, 100)
    chart.set_xticks(
        [0, 1, 2, 4, 6, 8, 10], ["0", "1 s", "2 s", "4 s", "6 s", "8 s", "10 s"]
    )
    chart.set_yticks(np.arange(0, 101, 20), [f"{j}%" for j in range(0, 101, 20)])
    chart.tick_params(axis="both", length=0, labelsize=9.6, pad=6, colors=SLATE)
    chart.axvline(1, color=SLATE, linestyle=":", lw=1)
    for j, (k, label, c) in enumerate(
        [
            ("Query", "Previous model", BLUE),
            (picked, "Combined selector", LILAC),
            ("Final", "Selector + edge repair", TEAL),
        ]
    ):
        y = s["tolerance_pct"][k]
        chart.plot(
            np.arange(101) / 10, y, color=c, lw=2.1, ls="--" if k == picked else "-"
        )
        chart.scatter(1, y[10], s=21, color=c, zorder=4)
        yy = 911 + 30 * j
        ax.plot([818, 856], [yy, yy], color=c, lw=2.6, ls="--" if k == picked else "-")
        txt(871, yy, label, 10.5, c, True)
    shared = s["effects"]["Final-Query"]["common_moments"]
    txt(818, 1014, f"On {shared['old']['n']} shared moment hits", 11, DARK, True)
    for j, (lab, k) in enumerate([("Mean", "mean_ms"), ("p95", "p95_ms")]):
        txt(819, 1048 + 28 * j, lab, 10.6, SLATE)
        txt(
            905,
            1048 + 28 * j,
            f"{shared['old'][k]:,.0f} → {shared['new'][k]:,.0f} ms",
            11,
            DARK,
            True,
        )
    txt(
        45,
        1135,
        "CLIP at 2 fps within the correct source. The selector sees 16 samples per candidate. Repair moves each switched edge by up to 1.5 s.",
        10,
        SLATE,
    )
    fig.savefig(OUT / "scorecard.png", dpi=150)
    plt.close(fig)


def samples(y, pred, meta):
    """One actual example per category, ordered by the magnitude of the change."""
    q, f, final = [regression.scores(y, pred[k]) for k in ("Query", "Five", "Final")]
    a, b = [z[:, 0].astype(bool) for z in (q, f)]
    switch, allowed = meta["switch"], meta["eligible"]
    err = np.abs(q[:, 3:5].mean(1) - final[:, 3:5].mean(1))
    definitions = [
        ("Recovered the moment", ~a & b & switch, err),
        ("Lost a correct hit", a & ~b & switch, err),
        ("Both candidates hit", a & b & switch, err),
        (
            "Backup outside the limit",
            ~a & b & ~allowed,
            np.abs(pred["Query"].mean(1) - pred["Five"].mean(1)),
        ),
    ]
    out = []
    for label, mask, key in definitions:
        rows = np.flatnonzero(mask)
        if len(rows):
            i = rows[np.argsort(key[rows], kind="stable")[len(rows) // 2]]
            out.append((label, len(rows), i))
    return out


def timelines(r):
    s = r["fresh"]
    e = evidence.load("fresh")
    y = report.references("fresh", e)
    with np.load(OUT / "pred_fresh.npz") as p, np.load(OUT / "meta_fresh.npz") as m:
        pred = dict(p)
        chosen = samples(y, pred, m)
    pick = r["selected"]
    count = s["routing"]
    after = s["effects"]["Final-" + pick]["moment"]
    net = after["gained"] - after["lost"]
    hits = count["both"] + count["query_only"]
    end = hits + count["won"] - count["lost"] + net
    height = 420 + 243 * len(chosen)
    fig, ax, txt = page(height)
    txt(45, 38, "MULTIMODAL SEARCH     /     DECISION TIMELINES", 10, TEAL, True)
    txt(45, 82, "When does switching help or hurt?", 22, DARK, True)
    txt(
        45,
        126,
        f"{count['switched']} switches on {s['queries']} queries. A candidate counts as a hit when its midpoint falls inside the reference.",
        11.2,
        SLATE,
    )
    for j, (name, v, c) in enumerate(
        [
            ("Previous hits", str(hits), BLUE),
            ("Recovered", f"+{count['won']}", TEAL),
            ("Lost", f"−{count['lost']}", ROSE),
            ("Edge repair", f"{net:+d}".replace("-", "−") if net else "0 net", LILAC),
            ("Final hits", str(end), DARK),
        ]
    ):
        x = 45 + j * 237
        ax.add_patch(Rectangle((x, 158), 219, 103, color=LIGHT))
        txt(x + 17, 185, name, 10.6, SLATE, True)
        txt(x + 17, 228, v, 19, c, True)
    txt(
        45,
        302,
        "Shading shows the reference. Dots mark midpoints. Each example uses its own time scale in seconds from the reference start.",
        10.6,
        SLATE,
    )
    for j, (name, n, i) in enumerate(chosen):
        top = 348 + j * 243
        gold = y[i]
        times = np.stack([pred[k][i] for k in ("Query", "Five", "Final")]) - gold[0]
        stop = gold[1] - gold[0]
        txt(45, top, name, 13, DARK, True)
        txt(635, top, f"{n} cases", 10.7, SLATE, False, "right")
        txt(1049, top, "Start error", 10.6, SLATE, True, "right")
        txt(1200, top, "End error", 10.6, SLATE, True, "right")
        low = min(times.min(), 0) - 0.8
        high = max(stop, times.max()) + 0.8

        def scale(t, lo=low, hi=high):
            return 215 + (t - lo) * 660 / (hi - lo)

        ax.add_patch(
            Rectangle(
                (scale(0), top + 36), scale(stop) - scale(0), 130, color="#DCE8ED"
            )
        )
        for bound in [0, stop]:
            ax.plot([scale(bound)] * 2, [top + 36, top + 166], color="#8296A5", lw=1.3)
        for l, (title, c) in enumerate(
            [("Previous", BLUE), ("5 s candidate", GOLD), ("Final", TEAL)]
        ):
            yy = top + 57 + 43 * l
            txt(46, yy, title, 10.8, c, True)
            ax.plot([215, 875], [yy, yy], lw=0.65, color="#CCD7DD")
            a, b = times[l]
            ax.plot(
                [scale(a), scale(b)], [yy, yy], color=c, lw=8.3, solid_capstyle="butt"
            )
            ax.scatter(
                scale((a + b) / 2),
                yy,
                s=82,
                color=c,
                edgecolor="white",
                linewidth=1.8,
                zorder=4,
            )
            for xx, err in [(1049, abs(a)), (1200, abs(b - stop))]:
                txt(xx, yy, f"{err * 1000:,.0f} ms", 10.8, c, l == 2, "right")
        for x in np.linspace(low, high, 5):
            txt(
                scale(x),
                top + 188,
                f"{x:+.1f}".replace("-", "−"),
                9.2,
                SLATE,
                False,
                "center",
            )
        txt(
            1200,
            top + 188,
            f"Reference duration   {stop:.2f} s",
            10,
            SLATE,
            False,
            "right",
        )
        ax.plot([45, 1200], [top + 213] * 2, color=GRID, lw=1)
    txt(
        45,
        height - 55,
        "Anonymized examples show the median absolute change in mean error per group. The blocked example uses median midpoint separation.",
        10,
        SLATE,
    )
    txt(
        45,
        height - 27,
        "Groups use the original candidates before repair. Edge repair then added one hit and lost one. The final row in each example includes repair.",
        10,
        SLATE,
    )
    fig.savefig(OUT / "timelines.png", dpi=150)
    plt.close(fig)


def contrasts(r):
    pairs = r["fresh"]["effects"]
    fig, ax, txt = page(862)
    txt(45, 38, "MULTIMODAL SEARCH     /     PAIRED COMPARISONS", 10, TEAL, True)
    txt(45, 84, "Which change made a difference?", 22, DARK, True)
    txt(
        45,
        128,
        f"{r['cohort']['queries']} queries    /    {r['cohort']['participants']} participants    /    Dots show the change. Lines span the 95% bootstrap interval.",
        11,
        SLATE,
    )
    rows = [
        ("Final-Query", "Full pipeline", "Compared with previous model"),
        ("Fusion-Query", "Switch candidates", "Before edge repair"),
        ("Final-Fusion", "Repair switched edges", "Compared with selection alone"),
        (
            "Temporal-Shuffle",
            "Use chronological order",
            "Same network with shuffled frames",
        ),
        ("Final-PoolRefined", "Combined vs pooled", "Both repair switched edges"),
        (
            "Final-GeometryRefined",
            "Combined vs timing priors",
            "Both repair switched edges",
        ),
        (
            "Final-UnlimitedCut",
            "Limit switches to 8 s",
            "Compared with unlimited jumps",
        ),
    ]
    for i, (_, label, subtitle) in enumerate(rows):
        y = 238 + 72 * i
        if i == 0:
            ax.add_patch(Rectangle((34, y - 35), 1180, 66, color=LIGHT))
        txt(44, y - 10, label, 11, DARK, True)
        txt(44, y + 13, subtitle, 9.4, SLATE)
    for field, x, label, detail in [
        (
            "center_pp",
            568,
            "Moment accuracy",
            "Percentage points   /   higher is better",
        ),
        ("p95_ms", 1004, "p95 edge error", "Milliseconds   /   lower is better"),
    ]:
        triplets = np.array([pairs[k]["delta"][field] for k, *_ in rows])
        txt(x, 169, label, 12, DARK, True, "center")
        txt(x, 190, detail, 9.8, SLATE, False, "center")
        m = max(1, np.max(np.abs(triplets)))
        unit = 1 if field == "center_pp" else 500
        limit = np.ceil(m / unit) * unit
        scale = 183 / limit
        for tick in [-limit, 0, limit]:
            xx = x + tick * scale
            ax.plot(
                [xx, xx],
                [205, 695],
                lw=1,
                color=SLATE if not tick else GRID,
                ls="--" if not tick else ":",
            )
            lab = (f"{tick:+,.0f}" if tick else "0").replace("-", "−")
            txt(xx, 716, lab, 10, SLATE, False, "center")
        for i, (v, low, high) in enumerate(triplets):
            y = 238 + 72 * i
            improve = (v > 0) if field == "center_pp" else (v < 0)
            c = SLATE if low <= 0 <= high else (TEAL if improve else ROSE)
            ax.plot(
                [x + scale * low, x + scale * high],
                [y + 7] * 2,
                lw=2.2,
                color=c,
                solid_capstyle="round",
            )
            ax.scatter(
                [x + scale * v],
                [y + 7],
                s=64,
                c=c,
                edgecolor="white",
                linewidth=1.1,
                zorder=4,
            )
            label = (f"{v:+.2f}" if field == "center_pp" else f"{v:+,.0f}").replace(
                "-", "−"
            )
            txt(
                x + np.clip(scale * v, -150, 150),
                y - 14,
                label,
                10.4,
                c,
                True,
                "center",
            )
    txt(
        45,
        775,
        "Green indicates a favorable interval that excludes zero. Rust indicates a worse result. Gray intervals include zero.",
        10.8,
        SLATE,
    )
    txt(
        45,
        811,
        "Each comparison uses the same queries and 2,000 paired draws of whole participants. Secondary comparisons are exploratory.",
        10.5,
        SLATE,
    )
    fig.savefig(OUT / "contrasts.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    results = json.loads((OUT / "results.json").read_text())
    scorecard(results)
    timelines(results)
    contrasts(results)
