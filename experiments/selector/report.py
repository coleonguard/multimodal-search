"""Score verified predictions. Repeated studies are separate development replays."""

import csv
import json

import numpy as np

from experiments.bounds import data, regression
from experiments.refine import corpus, score

from . import evidence, inference, reserve
from .reserve import OUT


def references(panel, e):
    if panel == "replay":
        with np.load(data.OUT / "char0.npz") as f:
            np.testing.assert_array_equal(f["who"], e.who)
            return f["y"]
    if panel == "previous":
        _, rows = corpus.cohort()
        np.testing.assert_array_equal([r[1] for r in rows], e.who)
        return np.array([r[3:] for r in rows])
    chosen = np.load(OUT / "accepted.npy")
    _, candidates = reserve.reserve()
    index = {r[3]: r for r in candidates}
    rows = [index[j] for j in chosen]
    np.testing.assert_array_equal([r[1] for r in rows], e.who)
    source = corpus.asset("raw_test.txt", False).read_text().splitlines()
    y = []
    for v, _, _, j in rows:
        name, start, stop = source[j].split("##")[0].split()
        if name != v:
            raise ValueError("Reference order mismatch")
        y.append((float(start), float(stop)))
    return np.array(y)


def routing(first, backup, switch, eligible):
    both = first & backup
    only_first = first & ~backup
    only_alt = ~first & backup
    neither = ~(first | backup)
    wins = only_alt & switch
    losses = only_first & switch
    diff = first ^ backup
    if np.any(switch & ~eligible):
        raise ValueError("Switch exceeded the movement limit")
    return {
        "both": int(both.sum()),
        "neither": int(neither.sum()),
        "query_only": int(only_first.sum()),
        "five_only": int(only_alt.sum()),
        "switched": int(switch.sum()),
        "won": int(wins.sum()),
        "lost": int(losses.sum()),
        "switch_both_hit": int((both & switch).sum()),
        "switch_neither_hit": int((neither & switch).sum()),
        "opportunities_within_limit": int((only_alt & eligible).sum()),
        "eligible": int(eligible.sum()),
        "either_pct": round(float(100 * (first | backup).mean()), 2),
        "decisive": int(diff.sum()),
        "correct_when_decisive": int(((backup == switch) & diff).sum()),
    }


def consumption(e, eligible, pred):
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")

    def tokens(pairs):
        counts = []
        for record in pairs:
            times = np.rint(1000 * record).astype(int).tolist()
            counts.append(
                len(enc.encode_ordinary(json.dumps(times, separators=(",", ":"))))
            )
        return round(float(np.mean(counts)), 2)

    extra = e.reads * eligible
    return {
        "distinct_vectors_all_pairs": round(float(e.reads.mean()), 2),
        "distinct_vectors_after_limit": round(float(extra.mean()), 2),
        "p95_vectors_after_limit": float(np.percentile(extra, 95)),
        "encoder": "o200k_base",
        "two_candidates_tokens": tokens(e.pairs),
        "one_query_tokens": tokens(e.pairs[:, :1]),
        "one_final_tokens": tokens(pred["Final"][:, None]),
    }


def evaluate(panel, plan):
    e = evidence.load(panel)
    y = references(panel, e)
    with (
        np.load(OUT / f"pred_{panel}.npz") as f,
        np.load(OUT / f"meta_{panel}.npz") as m,
    ):
        preds, switch, eligible = dict(f), m["switch"], m["eligible"]
    sel = plan["selected"]
    np.testing.assert_array_equal(
        preds[sel], np.where(switch[:, None], preds["Five"], preds["Query"])
    )
    s = {k: regression.scores(y, p) for k, p in preds.items()}
    supported = (y[:, 0] >= 0) & (y[:, 1] <= e.duration)
    inside = (y[:, 0] >= 1) & (y[:, 1] <= e.duration - 1)
    tests = [("Query", "Final")]
    if panel == "fresh":
        tests.extend(
            [
                ("Query", sel),
                (sel, "Final"),
                ("Shuffle", "Temporal"),
                ("PoolRefined", "Final"),
                ("UnlimitedCut", "Final"),
                ("GeometryRefined", "Final"),
            ]
        )
    out = {
        "participants": len(set(e.who)),
        "queries": len(y),
        "routing": routing(
            s["Query"][:, 0].astype(bool),
            s["Five"][:, 0].astype(bool),
            switch,
            eligible,
        ),
        "consumption": consumption(e, eligible, preds),
        "all": {k: regression.metric(x) for k, x in s.items()},
        "supported": {k: regression.metric(x[supported]) for k, x in s.items()},
        "interior": {k: regression.metric(x[inside]) for k, x in s.items()},
        "shared": {k: score.error_breakdown(s[k]) for k in ["Query", sel, "Final"]},
        "effects": {b + "-" + a: score.paired(s[a], s[b], e.who) for a, b in tests},
    }
    if panel == "fresh":
        out["tolerance_pct"] = {
            k: [
                round(float(100 * (x[:, 3:5].max(1) <= ms).mean()), 3)
                for ms in range(0, 10001, 100)
            ]
            for k, x in s.items()
            if k in ("Query", "Five", sel, "Final")
        }
        err = s["Final"][:, 3:5] - s[sel][:, 3:5]
        out["edge_changes"] = {
            "closer": int((err < -1e-6).sum()),
            "farther": int((err > 1e-6).sum()),
            "unchanged": int((np.abs(err) <= 1e-6).sum()),
        }
    return out


def main():
    plan = inference.load_lock()["calibration"]
    hashes = json.loads((OUT / "predictions.json").read_text())
    if any(data.digest(OUT / k) != v for k, v in hashes.items()):
        raise ValueError("The frozen prediction set changed")
    out = {
        "cohort": json.loads((OUT / "cohort.json").read_text()),
        "prediction_hashes": hashes,
        "selected": plan["selected"],
        "cap_s": plan["cap_s"],
        "repair": plan["repair"],
    }
    for panel in inference.PANELS:
        result = evaluate(panel, plan)
        out[panel] = result
        print(panel, result["routing"], flush=True)
        for name in ("Query", "Five", plan["selected"], "Final"):
            print(name, json.dumps(result["all"][name]), flush=True)
    data.write(OUT / "results.json", out)
    rows = [
        {"panel": p, "subset": subset, "method": k, **stats}
        for p in inference.PANELS
        for subset in ("all", "supported", "interior")
        for k, stats in out[p][subset].items()
    ]
    with (OUT / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
