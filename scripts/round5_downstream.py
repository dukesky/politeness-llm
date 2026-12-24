#!/usr/bin/env python3
"""Round 5, post hoc (not registered): what an adjusted judge buys downstream.

The registered comparison (round5_adjust.py) scores a lever by the size of the relevant set.  This
script carries the chosen setting into the downstream experiment of batch 5: NDCG@10 of the thirteen
DL21 systems under a judge's labels against NDCG@10 under the NIST labels, on condensed lists, with
the functions of batch5_downstream.py.

For every DL21 unit of round 5 and every split of round5_adjust.py (queries cut in two halves, the
same seed), a setting is chosen on 200 labelled pairs of one half and the systems are scored on the
queries of the other half under five kinds of labels:

  neutral          the neutral wrappers' grade (mean over wrappers and runs, rounded half up)
  wrapper families one wrapper chosen for the need `align` (as in round5_adjust.py), its grades
  recut            the three grade boundaries placed anew on a continuous score of the neutral prompt
                   (the expected grade of one call, or the mean grade of the neutral calls), each
                   boundary chosen so that as many labelled pairs lie at or above it as the assessors
                   put at or above that grade

Reported per unit, medians with 5-95% ranges over the splits: the mean over systems of NDCG@10(judge)
- NDCG@10(NIST) (the inflation), the share of the neutral judge's inflation that is removed, the mean
absolute error per system, and Kendall tau-b of the system ranking against the NIST ranking.

    python scripts/round5_downstream.py run --data-dir $DATA_DIR [--json OUT] [--reps 500]
    python scripts/round5_downstream.py selftest
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import round5_adjust as adj  # noqa: E402
import batch5_downstream as b5  # noqa: E402

DATASET, N_LABELS, K = "dl21", 200, 10
E1, M6 = "cut E1 (expected grade, one call)", "cut M6 (mean of the neutral calls)"
FAMILIES = ("placebo", "tone", "short", "instructions")


def half_up(x: np.ndarray) -> np.ndarray:
    return np.floor(np.asarray(x, dtype=float) + 0.5).astype(int)


def units_with_frames(data_dir: Path, qrels: dict) -> list:
    """The round-5 units of DL21, each with the tidy records it was built from."""
    orig = adj.make_unit

    def capture(label, df, note=""):
        u = orig(label, df, note)
        if u:
            u["frame"] = df
        return u

    adj.make_unit = capture
    try:
        units, _ = adj.units_r5(data_dir, qrels)
    finally:
        adj.make_unit = orig
    return [u for u in units if f" | {DATASET} | " in u["label"] and f", {adj.ASIDE} " not in u["label"]]


def grades_by_wrapper(u: dict) -> tuple:
    """(neutral grade per pair, {prompt_id: grade per pair}) in the order of the unit's pairs."""
    df = u["frame"]
    df = df[df.grade.notna()].assign(pair=lambda d: d.qid.astype(str) + "\t" + d.docid.astype(str))
    key = pd.Index(u["key"])
    neutral = half_up(df[df.level == 3].groupby("pair").grade.mean().reindex(key).to_numpy())
    per = {p: half_up(g.groupby("pair").grade.mean().reindex(key).to_numpy()) for p, g in df.groupby("prompt_id")}
    return neutral, per


def recut(score: np.ndarray, cal: np.ndarray, human: np.ndarray) -> np.ndarray:
    """Grades 0-3 from a continuous score: boundary g is the cut that leaves as many labelled pairs at or
    above it as the assessors put at grade g or more; a pair's grade is the number of boundaries it passes."""
    t = [adj.pick_cut(score[cal], (human[cal] >= g).astype(float), "align", g - 0.5) for g in (1, 2, 3)]
    t = np.maximum.accumulate(np.array(t))                    # boundaries in order
    return (score[:, None] >= t[None, :]).sum(1)


class Scorer:
    """NDCG@10 of every system on every query of a unit under a vector of grades (one per pair)."""

    def __init__(self, u: dict, runs: dict):
        self.qid = u["qid"]
        self.doc = np.array([k.split("\t")[1] for k in u["key"]])
        self.queries = sorted(set(self.qid))
        self.idx = {q: np.flatnonzero(self.qid == q) for q in self.queries}
        self.tags = list(runs)
        # the condensed ranking of each system for each query, as positions into the unit's pairs
        self.rank = {}
        for tag in self.tags:
            for q in self.queries:
                pos = {self.doc[i]: i for i in self.idx[q]}
                self.rank[(tag, q)] = [pos[d] for d in runs[tag].get(q, []) if d in pos][:K]

    def table(self, grades: np.ndarray, queries=None) -> np.ndarray:
        """systems x queries"""
        queries = self.queries if queries is None else queries
        out = np.zeros((len(self.tags), len(queries)))
        for qi, q in enumerate(queries):
            idcg = b5.dcg(sorted(grades[self.idx[q]].tolist(), reverse=True)[:K])
            if idcg <= 0:
                continue
            for si, tag in enumerate(self.tags):
                out[si, qi] = b5.dcg([grades[i] for i in self.rank[(tag, q)]]) / idcg
        return out


def summary(nd: np.ndarray, hm: np.ndarray) -> tuple:
    """(inflation, mean absolute error per system, tau-b) from systems x queries tables."""
    s, h = nd.mean(1), hm.mean(1)
    return float((s - h).mean()), float(np.abs(s - h).mean()), float(b5.kendall_tau_b(s, h))


def run_unit(u: dict, runs: dict, reps: int) -> dict:
    sc = Scorer(u, runs)
    human, pos, qid = u["human"], u["pos"], u["qid"]
    neutral, per = grades_by_wrapper(u)
    qpos = {q: i for i, q in enumerate(sc.queries)}
    H = sc.table(human)
    static = {"neutral": sc.table(neutral), **{p: sc.table(g) for p, g in per.items()}}
    conds = ["neutral"] + [f for f in FAMILIES if f in u["knobs"]] + [f"recut {k}" for k in (E1, M6) if k in u["knobs"]]
    acc = {c: [] for c in conds}
    for pool, ev in adj.splits(qid, reps, adj.SEED):
        cal = pool[:N_LABELS]
        if pos[cal].sum() <= 0 or pos[ev].sum() <= 0:
            continue
        evq = sorted(set(qid[ev]))
        cols = [qpos[q] for q in evq]
        hm = H[:, cols]
        for c in conds:
            if c == "neutral":
                nd = static["neutral"][:, cols]
            elif c in FAMILIES:
                kb = u["knobs"][c]
                j = adj.pick_setting(kb["R"][:, cal], pos[cal], "align")
                nd = static[kb["ids"][j]][:, cols]
            else:
                g = recut(u["knobs"][c[len("recut "):]]["score"], cal, human)
                nd = sc.table(g, evq)
            acc[c].append(summary(nd, hm))
    out = {"unit": u["label"], "pairs": u["pairs"], "queries": len(sc.queries), "systems": len(sc.tags), "rows": []}
    base = np.array(acc["neutral"])
    full = {"neutral": summary(static["neutral"], H)}
    for c in conds:
        a = np.array(acc[c])
        q = lambda x: [float(np.quantile(x, p)) for p in (0.5, 0.05, 0.95)]
        removed = 1 - np.abs(a[:, 0]) / np.abs(base[:, 0])
        out["rows"].append({"labels": c, "splits": len(a), "inflation": q(a[:, 0]), "removed": q(removed), "abs_error": q(a[:, 1]), "tau": q(a[:, 2]),
                            "smaller_error": float((a[:, 1] < base[:, 1] - 1e-12).mean()), "tau_higher": float((a[:, 2] > base[:, 2] + 1e-12).mean()),
                            "tau_lower": float((a[:, 2] < base[:, 2] - 1e-12).mean())})
    out["all_queries_neutral"] = {"inflation": full["neutral"][0], "abs_error": full["neutral"][1], "tau": full["neutral"][2]}
    return out


def report(r: dict) -> None:
    a = r["all_queries_neutral"]
    print(f"\n== {r['unit']}  pairs {r['pairs']}, queries {r['queries']}, systems {r['systems']}; neutral labels on all queries: inflation {a['inflation']:+.3f}, tau {a['tau']:.2f}")
    print(f"   setting chosen on {N_LABELS} labelled pairs, systems scored on the other half of the queries (median [5%, 95%])")
    for x in r["rows"]:
        print(f"     {x['labels']:<46} inflation {x['inflation'][0]:+.3f} [{x['inflation'][1]:+.3f}, {x['inflation'][2]:+.3f}]  removed {x['removed'][0]:+.2f} [{x['removed'][1]:+.2f}, {x['removed'][2]:+.2f}]"
              f"  |error| per system {x['abs_error'][0]:.3f}  smaller than neutral in {x['smaller_error']:.2f} of the splits"
              f"  tau {x['tau'][0]:.2f} [{x['tau'][1]:.2f}, {x['tau'][2]:.2f}]  higher in {x['tau_higher']:.2f}, lower in {x['tau_lower']:.2f}")


def cmd_run(args) -> None:
    if not adj.registered(adj.R5_HEADING):
        sys.exit(f"STOP: '{adj.R5_HEADING}' is not in paper/PREDICTIONS.md.")
    data_dir = Path(args.data_dir)
    qrels = dict(x.split("=", 1) for x in args.qrels_file)
    runs = b5.load_runs(data_dir / "runs" / DATASET)
    print(f"ROUND 5, POST HOC (not registered): NDCG@10 of {len(runs)} DL21 systems under adjusted labels, against the NIST labels")
    res = []
    for u in units_with_frames(data_dir, qrels):
        r = run_unit(u, runs, args.reps)
        report(r)
        res.append(r)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        print("wrote", args.json)


def cmd_selftest(args) -> None:
    rng = np.random.default_rng(3)
    n_q, per_q = 40, 30
    qid = np.repeat([f"q{i}" for i in range(n_q)], per_q)
    doc = np.array([f"d{i}" for i in range(n_q * per_q)])
    latent = rng.normal(size=n_q * per_q)
    human = np.digitize(latent + rng.normal(scale=0.6, size=latent.size), [0.2, 0.9, 1.6])
    score = latent + rng.normal(scale=0.6, size=latent.size) + 0.5          # a lenient judge on a continuous scale
    lenient = np.digitize(score, [0.2, 0.9, 1.6])
    u = {"qid": qid, "key": np.array([f"{q}\t{d}" for q, d in zip(qid, doc)]), "human": human}
    runs = {f"s{k}": {q: list(rng.permutation(doc[qid == q])[:20]) if k else list(doc[qid == q][np.argsort(-latent[qid == q])][:20]) for q in sorted(set(qid))} for k in range(6)}
    sc = Scorer(u, runs)
    ok = True

    def check(c, msg):
        nonlocal ok
        ok &= bool(c)
        print(("ok   " if c else "FAIL ") + msg)

    H = sc.table(human)
    check(np.allclose(sc.table(human * 1), H), "the same grades give the same table")
    labels_q = {d: int(g) for d, g in zip(doc[qid == "q0"], human[qid == "q0"])}
    check(abs(H[0, 0] - b5.ndcg_at_k(runs["s0"]["q0"], labels_q, K)) < 1e-12, "one cell equals batch5_downstream.ndcg_at_k")
    raw = summary(sc.table(lenient), H)
    cal = rng.permutation(len(qid))[:400]
    g = recut(score, cal, human)
    adj_ = summary(sc.table(g), H)
    check(abs((g >= 2).mean() - (human >= 2).mean()) < 0.05 and abs((lenient >= 2).mean() - (human >= 2).mean()) > 0.1, "the recut puts the grade shares back near the assessors'")
    check(abs(adj_[0]) < abs(raw[0]), f"and removes inflation: {raw[0]:+.3f} -> {adj_[0]:+.3f}")
    check(set(np.unique(g)) <= {0, 1, 2, 3}, "recut grades stay in 0-3")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data-dir", required=True)
    r.add_argument("--qrels-file", action="append", default=[])
    r.add_argument("--json")
    r.add_argument("--reps", type=int, default=adj.REPS)
    r.set_defaults(func=cmd_run)
    s = sub.add_parser("selftest")
    s.set_defaults(func=cmd_selftest)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
