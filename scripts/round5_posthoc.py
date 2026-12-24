#!/usr/bin/env python3
"""Post hoc readings of the adjustment comparison of round 5 (scripts/round5_adjust.py).

Written after round 5 was opened.  Nothing here is a registered prediction and nothing here
changes one.  The protocol is the registered one (queries cut in two halves, the setting of a
knob chosen on labelled pairs of one half and scored on the other half, 500 splits, the same
seed), so the n = 200 rows reproduce the registered output.

    [L] ladder   Where the spread of the held-out distance comes from.  The setting of a knob is
                 chosen with more and more information and always scored on the same held-out
                 halves:  on all pairs of the unit (a fixed setting: what is left is the sampling
                 of the queries of the scored half);  on every pair of the other half (adds the
                 sampling of the queries the setting is chosen on);  on n labelled pairs of that
                 half (adds the number of labels).
    [P] paired   Two knobs on the same splits: the distance of one minus the distance of the
                 other, split by split, for n = 200, 100, 50.  The 5-95% range is over the random
                 halves; the halves overlap from split to split, so it describes how much the
                 comparison varies with the queries drawn, it is not a confidence interval.
                 Reading: "no clear difference" when that range contains zero.
    [N] needs    How far the neutral judge is from each need on all pairs of a unit.
    [R] roc      The operating point of every wrapper (relevant = grade 2 or more) against the
                 curve traced by cutting the neutral judge's score, and how far it lies off it.
    [C] cuts     The same at each of the three cuts of the four-grade answer (grade >= 1, 2, 3;
                 the human side stays at grade 2 or more).  A four-grade answer has three operating
                 points, and the AUC of that answer (ties one half) is the area under the polygon
                 through them.  So a change of that AUC against neutral splits into two parts:
                 "slide" = what the same three false-positive rates would give ON the neutral
                 curve (the points moved along the curve, bunched or spread), and "off" = the rest
                 (the points left the curve: the judge separates relevant from non-relevant pairs
                 less well, or better).
    [S] settings The relevant-set ratio of every setting of every knob on all pairs of a unit
                 (what round5_adjust reports as the reach, setting by setting).
    [K] calibration  A two-parameter calibration of the expected grade, P(relevant) = logistic(a s + b),
                 fitted on the same labelled pairs as the cut, under the same splits and needs.  Two
                 uses: "at 0.5" marks a pair relevant when its calibrated probability is at least one
                 half (the rule that minimises the error rate; it does not look at the need), and
                 "by the need" picks the cut on the pairs to be scored from their calibrated
                 probabilities (as many pairs as the probabilities add up to; the strictest cut
                 whose expected recall reaches 0.90; the loosest cut whose expected precision holds
                 0.80), which needs their scores but no label of theirs.  Picking the cut on the
                 LABELLED pairs after calibrating is not a third use: a monotone calibration leaves
                 the order of the labelled pairs as it was, so it picks the cut of knob E1.

    python scripts/round5_posthoc.py run --data-dir $DATA_DIR [--json OUT] [--reps 500] [--sections LP]
    python scripts/round5_posthoc.py selftest
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import round5_adjust as adj  # noqa: E402

E1, E6, M6, G = adj.E1, "cut E6 (expected grade, neutral calls)", "cut M6 (mean of the neutral calls)", "cut G (one call, four grades)"
LADDER_N = (800, 400, 200, 100, 50)
LADDER_KNOBS = ("none", "placebo", "tone", "instructions", "short", "any wrapper", G, M6, E1)
PAIRS = (("tone", E1), ("placebo", E1), ("placebo", "tone"), ("none", E1), ("none", "tone"), ("tone", M6), ("instructions", M6))
Q = (0.5, 0.05, 0.95)


def q3(x) -> list:
    return [float(np.nanquantile(x, p)) for p in Q]


# ───────────────────────────── one split ─────────────────────────────

def choose(kb: dict, cal: np.ndarray, pos: np.ndarray, need: str):
    """The setting of a knob chosen on the pairs `cal` (as round5_adjust.run_unit does)."""
    if kb["kind"] == "set":
        return adj.pick_setting(kb["R"][:, cal], pos[cal], need)
    return adj.pick_cut(kb["score"][cal], pos[cal], need, kb["default"])


def decide(kb: dict, setting, ev: np.ndarray) -> np.ndarray:
    return kb["R"][setting, ev] if kb["kind"] == "set" else (kb["score"][ev] >= setting).astype(float)


def miss_of(need: str, ratio: float, rec: float, prec: float) -> float:
    if need in ("align", "same"):
        return abs(ratio - 1)
    if need == "recall":
        return max(0.0, adj.TARGET_RECALL - rec)
    return max(0.0, adj.TARGET_PRECISION - (0.0 if np.isnan(prec) else prec))


def per_split(u: dict, need: str, n, sp: list, pos=None, knobs=None) -> dict:
    """knob -> array (splits x 3) of ratio, recall, precision on the held-out half.  n: a number of
    labelled pairs of the other half, "half" (all its pairs) or "all" (all pairs of the unit)."""
    pos = u["pos"] if pos is None else pos
    names = [k for k in (knobs or u["knobs"]) if k in u["knobs"]]
    out = {k: [] for k in names}
    everything = np.arange(len(pos))
    for pool, ev in sp:
        cal = everything if n == "all" else pool if n == "half" else pool[:n]
        if pos[cal].sum() <= 0 or pos[ev].sum() <= 0:
            continue
        for k in names:
            kb = u["knobs"][k]
            r, rec, prec = adj.confusion(decide(kb, choose(kb, cal, pos, need), ev), pos[ev])
            out[k].append((float(r), float(rec), float(prec)))
    return {k: np.array(v) for k, v in out.items()}


def misses(a: np.ndarray, need: str) -> np.ndarray:
    return np.array([miss_of(need, *row) for row in a])


# ───────────────────────────── [L] ladder ─────────────────────────────

def ladder(u: dict, need: str = "align", reps: int = adj.REPS, pos=None) -> dict:
    pos = u["pos"] if pos is None else pos
    sp = adj.splits(u["qid"], reps, adj.SEED)
    small = min(len(pool) for pool, _ in sp)
    steps = ["all", "half"] + [n for n in LADDER_N if n < small]
    out = {"unit": u["label"], "need": need, "pairs": int(u["pairs"]), "queries": int(u["queries"]), "rate": float(pos.mean()), "smallest_half": int(small),
           "scored_positives": q3([pos[ev].sum() for _, ev in sp]), "scored_queries": q3([len(set(u["qid"][ev])) for _, ev in sp]), "steps": {}}
    for n in steps:
        res = per_split(u, need, n, sp, pos, LADDER_KNOBS)
        base = misses(res["none"], need)                 # doing nothing, on the splits this step kept (a split whose labelled pairs hold no positive is left out, as in round5_adjust)
        row = {}
        for k, a in res.items():
            m = misses(a, need)
            row[k] = {"miss": q3(m), "ratio_sd": float(np.std(a[:, 0], ddof=1)), "worse_than_neutral": float((m > base + 1e-12).mean()), "closer_than_neutral": float((m < base - 1e-12).mean())}
        cal_pos = [float(pos[np.arange(len(pos)) if n == "all" else pool if n == "half" else pool[:n]].sum()) for pool, _ in sp]
        out["steps"][str(n)] = {"labelled_positives": float(np.median(cal_pos)), "splits": int(len(base)), "knobs": row}
    return out


def print_ladder(L: dict) -> None:
    print(f"\n== {L['unit']}  need {L['need']}  pairs {L['pairs']}, queries {L['queries']}, target rate {L['rate']:.3f}; scored half: {L['scored_queries'][0]:.0f} queries, "
          f"{L['scored_positives'][0]:.0f} positives [{L['scored_positives'][1]:.0f}, {L['scored_positives'][2]:.0f}]")
    knobs = [k for k in LADDER_KNOBS if k in next(iter(L["steps"].values()))["knobs"]]
    print("   chosen on".ljust(22) + "positives".rjust(10) + "".join(short_knob(k).rjust(21) for k in knobs))
    for n, st in L["steps"].items():
        label = {"all": "all pairs (fixed)", "half": "the other half"}.get(n, f"{n} labelled pairs")
        print(f"   {label:<19}{st['labelled_positives']:>10.0f}" + "".join(f"{st['knobs'][k]['miss'][0]:>8.3f} [{st['knobs'][k]['miss'][1]:.2f},{st['knobs'][k]['miss'][2]:.2f}]" for k in knobs))
    for k in knobs:
        if k in ("none", "placebo"):
            continue
        s = L["steps"]
        fixed, half = s["all"]["knobs"][k]["miss"][0], s["half"]["knobs"][k]["miss"][0]
        at = {n: s[n]["knobs"][k]["miss"][0] for n in ("200", "50") if n in s}
        print(f"   {short_knob(k):<12} fixed setting {fixed:.3f}; + queries of the choosing half {half - fixed:+.3f}; + 200 labels instead of the half {at.get('200', np.nan) - half:+.3f}; "
              f"+ 50 instead of 200 {at.get('50', np.nan) - at.get('200', np.nan):+.3f}; worse than doing nothing at 200: {s['200']['knobs'][k]['worse_than_neutral']:.2f}" if "200" in s else "")


def short_knob(k: str) -> str:
    return k.split(" (")[0]


# ───────────────────────────── [P] paired ─────────────────────────────

def paired(u: dict, need: str, reps: int = adj.REPS, pos=None, n_labels=adj.N_LABELS) -> list:
    pos = u["pos"] if pos is None else pos
    sp = adj.splits(u["qid"], reps, adj.SEED)
    rows = []
    for n in n_labels:
        res = per_split(u, need, n, sp, pos)
        m = {k: misses(a, need) for k, a in res.items()}
        for a, b in PAIRS:
            if a not in m or b not in m:
                continue
            d = m[a] - m[b]                                                # positive: b is closer to the need
            lo, hi = float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))
            rows.append({"unit": u["label"], "need": need, "n": n, "a": a, "b": b, "miss_a": q3(m[a]), "miss_b": q3(m[b]), "diff": q3(d),
                         "b_closer": float((d > 1e-12).mean()), "a_closer": float((d < -1e-12).mean()),
                         "reading": verdict(lo, hi, a, b)})
    return rows


def verdict(lo: float, hi: float, a: str, b: str) -> str:
    return f"{short_knob(b)} closer" if lo > 0 else f"{short_knob(a)} closer" if hi < 0 else "no clear difference"


def print_paired(rows: list) -> None:
    for (unit, need) in dict.fromkeys((r["unit"], r["need"]) for r in rows):
        print(f"\n== {unit}  need {need}: distance of a minus distance of b on the same splits (median [5%, 95%]); positive = b closer")
        for r in rows:
            if (r["unit"], r["need"]) == (unit, need):
                print(f"   n={r['n']:<3} {short_knob(r['a']):>12} {r['miss_a'][0]:.3f} [{r['miss_a'][1]:.3f}, {r['miss_a'][2]:.3f}]  vs {short_knob(r['b']):<8} {r['miss_b'][0]:.3f} [{r['miss_b'][1]:.3f}, {r['miss_b'][2]:.3f}]"
                      f"   diff {r['diff'][0]:+.3f} [{r['diff'][1]:+.3f}, {r['diff'][2]:+.3f}]  b closer in {r['b_closer']:.2f}, a closer in {r['a_closer']:.2f}  -> {r['reading']}")


# ───────────────────────────── [N] needs ─────────────────────────────

def needs(u: dict, pos=None) -> dict:
    pos = u["pos"] if pos is None else pos
    r, rec, prec = adj.confusion(u["knobs"]["none"]["R"], pos)
    return {"unit": u["label"], "pairs": int(u["pairs"]), "queries": int(u["queries"]), "rate": float(pos.mean()), "ratio": float(r[0]), "recall": float(rec[0]), "precision": float(prec[0]),
            "auc_neutral": float(u["auc_neutral"])}


# ───────────────────────────── [R] operating points ─────────────────────────────

def curve(s: np.ndarray, pos: np.ndarray) -> tuple:
    """ROC points (false-positive rate, true-positive rate) of every cut of the score, from (0, 0) to (1, 1)."""
    cuts = np.unique(s)[::-1]
    fpr = np.array([0.0] + [float(((s >= t) * (1 - pos)).sum() / (1 - pos).sum()) for t in cuts])
    tpr = np.array([0.0] + [float(((s >= t) * pos).sum() / pos.sum()) for t in cuts])
    return fpr, tpr


GAP = 0.03          # a point is read against the curve only where the curve has a vertex within this distance (in false-positive rate)


def segment(fpr: np.ndarray, x: float, tpr=None) -> float:
    """Distance (in false-positive rate) from the point to the nearest vertex of the curve it is
    read against.  Between two vertices the straight piece lies below a concave curve, the more so
    the farther from both, so a point there looks better than it is; beyond GAP `off` is not to be
    read.  A piece that starts at a true-positive rate of one is flat, the curve is known there:
    distance zero."""
    i = int(np.clip(np.searchsorted(fpr, x), 1, len(fpr) - 1))
    if tpr is not None and tpr[i - 1] >= 1 - 1e-9:
        return 0.0
    return float(min(x - fpr[i - 1], fpr[i] - x))


def operating_points(u: dict) -> dict:
    """The wrappers' operating points at the usual cut (grade 2 or more) and the neutral curve they
    are set against: the expected grade of one neutral call when the unit has it, else the mean
    grade of the neutral calls.  `off` = true-positive rate of the point minus that of the curve at
    the same false-positive rate (negative: below the curve)."""
    pos = (u["pos"] >= 0.5).astype(float)
    name = E1 if E1 in u["knobs"] else M6
    fpr, tpr = curve(u["knobs"][name]["score"], pos)
    w = widest(u)
    pts = []
    for pid, R in zip(w["ids"], w["R"]):
        x, y = float((R * (1 - pos)).sum() / (1 - pos).sum()), float((R * pos).sum() / pos.sum())
        pts.append({"id": pid, "cond": pid.split("_")[0], "fpr": x, "tpr": y, "off": y - float(np.interp(x, fpr, tpr)), "segment": segment(fpr, x, tpr)})
    keep = np.unique(np.round(np.linspace(0, len(fpr) - 1, 300)).astype(int))
    by = {}
    for p in pts:
        by.setdefault(p["cond"], []).append(p["off"])
    seg = {}
    for p in pts:
        seg.setdefault(p["cond"], []).append(p["segment"])
    return {"unit": u["label"], "curve": short_knob(name), "vertices": int(len(fpr)), "fpr": [round(float(v), 5) for v in fpr[keep]], "tpr": [round(float(v), 5) for v in tpr[keep]], "points": pts,
            "off_by_condition": {c: float(np.mean(v)) for c, v in by.items()}, "readable": {c: bool(max(v) <= GAP) for c, v in seg.items()}}


# ───────────────────────────── [C] the three cuts ─────────────────────────────

def polygon_area(x, y) -> float:
    o = np.argsort(x)
    xs, ys = np.concatenate([[0.0], np.asarray(x)[o], [1.0]]), np.concatenate([[0.0], np.asarray(y)[o], [1.0]])
    return float(np.sum((xs[1:] - xs[:-1]) * (ys[1:] + ys[:-1]) / 2))


def three_cuts(u: dict, R_by_cut: dict) -> dict:
    """R_by_cut: cut -> (ids, settings x pairs relevant rate at "grade >= cut").  Per wrapper: its three
    operating points, the area under the polygon through them, and the area the same false-positive
    rates give on the neutral curve.  Per condition, against the neutral wrappers: the change of the
    area, the part due to sliding along the curve and the part due to leaving it."""
    pos = (u["pos"] >= 0.5).astype(float)
    name = E1 if E1 in u["knobs"] else M6
    fpr, tpr = curve(u["knobs"][name]["score"], pos)
    ids = R_by_cut[2][0]
    per = {}
    for i, pid in enumerate(ids):
        pts = []
        for c in (1, 2, 3):
            R = R_by_cut[c][1][i]
            x, y = float((R * (1 - pos)).sum() / (1 - pos).sum()), float((R * pos).sum() / pos.sum())
            pts.append((x, y, y - float(np.interp(x, fpr, tpr)), segment(fpr, x, tpr)))
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        per[pid] = {"cond": pid.split("_")[0], "points": [{"cut": c, "fpr": p[0], "tpr": p[1], "off": p[2], "segment": p[3]} for c, p in zip((1, 2, 3), pts)],
                    "area": polygon_area(xs, ys), "area_on_curve": polygon_area(xs, [float(np.interp(x, fpr, tpr)) for x in xs])}
    conds = {}
    for v in per.values():
        conds.setdefault(v["cond"], []).append(v)
    ref_a, ref_c = np.mean([v["area"] for v in conds["L3"]]), np.mean([v["area_on_curve"] for v in conds["L3"]])
    out = {}
    for c, vs in conds.items():
        a, oc = float(np.mean([v["area"] for v in vs])), float(np.mean([v["area_on_curve"] for v in vs]))
        out[c] = {"area": a, "d_area": a - float(ref_a), "slide": oc - float(ref_c), "off": (a - float(ref_a)) - (oc - float(ref_c)),
                  "off_at_cut": [float(np.mean([v["points"][k]["off"] for v in vs])) for k in range(3)],
                  "readable_at_cut": [bool(max(v["points"][k]["segment"] for v in vs) <= GAP) for k in range(3)],
                  "fpr": [float(np.mean([v["points"][k]["fpr"] for v in vs])) for k in range(3)], "tpr": [float(np.mean([v["points"][k]["tpr"] for v in vs])) for k in range(3)]}
    return {"unit": u["label"], "curve": short_knob(name), "area_under_curve": polygon_area(fpr, tpr), "wrappers": per, "conditions": out}


def widest(u: dict) -> dict:
    return max((kb for kb in u["knobs"].values() if kb["kind"] == "set"), key=lambda kb: len(kb["ids"]))


def units_at_cut(data_dir: Path, qrels: dict, cut: int) -> dict:
    """label -> (ids, R) with the judge's answer cut at `cut` instead of 2 (the units are rebuilt with that cut)."""
    keep = adj.REL
    try:
        adj.REL = cut
        us, _ = adj.units_r5(data_dir, qrels)
    finally:
        adj.REL = keep
    return {u["label"]: (list(widest(u)["ids"]), widest(u)["R"]) for u in us}


# ───────────────────────────── [K] calibration ─────────────────────────────

C50, CNEED = "calibrated, at 0.5", "calibrated, by the need"


def fit_logistic(s: np.ndarray, y: np.ndarray, ridge: float = 1e-4, iters: int = 60) -> tuple:
    """(a, b) of P(y = 1) = 1 / (1 + exp(-(a s + b))) by Newton steps; y may be a rate in [0, 1].
    The small ridge on the slope keeps the fit finite when the labelled pairs are separable."""
    m, sd = float(np.mean(s)), float(np.std(s)) or 1.0
    z = (s - m) / sd
    X = np.column_stack([z, np.ones_like(z)])
    w = np.zeros(2)
    R = np.diag([ridge * len(s), 0.0])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + R @ w
        H = X.T @ (X * (p * (1 - p))[:, None]) + R + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g)
        w = w - step
        if np.max(np.abs(step)) < 1e-9:
            break
    return float(w[0] / sd), float(w[1] - w[0] * m / sd)


def cut_from_probabilities(s: np.ndarray, p: np.ndarray, need: str) -> float:
    """The cut on the pairs to be scored, chosen from their calibrated probabilities alone."""
    o = np.argsort(-s, kind="stable")
    ss, pp = s[o], p[o]
    n = len(ss)
    k = np.array([0] + [i for i in range(1, n) if ss[i - 1] > ss[i]] + [n])
    cuts = np.array([np.inf] + [(ss[i - 1] + ss[i]) / 2 for i in k[1:-1]] + [-np.inf])
    cum = np.concatenate([[0.0], np.cumsum(pp)])[k]
    total = pp.sum()
    if need in ("align", "same"):
        return float(cuts[int(np.argmin(np.abs(k - total)))])
    if need == "recall":
        return float(cuts[np.flatnonzero(cum / total >= adj.TARGET_RECALL - 1e-12)[0]])
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(k > 0, cum / np.maximum(k, 1), -1.0)
    ok = np.flatnonzero(prec >= adj.TARGET_PRECISION)
    return float(cuts[ok[-1]]) if len(ok) else float(cuts[1] if n else np.inf)


def calibration(u: dict, need: str, reps: int = adj.REPS, pos=None, n_labels=adj.N_LABELS) -> list:
    """Rows as in `paired`, for the two uses of the calibration against the cut on the expected grade (E1)."""
    pos = u["pos"] if pos is None else pos
    sp = adj.splits(u["qid"], reps, adj.SEED)
    s = u["knobs"][E1]["score"]
    rows = []
    for n in n_labels:
        acc = {k: [] for k in ("none", "tone", E1, C50, CNEED)}
        slope = []
        for pool, ev in sp:
            cal = pool[:n]
            if pos[cal].sum() <= 0 or pos[ev].sum() <= 0:
                continue
            for k in ("none", "tone", E1):
                if k in u["knobs"]:
                    acc[k].append(adj.confusion(decide(u["knobs"][k], choose(u["knobs"][k], cal, pos, need), ev), pos[ev]))
            a, b = fit_logistic(s[cal], pos[cal])
            slope.append(a)
            pe = 1 / (1 + np.exp(-np.clip(a * s[ev] + b, -30, 30)))
            acc[C50].append(adj.confusion((pe >= 0.5).astype(float), pos[ev]))
            acc[CNEED].append(adj.confusion((s[ev] >= cut_from_probabilities(s[ev], pe, need)).astype(float), pos[ev]))
        arr = {k: np.array([[float(x) for x in r] for r in v]) for k, v in acc.items() if v}
        m = {k: misses(a_, need) for k, a_ in arr.items()}
        for k in arr:
            row = {"unit": u["label"], "need": need, "n": n, "knob": k, "splits": int(len(arr[k])), "miss": q3(m[k]), "ratio": q3(arr[k][:, 0]), "recall": q3(arr[k][:, 1]), "precision": q3(arr[k][:, 2]),
                   "worse_than_neutral": float((m[k] > m["none"] + 1e-12).mean()), "slope_positive": float(np.mean(np.array(slope) > 0))}
            if k in (C50, CNEED):
                d = m[k] - m[E1]                                           # positive: the cut on the expected grade is closer
                row.update(diff=q3(d), e1_closer=float((d > 1e-12).mean()), this_closer=float((d < -1e-12).mean()),
                           reading=verdict(float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95)), k, E1))
            rows.append(row)
    return rows


def print_calibration(rows: list) -> None:
    for (unit, need) in dict.fromkeys((r["unit"], r["need"]) for r in rows):
        head = {"align": "|ratio - 1|", "same": "|ratio - 1|", "recall": "recall", "precision": "precision"}[need]
        other = {"align": "precision", "same": "ratio", "recall": "precision", "precision": "recall"}[need]
        print(f"\n== {unit}  need {need} (median [5%, 95%]; against the cut on the expected grade on the same splits)")
        for r in rows:
            if (r["unit"], r["need"]) != (unit, need):
                continue
            main = r["miss"] if need in ("align", "same") else r[need]
            line = f"   n={r['n']:<3} {short_knob(r['knob']):<24} {head} {main[0]:.3f} [{main[1]:.3f}, {main[2]:.3f}]  {other} {r[other][0]:.3f}  worse than neutral {r['worse_than_neutral']:.2f}"
            if "diff" in r:
                line += f"   distance minus that of the cut {r['diff'][0]:+.3f} [{r['diff'][1]:+.3f}, {r['diff'][2]:+.3f}]  -> {r['reading']}"
            print(line)


# ───────────────────────────── [S] settings ─────────────────────────────

def settings(u: dict, pos=None) -> dict:
    """knob -> the relevant-set ratio of each of its settings on all pairs, and the change of the
    ordinal AUC against neutral that goes with it."""
    pos = u["pos"] if pos is None else pos
    out = {}
    for name, kb in u["knobs"].items():
        if kb["kind"] == "set":
            r = adj.confusion(kb["R"], pos)[0]
            out[name] = {"ids": list(kb["ids"]), "ratio": [float(x) for x in r], "dauc": [float(x) for x in kb["dauc"]]}
        else:
            cuts = np.unique(kb["score"])
            r = np.array([float((kb["score"] >= c).sum() / pos.sum()) for c in cuts] + [0.0])
            out[name] = {"ids": None, "ratio": [float(x) for x in (np.sort(r) if len(r) <= 40 else np.quantile(r, np.linspace(0, 1, 41)))], "values": int(len(cuts)), "dauc": [float(kb["dauc"])]}
    return {"unit": u["label"], "knobs": out}


# ───────────────────────────── commands ─────────────────────────────

def cmd_run(args) -> None:
    if not adj.registered(adj.R5_HEADING):
        sys.exit(f"STOP: '{adj.R5_HEADING}' is not in paper/PREDICTIONS.md.")
    qrels = dict(x.split("=", 1) for x in args.qrels_file)
    units, pairs = adj.units_r5(Path(args.data_dir), qrels)
    same = adj.same_units(pairs)
    out = {"ladder": [], "paired": [], "needs": [], "roc": [], "same_needs": [], "settings": [], "cuts": [], "calibration": []}
    print("ROUND 5, POST HOC (not registered): where the spread comes from, paired comparisons, distance from the needs, operating points")
    print("\n[L] the setting chosen with more and more information, always scored on the same held-out halves (median [5%, 95%] of the distance from the need)")
    slow = "L" in args.sections
    for u in units if slow else []:
        if f", {adj.ASIDE} " in u["label"]:
            continue
        for need in ("align", "recall") if E1 in u["knobs"] else ("align",):
            L = ladder(u, need, args.reps)
            out["ladder"].append(L)
            print_ladder(L)
    for u in same if slow else []:
        L = ladder(u, "same", args.reps, u["pos"])
        out["ladder"].append(L)
        print_ladder(L)
    print("\n[P] two knobs on the same splits")
    slow = "P" in args.sections
    for u in units if slow else []:
        if f", {adj.ASIDE} " in u["label"]:
            continue
        rows = paired(u, "align", args.reps)
        out["paired"] += rows
        print_paired(rows)
    for u in same if slow else []:
        rows = paired(u, "same", args.reps, u["pos"])
        out["paired"] += rows
        print_paired(rows)
    print("\n[N] the neutral judge on all pairs: relevant-set ratio, recall, precision")
    for u in units:
        if f", {adj.ASIDE} " in u["label"]:
            continue
        d = needs(u)
        out["needs"].append(d)
        print(f"   {d['unit']:<42} pairs {d['pairs']:>4}  relevant by the assessors {d['rate']:.3f}  ratio {d['ratio']:.3f}  recall {d['recall']:.3f}  precision {d['precision']:.3f}")
    for u in same:
        d = needs(u, u["pos"])
        out["same_needs"].append(d)
        print(f"   {d['unit']:<42} pairs {d['pairs']:>4}  relevant at the old provider {d['rate']:.3f}  ratio {d['ratio']:.3f}")
    print("\n[R] operating points against the neutral curve (true-positive rate of the point minus that of the curve at the same false-positive rate; mean over a condition's wrappers)")
    for u in units:
        if f", {adj.ASIDE} " in u["label"]:
            continue
        r = operating_points(u)
        out["roc"].append(r)
        print(f"   {r['unit']:<42} curve: {r['curve']:<7} " + "  ".join(f"{c} {v:+.3f}{'' if r['readable'][c] else '?'}" for c, v in r["off_by_condition"].items()))
    print("\n[C] the three cuts of the four-grade answer: change of the area against the neutral wrappers = slide (along the neutral curve) + off (away from it); off at grade >= 1 / 2 / 3")
    print(f"    '?': the point falls where the neutral curve has no vertex within {GAP} (a curve drawn from the mean of a few calls has its vertices in three clusters); the straight piece there")
    print("    lies below a concave curve, so 'off' is biased upward and is not to be read.")
    at = {c: units_at_cut(Path(args.data_dir), qrels, c) for c in (1, 3)}
    for u in units:
        if f", {adj.ASIDE} " in u["label"] or "0-100" in u["label"]:
            continue
        w = widest(u)
        r = three_cuts(u, {1: at[1][u["label"]], 2: (list(w["ids"]), w["R"]), 3: at[3][u["label"]]})
        out["cuts"].append(r)
        print(f"   {r['unit']}  (curve: {r['curve']})")
        for c, v in r["conditions"].items():
            if c != "L3":
                mark = lambda k: f"{v['off_at_cut'][k]:+.3f}" + ("" if v["readable_at_cut"][k] else "?")
                print(f"      {c:<3} area {v['d_area']:+.4f} = slide {v['slide']:+.4f} + off {v['off']:+.4f}{'' if all(v['readable_at_cut']) else ' (?)'};  off at the cuts {mark(0)} / {mark(1)} / {mark(2)};"
                      f"  false-positive rates {v['fpr'][0]:.2f} / {v['fpr'][1]:.2f} / {v['fpr'][2]:.2f}")
    print("\n[K] a two-parameter calibration of the expected grade, used two ways, against the cut on the expected grade (same splits, same labels, same needs)")
    for u in units:
        if f", {adj.ASIDE} " in u["label"] or E1 not in u["knobs"]:
            continue
        for need in adj.NEEDS:
            rows = calibration(u, need, args.reps)
            out["calibration"] += rows
            print_calibration(rows)
    for u in same:
        if E1 in u["knobs"]:
            rows = calibration(u, "same", args.reps, u["pos"])
            out["calibration"] += rows
            print_calibration(rows)
    print("\n[S] the settings of every knob on all pairs (relevant-set ratio): in the JSON output")
    out["settings"] = [settings(u) for u in units if f", {adj.ASIDE} " not in u["label"]] + [settings(u, u["pos"]) for u in same]
    for s in out["settings"]:
        print(f"   {s['unit']:<42} " + "  ".join(f"{short_knob(k)} {min(v['ratio']):.2f}-{max(v['ratio']):.2f}" for k, v in s["knobs"].items() if k != "none"))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        print("\nwrote", os.path.basename(args.json))


def cmd_selftest(args) -> None:
    n_ok = [0]

    def check(cond, msg):
        print(("  ok  " if cond else "  FAIL ") + msg)
        if not cond:
            sys.exit(1)
        n_ok[0] += 1

    u = adj.make_unit("synthetic", adj.synthetic())
    reps = 80
    sp = adj.splits(u["qid"], reps, adj.SEED)
    reg = {(r["need"], r["knob"]): r for r in adj.run_unit(u, reps=reps, n_labels=(200,))}
    same_as = True
    for need in adj.NEEDS:
        res = per_split(u, need, 200, sp)
        for k, a in res.items():
            m, r = misses(a, need), reg[(need, k)]
            same_as &= abs(float(np.nanquantile(m, 0.5)) - r["miss"][0]) < 1e-12 and abs(float(np.nanquantile(a[:, 1], 0.5)) - r["recall"][0]) < 1e-12 and len(a) == r["splits"]
    check(same_as, "the per-split values reproduce the registered table of round5_adjust (medians of the distance and of the recall, every need and knob)")

    L = ladder(u, "align", reps)
    s = L["steps"]
    check(list(s)[:2] == ["all", "half"] and "200" in s and s["all"]["knobs"]["none"]["miss"] == s["200"]["knobs"]["none"]["miss"]
          and s["all"]["knobs"][E1]["miss"][0] <= s["half"]["knobs"][E1]["miss"][0] + 0.01 <= s["50"]["knobs"][E1]["miss"][0] + 0.02
          and s["200"]["labelled_positives"] < s["half"]["labelled_positives"] < s["all"]["labelled_positives"],
          f"ladder: doing nothing does not depend on the labels; the cut is closest with a fixed setting ({s['all']['knobs'][E1]['miss'][0]:.3f}), "
          f"then the other half ({s['half']['knobs'][E1]['miss'][0]:.3f}), then 50 labels ({s['50']['knobs'][E1]['miss'][0]:.3f})")

    rows = {(r["a"], r["b"], r["n"]): r for r in paired(u, "align", reps)}
    r = rows[("none", E1, 200)]
    check(r["reading"] == "cut E1 closer" and r["diff"][1] > 0 and rows[("placebo", "tone", 200)]["b_closer"] > 0.5
          and verdict(-0.01, 0.02, "tone", E1) == "no clear difference" and verdict(-0.03, -0.01, "tone", E1) == "tone closer",
          f"paired: on a lenient synthetic judge the cut is closer than doing nothing on the same splits (difference {r['diff'][0]:+.3f} [{r['diff'][1]:+.3f}, {r['diff'][2]:+.3f}]); a range containing zero reads 'no clear difference'")

    d = needs(u)
    check(d["ratio"] > 1.1 and 0 < d["precision"] < d["recall"] <= 1, f"needs: the lenient synthetic judge marks too many pairs relevant (ratio {d['ratio']:.2f}), recall above precision")

    op = operating_points(u)
    off = op["off_by_condition"]
    rng = np.random.default_rng(3)
    v = {**u, "knobs": dict(u["knobs"])}
    kb = v["knobs"]["any wrapper"]
    noisy = np.where(rng.random(kb["R"].shape[1]) < 0.35, rng.integers(0, 2, kb["R"].shape[1]).astype(float), kb["R"][0])          # a wrapper that answers at random on a third of the pairs
    v["knobs"]["any wrapper"] = {**kb, "ids": kb["ids"] + ["OF_x"], "R": np.vstack([kb["R"], noisy])}
    off2 = operating_points(v)["off_by_condition"]
    check(op["fpr"][0] == 0 and op["tpr"][-1] == 1 and all(abs(x) < 0.06 for x in off.values()) and off2["OF"] < -0.08 and len(op["points"]) == len(kb["ids"]),
          f"operating points: wrappers that only shift the threshold stay on the neutral curve (largest |off| {max(abs(x) for x in off.values()):.3f}); a wrapper that answers at random on a third of the pairs falls below it ({off2['OF']:+.3f})")
    # the three cuts: a wrapper that bunches the grades on the same latent order slides; one that adds noise leaves the curve
    pos = (u["pos"] >= 0.5).astype(float)
    lat = u["knobs"][E1]["score"]
    ids = ["L3_a", "L3_b", "BU_a", "NO_a"]
    noise = lat + rng.normal(0, 0.9, len(lat))
    def cutR(th):
        return np.vstack([(lat >= th[0]).astype(float), (lat >= th[0] + 0.02).astype(float), (lat >= th[1]).astype(float), (noise >= th[0]).astype(float)])
    tc = three_cuts(u, {1: (ids, cutR((0.9, 0.4))), 2: (ids, cutR((1.7, 0.9))), 3: (ids, cutR((2.4, 2.9)))})["conditions"]
    check(abs(polygon_area([0.5], [0.5]) - 0.5) < 1e-12 and abs(segment(np.array([0.0, 0.1, 0.5, 1.0]), 0.2) - 0.1) < 1e-12 and segment(np.array([0.0, 0.1, 0.5, 1.0]), 0.7, np.array([0.0, 0.6, 1.0, 1.0])) == 0.0 and all(tc["BU"]["readable_at_cut"]) and abs(tc["BU"]["off"]) < 0.01 and tc["BU"]["slide"] < -0.01 and tc["NO"]["off"] < -0.05 and abs(tc["BU"]["d_area"] - tc["BU"]["slide"] - tc["BU"]["off"]) < 1e-12,
          f"three cuts: bunching the grades on the same order lowers the area by sliding only (slide {tc['BU']['slide']:+.3f}, off {tc['BU']['off']:+.3f}); added noise leaves the curve (off {tc['NO']['off']:+.3f})")
    # calibration: the fit recovers a known curve; picking the cut on the labelled pairs after calibrating is the cut of E1
    x = rng.normal(size=4000)
    yb = (rng.random(4000) < 1 / (1 + np.exp(-(1.7 * x - 0.6)))).astype(float)
    a, b = fit_logistic(x, yb)
    sp1 = adj.splits(u["qid"], 30, adj.SEED)
    same_cut = True
    for pool, ev in sp1:
        cal = pool[:200]
        a1, b1 = fit_logistic(lat[cal], u["pos"][cal])
        pc = 1 / (1 + np.exp(-(a1 * lat[cal] + b1)))
        for need in adj.NEEDS:
            t_raw, t_cal = adj.pick_cut(lat[cal], u["pos"][cal], need, 1.5), adj.pick_cut(pc, u["pos"][cal], need, 0.5)
            same_cut &= a1 > 0 and np.array_equal(lat[cal] >= t_raw, pc >= t_cal)
    kr = {(r["knob"], r["n"]): r for r in calibration(u, "align", 60, n_labels=(200,))}
    rr = {(r["knob"], r["n"]): r for r in calibration(u, "recall", 60, n_labels=(200,))}
    e1_reg = adj.run_unit(u, needs=("align",), reps=60, n_labels=(200,))
    e1_reg = next(r for r in e1_reg if r["knob"] == E1)["miss"][0]
    check(abs(a - 1.7) < 0.15 and abs(b + 0.6) < 0.1 and same_cut and abs(kr[(E1, 200)]["miss"][0] - e1_reg) < 1e-12
          and kr[(C50, 200)]["miss"][0] < kr[("none", 200)]["miss"][0] and kr[(CNEED, 200)]["miss"][0] < kr[("none", 200)]["miss"][0] and rr[(CNEED, 200)]["recall"][0] > 0.85
          and cut_from_probabilities(np.array([3.0, 2.0, 1.0, 0.0]), np.array([0.9, 0.8, 0.2, 0.1]), "align") == 1.5,
          f"calibration: the fit recovers a known curve (a {a:.2f}, b {b:.2f}); after calibrating, the cut picked on the labelled pairs is the cut of E1; "
          f"|ratio - 1| neutral {kr[('none', 200)]['miss'][0]:.3f}, at 0.5 {kr[(C50, 200)]['miss'][0]:.3f}, by the need {kr[(CNEED, 200)]['miss'][0]:.3f}, cut E1 {kr[(E1, 200)]['miss'][0]:.3f}")
    st = settings(u)["knobs"]
    rc = adj.reach(u)
    check(all(abs(min(st[k]["ratio"]) - rc[k]["ratio_min"]) < 1e-12 and abs(max(st[k]["ratio"]) - rc[k]["ratio_max"]) < 1e-12 for k in st)
          and len(st["tone"]["ratio"]) == 15 and len(st[G]["ratio"]) == 5, "settings: the span of every knob equals the reach round5_adjust reports; four grades give five cuts, none to all")
    print(f"selftest: {n_ok[0]} checks passed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("run")
    sp.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
    sp.add_argument("--qrels-file", action="append", default=[], metavar="DATASET=PATH")
    sp.add_argument("--reps", type=int, default=adj.REPS)
    sp.add_argument("--json", default=None)
    sp.add_argument("--sections", default="LP", help="the two slow sections to run: L (ladder), P (paired); the others always run")
    sub.add_parser("selftest")
    args = ap.parse_args()
    {"run": cmd_run, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
