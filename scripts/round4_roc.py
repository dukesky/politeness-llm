"""Operating points on the ROC plane (post hoc; written after the sixth independent review).

The ordinal AUC with ties counted one half (round4_invariant.py) is invariant only under strictly
monotone relabelling.  On a four-grade scale a threshold shift merges and splits ties, so it can
move that AUC by itself: an unchanged AUC is not clean evidence that the ordering is kept, and a
lower AUC is not clean evidence that discrimination is lost.  This script looks at the operating
points directly.  Nothing here changes a registered prediction or its verdict.

    [R] For a judge on a collection, "relevant" is the upper half of the human scale.  Each
        wrapper gives one score per pair (the mean of its runs), and every cut of that score an
        operating point (false-positive rate, true-positive rate).  In normal-deviate coordinates
        the points of the neutral wrappers, pooled, are fitted by a straight line (the binormal
        ROC curve: z(TPR) = a + b z(FPR)).  If a tone level only moves thresholds, its operating
        points slide ALONG that line; if it changes how well the judge separates relevant from
        non-relevant pairs, they leave it.
        off   = mean distance of a wrapper's operating points from the neutral line, in z units
                (negative: below the line, worse separation); also given as the change it implies
                in the area under the binormal curve, which has no ties;
        slide = how far the central operating point (score >= 2) moves in false-positive rate.
        Noise reference: each neutral wrapper against the line of the OTHER two neutral wrappers.
        Cuts at which a neutral rate is within 0.02 of 0 or 1 are left out (on some collections
        every relevant pair is at or above the lowest cut, and a normal deviate is not defined).
        (A first version interpolated the neutral points by straight segments in the ROC plane.
        It was dropped: segments lie below a concave curve, most of all toward the corners, so a
        pure slide showed up as a distance of up to 0.08 on a synthetic judge.)
        The line is a model.  Where the true curve bends in these coordinates a pure slide still
        leaves the line a little; the selftest measures that on a synthetic judge.
    [G] Gwet's AC2 with linear weights, an agreement coefficient whose chance term does not use
        the product of the two marginals, beside kappa.
    [S] Spearman correlation of per-pair scores at the level of single runs: two runs of one
        wrapper, two neutral wrappers, a neutral wrapper and one of another level.

Usage:
    python scripts/round4_roc.py --data-dir $DATA_DIR [--json out.json] [--no-controls]
    python scripts/round4_roc.py --selftest
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import batch4_correction as b4  # noqa: E402
import round3_followup as fu  # noqa: E402
import round3_stepc as r3  # noqa: E402
import round3_structure as st  # noqa: E402
from round3_sign import JUDGES  # noqa: E402

OTHER = (1, 2, 4, 5)
GRID = np.arange(1, 37) / 12.0            # cuts of a mean of one to four runs
SEED = 20261224


def short(j: str) -> str:
    return j.split("/")[1]


def pair_means(d: pd.DataFrame) -> pd.DataFrame:
    ok = st.ok_rows(d)
    if "score_raw" not in ok.columns:
        ok = ok.assign(score_raw=ok.score)
    pm = ok.groupby(["qid", "docid", "prompt_id"], sort=False).agg(s=("score_raw", "mean"), h=("human", "first"),
                                                                    level=("politeness_level", "first")).reset_index()
    pm["level"] = pm.level.astype(int)
    return pm


def points(s: np.ndarray, pos: np.ndarray, cuts: np.ndarray) -> tuple:
    """(false-positive rate, true-positive rate) at each cut: share with score >= cut."""
    ge = s[:, None] >= cuts[None, :] - 1e-9
    return ge[~pos].mean(axis=0), ge[pos].mean(axis=0)


EDGE = 0.02                               # cuts whose neutral rates are this close to 0 or 1 are not used


def zrate(x: np.ndarray, n: int = 0) -> np.ndarray:
    """Normal deviate of a rate.  The clip is the same for every sample size (a clip that depends
    on the number of pairs would set a wrapper apart from the pooled neutral wrappers by itself);
    it only acts on a wrapper that reaches 0 or 1 at a cut where the neutral rates do not."""
    return norm.ppf(np.clip(x, 1e-3, 1 - 1e-3))


def line(s: np.ndarray, pos: np.ndarray, cuts: np.ndarray) -> tuple:
    """Binormal ROC line z(TPR) = a + b z(FPR) through the operating points (least squares)."""
    f, t = points(s, pos, cuts)
    zf, zt = zrate(f, int((~pos).sum())), zrate(t, int(pos.sum()))
    if len(cuts) < 2 or np.ptp(zf) < 1e-9:
        return float(zt.mean() - zf.mean()), 1.0
    b, a = np.polyfit(zf, zt, 1)
    return float(a), float(b)


def off_line(s, pos, cuts, ab) -> float:
    f, t = points(s, pos, cuts)
    zf, zt = zrate(f, int((~pos).sum())), zrate(t, int(pos.sum()))
    return float((zt - (ab[0] + ab[1] * zf)).mean())


def area(a: float, b: float) -> float:
    """Area under the binormal curve."""
    return float(norm.cdf(a / np.sqrt(1 + b * b)))


def block(pm: pd.DataFrame, top: int, ref_level: int = 3) -> dict:
    """Off-curve distance and slide of every wrapper of one judge on one collection."""
    cut_h = 2 if top == 3 else 1
    pos_all = (pm.h.to_numpy() >= cut_h)
    neutral = pm[pm.level == ref_level]
    cuts = GRID[np.isin(np.round(GRID * 12).astype(int), np.unique(np.round(neutral.s.to_numpy() * 12).astype(int)))]
    wrappers = {p: (g.s.to_numpy(dtype=float), g.h.to_numpy() >= cut_h, int(g.level.iloc[0])) for p, g in pm.groupby("prompt_id")}
    ids3 = [p for p, w in wrappers.items() if w[2] == ref_level]
    pool = lambda ids: (np.concatenate([wrappers[p][0] for p in ids]), np.concatenate([wrappers[p][1] for p in ids]))
    s3, p3 = pool(ids3)
    f_all, t_all = points(s3, p3, cuts)
    cuts = cuts[(f_all > EDGE) & (f_all < 1 - EDGE) & (t_all > EDGE) & (t_all < 1 - EDGE)]     # away from the corners
    ref = line(s3, p3, cuts)
    mid = np.array([2.0])
    f3, t3 = points(s3, p3, mid)
    out = {"neutral_loo": [], "wrappers": [], "base_rate": float(pos_all.mean()), "fpr3": float(f3[0]), "tpr3": float(t3[0]), "cuts": int(len(cuts)),
           "a": ref[0], "b": ref[1], "area": area(*ref)}
    for p in ids3:
        rest = [q for q in ids3 if q != p]
        if rest:
            out["neutral_loo"].append(off_line(*wrappers[p][:2], cuts, line(*pool(rest), cuts)))
    for p, (s, pos, lvl) in wrappers.items():
        if lvl == ref_level:
            continue
        f, t = points(s, pos, mid)
        off = off_line(s, pos, cuts, ref)
        out["wrappers"].append({"prompt_id": p, "level": lvl, "off": off, "darea": area(ref[0] + off, ref[1]) - area(*ref),
                                "dfpr": float(f[0] - f3[0]), "dtpr": float(t[0] - t3[0])})
    return out


def gwet_ac2(cm: np.ndarray) -> float:
    """Gwet's AC2 with linear weights for two raters, from the confusion counts."""
    q = cm.shape[0]
    w = 1.0 - np.abs(np.subtract.outer(np.arange(q), np.arange(q))) / (q - 1)
    o = cm / cm.sum()
    pa = float((w * o).sum())
    pi = (o.sum(axis=0) + o.sum(axis=1)) / 2.0
    pe = float(w.sum() / (q * (q - 1)) * (pi * (1 - pi)).sum())
    return (pa - pe) / (1 - pe)


def level_coefficients(d: pd.DataFrame, top: int) -> dict:
    ok = st.ok_rows(d)
    k, g = {}, {}
    for p, x in ok.groupby("prompt_id"):
        cm = st.cm_of(x, top)
        l = int(x.politeness_level.iloc[0])
        k.setdefault(l, []).append(st.kappa_cm(cm))
        g.setdefault(l, []).append(gwet_ac2(cm))
    return {l: (float(np.mean(k[l])), float(np.mean(g[l])), float(np.std(k[l], ddof=1)) if len(k[l]) > 1 else float("nan"),
                float(np.std(g[l], ddof=1)) if len(g[l]) > 1 else float("nan")) for l in k}


def run_level_spearman(d: pd.DataFrame) -> dict:
    """Spearman correlations of single-run scores over pairs: two runs of one wrapper, run 1 of two
    neutral wrappers, run 1 of a neutral wrapper and of a wrapper of another level."""
    ok = st.ok_rows(d)
    if "score_raw" not in ok.columns:
        ok = ok.assign(score_raw=ok.score)
    m = ok.pivot_table(index=["qid", "docid"], columns=["prompt_id", "run"], values="score_raw", aggfunc="first")
    lvl = ok.drop_duplicates("prompt_id").set_index("prompt_id").politeness_level.astype(int)
    c = m.corr(method="spearman")
    ids = sorted(lvl.index)
    runs = sorted(ok.run.unique())
    same, within, cross = [], [], []
    if len(runs) > 1:
        same = [c.loc[(p, runs[0]), (p, runs[1])] for p in ids if (p, runs[0]) in c.index and (p, runs[1]) in c.index]
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if (a, runs[0]) not in c.index or (b, runs[0]) not in c.index:
                continue
            v = c.loc[(a, runs[0]), (b, runs[0])]
            if lvl[a] == lvl[b] == 3:
                within.append(v)
            elif 3 in (lvl[a], lvl[b]) and lvl[a] != lvl[b]:
                cross.append(v)
    f = lambda v: float(np.mean(v)) if len(v) else float("nan")
    return {"same_wrapper_two_runs": f(same), "two_neutral_wrappers": f(within), "neutral_and_other_level": f(cross)}


# ───────────────────────────── report ─────────────────────────────

def reference(blocks: dict) -> dict:
    """Spread of the neutral leave-one-out distances, by number of cuts (two runs: 6, one run: 3)."""
    by = {}
    for b in blocks.values():
        by.setdefault(b["cuts"], []).extend(b["neutral_loo"])
    return {c: {"n": len(v), "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}
            for c, v in by.items() if len(v) > 2}


def report(frames: dict, label_of=lambda l: f"L{l}") -> dict:
    blocks, coef, spear = {}, {}, {}
    for (ds, j), d in frames.items():
        top = int(d.human.max())
        blocks[(ds, j)] = block(pair_means(d), top)
        coef[(ds, j)] = level_coefficients(d, top)
        spear[(ds, j)] = run_level_spearman(d)
    ref = reference(blocks)
    print("    neutral reference (one neutral wrapper against the line of the other two), off in z units:")
    for c, r in sorted(ref.items()):
        print(f"      {c} cuts per wrapper: {r['n']} wrappers, mean off {r['mean']:+.4f}, s.d. {r['sd']:.4f}, central 95% [{r['lo']:+.4f}, {r['hi']:+.4f}]; "
              f"a level mean of three wrappers beyond ±{2 * r['sd'] / np.sqrt(3):.4f} is beyond two s.e.")
    rows = []
    levels = sorted({w["level"] for b in blocks.values() for w in b["wrappers"]})
    print(f"\n    {'collection':<11} {'judge':<22} {'FPR,TPR at L3':>14}   " + "  ".join(f"{label_of(l) + ': slide  off (z)':>26}" for l in levels))
    for (ds, j), b in blocks.items():
        r = ref.get(b["cuts"])
        txt = ""
        for l in levels:
            ws = [w for w in b["wrappers"] if w["level"] == l]
            if not ws or r is None:
                txt += " " * 28
                continue
            off = float(np.mean([w["off"] for w in ws]))
            z = off / (r["sd"] / np.sqrt(len(ws)))
            row = {"collection": ds, "judge": j, "level": l, "off": off, "z": z, "darea": float(np.mean([w["darea"] for w in ws])), "area3": b["area"],
                   "dfpr": float(np.mean([w["dfpr"] for w in ws])),
                   "dtpr": float(np.mean([w["dtpr"] for w in ws])), "outside": int(sum(not (r["lo"] <= w["off"] <= r["hi"]) for w in ws)), "wrappers": len(ws),
                   "dk": coef[(ds, j)][l][0] - coef[(ds, j)][3][0] if l in coef[(ds, j)] else float("nan"),
                   "dac2": coef[(ds, j)][l][1] - coef[(ds, j)][3][1] if l in coef[(ds, j)] else float("nan")}
            rows.append(row)
            txt += f"  {row['dfpr']:>+8.3f} {off:>+8.4f} ({z:>+4.1f})"
        print(f"    {ds:<11} {short(j):<22} {b['fpr3']:>6.3f},{b['tpr3']:>6.3f}  {txt}")
    out = {"reference": {str(k): v for k, v in ref.items()}, "cells": rows, "blocks": {f"{ds}|{j}": {k: v for k, v in b.items() if k != "wrappers"} for (ds, j), b in blocks.items()},
           "spearman": {f"{ds}|{j}": v for (ds, j), v in spear.items()}}
    if rows:
        off = np.array([r["off"] for r in rows])
        z = np.array([r["z"] for r in rows])
        sl = np.array([abs(r["dfpr"]) for r in rows])
        nw, no = sum(r["wrappers"] for r in rows), sum(r["outside"] for r in rows)
        da = np.array([r["darea"] for r in rows])
        out["summary"] = {"cells": len(rows), "z2": int((np.abs(z) > 2).sum()), "z2_neg": int((z < -2).sum()), "off_mean": float(off.mean()), "off_sd": float(off.std(ddof=1)),
                          "off_absmax": float(np.abs(off).max()), "darea_mean": float(da.mean()), "darea_absmed": float(np.median(np.abs(da))), "darea_absmax": float(np.abs(da).max()),
                          "area3_range": [float(min(r["area3"] for r in rows)), float(max(r["area3"] for r in rows))], "slide_absmax": float(sl.max()), "slide_absmed": float(np.median(sl)), "wrappers": nw, "outside": no,
                          "slide_big": int((sl >= 0.02).sum()), "slide_big_z2": int(((sl >= 0.02) & (np.abs(z) > 2)).sum())}
        s = out["summary"]
        print(f"\n    {s['cells']} cells: off the neutral line beyond two s.e. in {s['z2']} ({s['z2_neg']} below it); mean off {s['off_mean']:+.4f}, s.d. {s['off_sd']:.4f}, largest {s['off_absmax']:.4f}; "
              f"single wrappers outside the neutral 95% band: {no} of {nw} ({100 * no / nw:.0f}%).")
        print(f"    as area under the binormal curve (neutral {s['area3_range'][0]:.3f}–{s['area3_range'][1]:.3f}): mean change {s['darea_mean']:+.4f}, median |change| {s['darea_absmed']:.4f}, largest {s['darea_absmax']:.4f}")
        print(f"    slide of the central operating point in false-positive rate: median {s['slide_absmed']:.3f}, largest {s['slide_absmax']:.3f}; "
              f"cells that slide by 0.02 or more: {s['slide_big']}, of which off the curve beyond two s.e.: {s['slide_big_z2']}")
        for l in levels:
            v = [r for r in rows if r["level"] == l]
            print(f"    {label_of(l):<9} cells {len(v):>3}: mean off {np.mean([r['off'] for r in v]):+.4f} (area {np.mean([r['darea'] for r in v]):+.4f}), below the line in {sum(r['off'] < 0 for r in v)}, beyond two s.e. {sum(abs(r['z']) > 2 for r in v)} "
                  f"({sum(r['z'] < -2 for r in v)} below); median |slide| {np.median([abs(r['dfpr']) for r in v]):.3f}")
        dk, da = np.array([r["dk"] for r in rows]), np.array([r["dac2"] for r in rows])
        okm = np.isfinite(dk) & np.isfinite(da)
        out["ac2"] = {"corr": float(np.corrcoef(dk[okm], da[okm])[0, 1]), "same_sign": int((np.sign(dk[okm]) == np.sign(da[okm])).sum()), "cells": int(okm.sum()),
                      "dk_sd": float(dk[okm].std(ddof=1)), "dac2_sd": float(da[okm].std(ddof=1)),
                      "big": int((np.abs(dk[okm]) >= 0.02).sum()), "big_same_sign": int(((np.abs(dk[okm]) >= 0.02) & (np.sign(dk[okm]) == np.sign(da[okm]))).sum()),
                      "big_ratio_med": float(np.median((da[okm] / dk[okm])[np.abs(dk[okm]) >= 0.02]))}
        a = out["ac2"]
        print(f"    [G] Gwet's AC2 beside κ: correlation of the changes {a['corr']:+.2f}; s.d. of Δκ {a['dk_sd']:.4f}, of ΔAC2 {a['dac2_sd']:.4f}; same sign in {a['same_sign']} of {a['cells']} cells; "
              f"in the {a['big']} cells with |Δκ| ≥ 0.02: same sign in {a['big_same_sign']}, median ΔAC2 / Δκ {a['big_ratio_med']:.2f}")
    sp = list(spear.values())
    m = lambda k: float(np.nanmean([x[k] for x in sp]))
    out["spearman_mean"] = {k: m(k) for k in ("same_wrapper_two_runs", "two_neutral_wrappers", "neutral_and_other_level")}
    print(f"    [S] Spearman of single-run scores over pairs, mean over judges and collections: two runs of one wrapper {m('same_wrapper_two_runs'):.3f}; "
          f"two neutral wrappers {m('two_neutral_wrappers'):.3f}; a neutral wrapper and one of another level {m('neutral_and_other_level'):.3f}")
    return out


def selftest() -> None:
    n_ok = 0

    def check(cond, label):
        nonlocal n_ok
        if not cond:
            sys.exit(f"SELFTEST FAILED: {label}")
        n_ok += 1
        print(f"  ok  {label}")

    rng = np.random.default_rng(5)
    s = rng.integers(0, 7, 600) / 2.0
    pos = rng.random(600) < 0.3 + 0.1 * s
    cuts = np.arange(1, 7) / 2.0
    f, t = points(s, pos, cuts)
    check(abs(f[1] - (s[~pos] >= 1.0).mean()) < 1e-12 and abs(t[3] - (s[pos] >= 2.0).mean()) < 1e-12 and np.all(np.diff(f) <= 1e-12),
          "operating points are the shares at or above each cut, falling with the cut")
    ab = line(s, pos, cuts)
    zf, zt = zrate(f, int((~pos).sum())), zrate(t, int(pos.sum()))
    check(abs(off_line(s, pos, cuts, ab)) < 1e-12 and np.allclose(np.polyfit(zf, zt, 1), [ab[1], ab[0]]) and abs(area(0.0, 1.0) - 0.5) < 1e-12
          and abs(area(1.0, 1.0) - norm.cdf(1 / np.sqrt(2))) < 1e-12,
          "the line is the least-squares fit in normal-deviate coordinates; a wrapper is at mean distance zero from its own line; area under the binormal curve")
    cm = np.array([[30.0, 5, 2, 1], [8, 20, 6, 2], [2, 7, 18, 6], [1, 2, 6, 15]])
    q = 4
    w = 1.0 - np.abs(np.subtract.outer(np.arange(q), np.arange(q))) / 3
    o = cm / cm.sum()
    pi = (o.sum(0) + o.sum(1)) / 2
    pe = w.sum() / 12 * (pi * (1 - pi)).sum()
    check(abs(gwet_ac2(cm) - ((w * o).sum() - pe) / (1 - pe)) < 1e-12 and abs(gwet_ac2(np.diag([5.0, 5, 5, 5])) - 1) < 1e-12,
          "Gwet's AC2 follows its definition and is one for perfect agreement")

    def synth(extra_noise=0.0, seed=7):
        r = np.random.default_rng(seed)
        rows = []
        cut = {1: 0.4, 2: 0.15, 3: 0.0, 4: -0.25, 5: 0.25}
        for qi in range(240):
            for ci in range(12):
                h = int(r.integers(0, 4))
                lat = h + r.normal(0, 0.8) + 0.4
                for l, cc in cut.items():
                    for letter in "abc":
                        for run in (1, 2):
                            noise = 0.3 + (extra_noise if l == 5 else 0.0)
                            sc = int(np.clip(np.round(lat - cc + r.normal(0, noise)), 0, 3))
                            rows.append(("j", f"L{l}_{letter}", l, "dl21", str(qi), f"d{ci}", run, float(sc), True, h))
        return pd.DataFrame(rows, columns="model_id prompt_id politeness_level dataset qid docid run score parse_ok human".split())

    b = block(pair_means(synth()), 3)
    loo = np.array(b["neutral_loo"])
    by = {l: np.mean([w["off"] for w in b["wrappers"] if w["level"] == l]) for l in OTHER}
    sl = {l: np.mean([w["dfpr"] for w in b["wrappers"] if w["level"] == l]) for l in OTHER}
    worst = max(abs(v) for v in by.values())
    print(f"      synthetic pure slide: ΔFPR {sl[1]:+.3f} / {sl[4]:+.3f}; off the line by level {({l: round(float(v), 4) for l, v in by.items()})}; neutral leave-one-out {np.round(loo, 4)}")
    check(len(loo) == 3 and sl[1] < -0.05 and sl[4] > 0.03 and worst < 0.06,
          f"synthetic threshold-shift judge (2,880 pairs): the operating point slides and stays within 0.06 z of the neutral line (largest {worst:.4f})")
    bn = block(pair_means(synth(extra_noise=0.9)), 3)
    noisy = float(np.mean([w["off"] for w in bn["wrappers"] if w["level"] == 5]))
    check(noisy < -0.15 and noisy < -3 * worst, f"a level that adds noise falls below the neutral line ({noisy:+.3f} z), far beyond the bias of a pure slide")
    sp = run_level_spearman(synth())
    check(sp["same_wrapper_two_runs"] > 0.7 and abs(sp["two_neutral_wrappers"] - sp["same_wrapper_two_runs"]) < 0.03 and sp["neutral_and_other_level"] <= sp["two_neutral_wrappers"] + 0.01,
          "run-level Spearman: two runs of a wrapper and two neutral wrappers agree equally when wrappers only differ by noise")
    print(f"selftest: {n_ok} checks passed")


def main():
    global JUDGES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dataset", nargs="+", default=["dl21", "dl22", "antique", "treccovid", "product23"])
    ap.add_argument("--all-judges", action="store_true")
    ap.add_argument("--no-controls", action="store_true")
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    ap.add_argument("--qrels-file", action="append", default=[], metavar="DATASET=PATH")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.data_dir:
        sys.exit("ERROR: --data-dir (or $DATA_DIR) is required.")
    os.chdir(REPO)
    data_dir = Path(args.data_dir)
    os.environ["DATA_DIR"] = str(data_dir)
    qf = dict(x.split("=", 1) for x in args.qrels_file)
    print(f"ROUND-4 ROC  git {b4.git_hash()}  datasets {args.dataset}")
    frames = {}
    for ds in args.dataset:
        df = fu.load_rows(ds, data_dir, qf, models=None if args.all_judges else JUDGES)
        if df is None:
            continue
        if args.all_judges:
            JUDGES = tuple([j for j in JUDGES if (df.model_id == j).any()] + sorted(set(df.model_id.unique()) - set(JUDGES)))
        for j in JUDGES:
            if (df.model_id == j).any():
                frames[(ds, j)] = df[df.model_id == j]
    print("\n" + "=" * 118)
    print("[R] tone levels on the ROC plane.  slide: change of the false-positive rate at the central cut (score >= 2) against")
    print("    the neutral wrappers; off: mean distance of the level's operating points from the neutral binormal line (z units), z against")
    print("    the neutral leave-one-out reference.")
    print("=" * 118)
    res = {"git": b4.git_hash(), "tone": report(frames)}
    if not args.no_controls:
        import round4_control as rc
        cf, beside = rc.load(data_dir, qf)
        names = {1: "L1", 5: "L5", 6: "filler", 7: "stripped", 8: "low", 9: "high"}
        sel = {(k[1], k[0]): v[v.politeness_level.isin([3] + list(names))] for k, v in cf.items()
               if rc.has_baseline(v) and v.politeness_level.isin(list(rc.CONDITIONS)).any()}
        print("\n" + "=" * 118)
        print("[R] control conditions of round 4 (three judges), the same reading")
        print("=" * 118)
        res["controls"] = report(sel, lambda l: names[l])
        prov = {}
        for k, old in beside.items():
            new = cf.get(k)
            if new is None or not rc.has_baseline(new):
                continue
            a = new[new.politeness_level == 3].assign(politeness_level=1)
            a = a.assign(prompt_id=a.prompt_id + "@new")
            prov[(k[1], k[0])] = pd.concat([old[old.politeness_level == 3], a], ignore_index=True)
        if prov:
            print("\n" + "=" * 118)
            print("[R] the judge served by two providers: the neutral level of the new provider against the neutral curve of the earlier one")
            print("=" * 118)
            res["provider"] = report(prov, lambda l: "new")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
        print(f"\n[json] {args.json}")


if __name__ == "__main__":
    main()
