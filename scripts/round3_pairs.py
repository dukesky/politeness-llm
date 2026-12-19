"""Pair-level and uncertainty readings for the shift model (post hoc; nothing here is registered).

Sections:
  [O]  ordering stability.  Spearman correlation of the per-pair scores between two
       paraphrases of the SAME tone level against two paraphrases of DIFFERENT levels
       (neutral against level l).  If tone only moves thresholds, the cross-level
       correlation should equal the within-level one.
  [P]  which pairs move.  For every level with a sizeable drift, the per-pair score
       change the threshold-shift model predicts from the neutral labels (and the one
       the grade-blind model predicts) against the change observed at that level:
       Spearman over pairs, and the AUC for "the pair's score moved in the direction of
       the drift".
  [F]  paraphrase noise floor.  Spread of kappa over the three paraphrases of a level
       against the kappa differences between levels.
  [Q]  query bootstrap.  Intervals for every observed kappa change and for the share of
       the observed changes that each shift model reproduces (queries resampled within
       each collection, one draw shared by the judges of a collection).

Usage:
    python scripts/round3_pairs.py --selftest
    python scripts/round3_pairs.py --data-dir $DATA_DIR [--dataset ...] [--all-judges] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from src.qrels import DATASETS  # noqa: E402
import batch4_correction as b4  # noqa: E402
import round3_stepc as r3  # noqa: E402
import round3_followup as fu  # noqa: E402
import round3_structure as st  # noqa: E402
from round3_sign import JUDGES  # noqa: E402

LEVELS = (1, 2, 3, 4, 5)
TIE = 0.005
D_MIN = 0.02            # a drift below this is not "sizeable" (the registration's abstention band)
BOOT = 500
SEED = 20261220


def short(j: str) -> str:
    return j.split("/")[1]


def auc(score: np.ndarray, positive: np.ndarray) -> float:
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def prep(d: pd.DataFrame) -> pd.DataFrame:
    ok = st.ok_rows(d)
    if "score_raw" not in ok.columns:
        ok = ok.assign(score_raw=ok.score)
    key = ok.qid.astype(str) + "|" + ok.docid.astype(str)
    return ok.assign(pair=pd.factorize(key)[0], qcode=pd.factorize(ok.qid.astype(str))[0])


# ═══════════════════════════════════════════════════════════════════════════
# [O] ordering stability
# ═══════════════════════════════════════════════════════════════════════════

def ordering(ok: pd.DataFrame) -> dict:
    m = ok.groupby(["pair", "prompt_id"]).score_raw.mean().unstack("prompt_id")
    lvl = ok.drop_duplicates("prompt_id").set_index("prompt_id").politeness_level.astype(int)
    c = m.corr(method="spearman")
    cols = list(m.columns)
    within = {l: [] for l in LEVELS}
    cross = {l: [] for l in (1, 2, 4, 5)}
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            la, lb = int(lvl[a]), int(lvl[b])
            if la == lb:
                within[la].append(c.loc[a, b])
            elif 3 in (la, lb):
                cross[lb if la == 3 else la].append(c.loc[a, b])
    w_all = [x for v in within.values() for x in v]
    return {"within_L3": float(np.mean(within[3])), "within_all": float(np.mean(w_all)),
            "within_min": float(np.min(w_all)), "within_max": float(np.max(w_all)),
            "cross": {l: float(np.mean(v)) for l, v in cross.items()}}


# ═══════════════════════════════════════════════════════════════════════════
# [P] which pairs move
# ═══════════════════════════════════════════════════════════════════════════

def pair_predictions(ok: pd.DataFrame, level: int) -> dict:
    """Per pair: observed change of the mean raw score from L3 to ``level``; the change the
    threshold-shift model and the grade-blind model predict from the L3 labels."""
    l3 = ok[ok.politeness_level == 3]
    pair = l3.pair.to_numpy()
    raw = l3.score_raw.to_numpy(dtype=int)
    z = l3.groupby("pair").score_raw.transform("mean").to_numpy(dtype=float)
    m3 = np.bincount(raw, minlength=4) / len(raw)
    tgt = ok[ok.politeness_level == level].score_raw.to_numpy(dtype=int)
    t = st.transition(m3, np.bincount(tgt, minlength=4) / len(tgt))
    dest = np.arange(4)
    blind = (t * dest[None, :]).sum(axis=1) - dest           # expected step of a label with score s
    exp3 = np.zeros(len(raw))
    for s in range(4):
        sel = np.where(raw == s)[0]
        if sel.size == 0:
            continue
        zs, inv, cnt = np.unique(z[sel], return_inverse=True, return_counts=True)
        hi = np.cumsum(cnt) / sel.size
        lo = np.concatenate([[0.0], hi[:-1]])
        edges = np.concatenate([[0.0], np.cumsum(t[s])])
        e = np.zeros(len(zs))
        for dd in range(4):
            a, b = edges[dd], edges[dd + 1]
            if b - a > 1e-15:
                e += np.clip(np.minimum(hi, b) - np.maximum(lo, a), 0.0, None) / (hi - lo) * dd
        exp3[sel] = e[inv] - s
    n = int(ok.pair.max()) + 1
    cnt = np.bincount(pair, minlength=n).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p3 = np.bincount(pair, weights=exp3, minlength=n) / cnt
        p2 = np.bincount(pair, weights=blind[raw], minlength=n) / cnt
        mean3 = np.bincount(pair, weights=raw.astype(float), minlength=n) / cnt
    lv = ok[ok.politeness_level == level]
    cl = np.bincount(lv.pair.to_numpy(), minlength=n).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        meanl = np.bincount(lv.pair.to_numpy(), weights=lv.score_raw.to_numpy(dtype=float), minlength=n) / cl
    keep = (cnt > 0) & (cl > 0)
    return {"actual": (meanl - mean3)[keep], "m3": p3[keep], "m2": p2[keep],
            "drift": float(np.nanmean(meanl[keep]) - np.nanmean(mean3[keep]))}


def pair_stats(ok: pd.DataFrame, level: int) -> dict:
    p = pair_predictions(ok, level)
    sgn = 1.0 if p["drift"] > 0 else -1.0
    moved = sgn * p["actual"] > 0
    return {"drift_raw": p["drift"], "pairs": int(len(p["actual"])), "moved": float(moved.mean()),
            "rho_m3": float(spearmanr(p["m3"], p["actual"])[0]),
            "rho_m2": float(spearmanr(p["m2"], p["actual"])[0]),
            "auc_m3": auc(sgn * p["m3"], moved), "auc_m2": auc(sgn * p["m2"], moved)}


# ═══════════════════════════════════════════════════════════════════════════
# [F] paraphrase noise floor
# ═══════════════════════════════════════════════════════════════════════════

def noise_floor(d: pd.DataFrame) -> dict:
    vk = r3.variant_kappas(d)
    lvl = d.drop_duplicates("prompt_id").set_index("prompt_id").politeness_level.astype(int)
    by = {l: [k for p, k in vk.items() if lvl[p] == l and np.isfinite(k)] for l in LEVELS}
    sd = float(np.sqrt(np.mean([np.var(v, ddof=1) for v in by.values() if len(v) > 1])))
    se = sd * np.sqrt(2.0 / 3.0)                      # s.e. of a difference of two 3-paraphrase means
    means = {l: float(np.mean(v)) for l, v in by.items()}
    dk = {l: means[l] - means[3] for l in (1, 2, 4, 5)}
    return {"sd_within": sd, "se_diff": float(se), "dk": dk,
            "range_within": float(np.mean([max(v) - min(v) for v in by.values()]))}


# ═══════════════════════════════════════════════════════════════════════════
# [Q] query bootstrap
# ═══════════════════════════════════════════════════════════════════════════

class FastCell:
    """One judge on one collection: observed and implied kappa changes as functions of query
    weights.  With all weights 1 it reproduces round3_structure.counterfactual exactly."""

    def __init__(self, ok: pd.DataFrame, top: int, fold):
        self.top, self.fold = top, fold
        self.qids = pd.Index(ok.qid.astype(str).unique())
        q = self.qids.get_indexer(ok.qid.astype(str))
        nq = len(self.qids)
        variants = sorted(ok.prompt_id.unique())
        vi = {v: i for i, v in enumerate(variants)}
        lvl = ok.drop_duplicates("prompt_id").set_index("prompt_id").politeness_level.astype(int)
        self.by_level = {l: [vi[v] for v in variants if lvl[v] == l] for l in LEVELS}
        v = ok.prompt_id.map(vi).to_numpy()
        h = ok.human.to_numpy(dtype=int)
        self.cm = np.zeros((nq, len(variants), top + 1, top + 1))          # analysis scale
        np.add.at(self.cm, (q, v, h, ok.score.to_numpy(dtype=int)), 1.0)
        self.raw = np.zeros((nq, len(variants), 4))                        # raw score histograms
        np.add.at(self.raw, (q, v, ok.score_raw.to_numpy(dtype=int)), 1.0)
        l3 = ok[ok.politeness_level == 3]
        q3 = self.qids.get_indexer(l3.qid.astype(str))
        raw3 = l3.score_raw.to_numpy(dtype=int)
        h3 = l3.human.to_numpy(dtype=int)
        z3 = l3.groupby("pair").score_raw.transform("mean").to_numpy(dtype=float)
        self.groups = {}
        for s in range(4):
            sel = raw3 == s
            if not sel.any():
                continue
            zs, inv = np.unique(z3[sel], return_inverse=True)              # ascending latent
            g = np.zeros((len(zs), nq, top + 1))
            np.add.at(g, (inv, q3[sel], h3[sel]), 1.0)
            self.groups[s] = g

    def _fold(self, cm_raw):
        return st.fold_columns(cm_raw, self.fold)

    def evaluate(self, w: np.ndarray) -> dict:
        tot = np.tensordot(w, self.cm, axes=(0, 0))                        # variant x K x K
        kv = np.array([st.kappa_cm(tot[i]) for i in range(tot.shape[0])])
        k = {l: float(np.mean(kv[self.by_level[l]])) for l in LEVELS}
        obs = {l: k[l] - k[3] for l in (1, 2, 4, 5)}
        raww = np.tensordot(w, self.raw, axes=(0, 0))                      # variant x 4
        hists = {s: np.tensordot(g, w, axes=(1, 0)) for s, g in self.groups.items()}   # group x K
        cm3r = np.zeros((self.top + 1, 4))
        for s, hs in hists.items():
            cm3r[:, s] = hs.sum(axis=0)
        m3r = cm3r.sum(axis=0) / cm3r.sum()

        def latent_moved(t):
            out = np.zeros((self.top + 1, 4))
            for s, hs in hists.items():
                mass = hs.sum(axis=1)
                keep = mass > 0
                if not keep.any():
                    continue
                hi = np.cumsum(mass[keep]) / mass[keep].sum()
                lo = np.concatenate([[0.0], hi[:-1]])
                edges = np.concatenate([[0.0], np.cumsum(t[s])])
                for dd in range(4):
                    a, b = edges[dd], edges[dd + 1]
                    if b - a > 1e-15:
                        ov = np.clip(np.minimum(hi, b) - np.maximum(lo, a), 0.0, None) / (hi - lo)
                        out[:, dd] += (ov[:, None] * hs[keep]).sum(axis=0)
            return out

        def moved(level):
            blind, ordered = [], []
            for i in self.by_level[level]:
                t = st.transition(m3r, raww[i] / raww[i].sum())
                blind.append(st.kappa_cm(self._fold(cm3r @ t)))
                ordered.append(st.kappa_cm(self._fold(latent_moved(t))))
            return float(np.mean(blind)), float(np.mean(ordered))

        ref = moved(3)
        cm3 = self._fold(cm3r)
        m3 = cm3.sum(axis=0) / cm3.sum()
        k3 = st.kappa_cm(cm3)
        grades = np.arange(self.top + 1)
        mean = {l: float((tot[self.by_level[l]].sum(axis=(0, 1)) * grades).sum()
                         / tot[self.by_level[l]].sum()) for l in LEVELS}
        out = {}
        for l in (1, 2, 4, 5):
            mv = moved(l)
            out[l] = {"obs": obs[l], "m2": mv[0] - ref[0], "m3": mv[1] - ref[1],
                      "m1": st.kappa_cm(cm3 @ st.t_uniform(m3, mean[l] - mean[3])) - k3}
        return out


def share(obs: np.ndarray, imp: np.ndarray) -> float:
    return float(1 - ((obs - imp) ** 2).sum() / (obs ** 2).sum())


# ═══════════════════════════════════════════════════════════════════════════
# Report
# ═══════════════════════════════════════════════════════════════════════════

def report(frames: dict, boot: int) -> dict:
    res = {"O": [], "P": [], "F": [], "Q": {}}
    oks = {}
    for ds, df in frames.items():
        for j in JUDGES:
            d = df[df.model_id == j]
            if not d.empty:
                oks[(ds, j)] = (d, prep(d))

    print("\n" + "=" * 110)
    print("[O] ordering stability: mean Spearman correlation of per-pair scores between two paraphrases")
    print("    (raw 0-3 score, runs averaged).  within: two paraphrases of the same level (L3; all levels;")
    print("    smallest and largest single pair of paraphrases).  cross: a neutral paraphrase against one of level l.")
    print("=" * 110)
    print(f"    {'collection':<12} {'judge':<22} {'within L3':>9} {'within all':>10} {'[min, max]':>16}   "
          + " ".join(f"{'L3–L%d' % l:>7}" for l in (1, 2, 4, 5)) + f"   {'cross − within':>14}")
    for (ds, j), (d, ok) in oks.items():
        o = ordering(ok)
        cross = float(np.mean(list(o["cross"].values())))
        res["O"].append({"collection": ds, "judge": j, **o, "cross_mean": cross})
        print(f"    {ds:<12} {short(j):<22} {o['within_L3']:>9.3f} {o['within_all']:>10.3f} "
              f"[{o['within_min']:.3f}, {o['within_max']:.3f}]   "
              + " ".join(f"{o['cross'][l]:>7.3f}" for l in (1, 2, 4, 5)) + f"   {cross - o['within_all']:>+14.3f}")
    for ds in frames:
        sel = [r for r in res["O"] if r["collection"] == ds]
        print(f"    {ds:<12} mean over judges: within {np.mean([r['within_all'] for r in sel]):.3f}  "
              f"cross {np.mean([r['cross_mean'] for r in sel]):.3f}")
    al = res["O"]
    print(f"    all          within {np.mean([r['within_all'] for r in al]):.3f}  cross {np.mean([r['cross_mean'] for r in al]):.3f}  "
          f"largest shortfall of cross against within {min(r['cross_mean'] - r['within_all'] for r in al):+.3f}")

    print("\n" + "=" * 110)
    print(f"[P] which pairs move, levels with |drift| ≥ {D_MIN} on the raw scale.  Per pair: observed change of the")
    print("    mean raw score from L3 to level l against the change predicted from the L3 labels by the threshold")
    print("    shift (M3) and by the grade-blind shift (M2).  rho: Spearman over pairs.  AUC: the pair moved in the")
    print("    direction of the drift (share 'moved').")
    print("=" * 110)
    print(f"    {'collection':<12} {'judge':<22} {'lvl':>3} {'drift':>7} {'pairs':>6} {'moved':>6}   "
          f"{'rho M3':>7} {'rho M2':>7}   {'AUC M3':>7} {'AUC M2':>7}")
    for (ds, j), (d, ok) in oks.items():
        for l in (1, 2, 4, 5):
            p = pair_stats(ok, l)
            if abs(p["drift_raw"]) < D_MIN:
                continue
            res["P"].append({"collection": ds, "judge": j, "level": l, **p})
            print(f"    {ds:<12} {short(j):<22} L{l:<2} {p['drift_raw']:>+7.3f} {p['pairs']:>6} {p['moved']:>6.2f}   "
                  f"{p['rho_m3']:>+7.3f} {p['rho_m2']:>+7.3f}   {p['auc_m3']:>7.3f} {p['auc_m2']:>7.3f}")
    if res["P"]:
        a3 = np.array([r["auc_m3"] for r in res["P"]])
        a2 = np.array([r["auc_m2"] for r in res["P"]])
        r3_ = np.array([r["rho_m3"] for r in res["P"]])
        r2_ = np.array([r["rho_m2"] for r in res["P"]])
        print(f"    {len(a3)} cells: AUC M3 median {np.median(a3):.3f} (min {a3.min():.3f}), M2 median {np.median(a2):.3f}; "
              f"M3 above M2 in {int((a3 > a2).sum())}; rho M3 median {np.median(r3_):+.3f}, M2 {np.median(r2_):+.3f}; "
              f"M3 above M2 in {int((r3_ > r2_).sum())}")

    print("\n" + "=" * 110)
    print("[F] paraphrase noise floor: pooled s.d. of κ over the three paraphrases of a level; s.e. of a difference")
    print("    of two level means = s.d.·sqrt(2/3); levels whose |Δκ| exceeds two such s.e.")
    print("=" * 110)
    print(f"    {'collection':<12} {'judge':<22} {'s.d.':>7} {'s.e. diff':>9} {'range':>7}   "
          + " ".join(f"{'dk L%d' % l:>8}" for l in (1, 2, 4, 5)) + "   beyond 2 s.e.")
    for (ds, j), (d, ok) in oks.items():
        f = noise_floor(d)
        big = [l for l in (1, 2, 4, 5) if abs(f["dk"][l]) > 2 * f["se_diff"]]
        res["F"].append({"collection": ds, "judge": j, "sd_within": f["sd_within"], "se_diff": f["se_diff"],
                         "dk": {str(l): v for l, v in f["dk"].items()}, "beyond": big})
        print(f"    {ds:<12} {short(j):<22} {f['sd_within']:>7.4f} {f['se_diff']:>9.4f} {f['range_within']:>7.4f}   "
              + " ".join(f"{f['dk'][l]:>+8.4f}" for l in (1, 2, 4, 5)) + "   " + " ".join(f"L{l}" for l in big))
    nb = sum(len(r["beyond"]) for r in res["F"])
    print(f"    {nb} of {4 * len(res['F'])} level effects exceed two s.e.; median s.d. within a level "
          f"{np.median([r['sd_within'] for r in res['F']]):.4f}")

    print("\n" + "=" * 110)
    print(f"[Q] query bootstrap, B = {boot}: queries resampled within each collection, one draw shared by its judges.")
    print("    share = 1 − Σ(obs − implied)² / Σ obs² over the cells; 95% percentile intervals.")
    print("=" * 110)
    rng = np.random.default_rng(SEED)
    cells = {k: FastCell(ok, int(d.human.max()), r3.fold_tuple(k[0])) for k, (d, ok) in oks.items()}
    point = {k: c.evaluate(np.ones(len(c.qids))) for k, c in cells.items()}
    draws = {k: [] for k in cells}
    for ds in frames:
        keys = [k for k in cells if k[0] == ds]
        union = sorted(set().union(*(set(cells[k].qids) for k in keys)))
        idx = {k: pd.Index(union).get_indexer(cells[k].qids) for k in keys}
        for _ in range(boot):
            w = rng.multinomial(len(union), np.full(len(union), 1.0 / len(union))).astype(float)
            for k in keys:
                draws[k].append(cells[k].evaluate(w[idx[k]]))

    def arr(keys, field, b=None):
        src = (lambda k: point[k]) if b is None else (lambda k: draws[k][b])
        return np.array([src(k)[l][field] for k in keys for l in (1, 2, 4, 5)])

    def line(label, keys):
        out = {"cells": 4 * len(keys)}
        txt = f"    {label:<26} cells {4 * len(keys):>3}"
        for m, name in (("m3", "threshold"), ("m2", "grade-blind"), ("m1", "mean only")):
            pt = share(arr(keys, "obs"), arr(keys, m))
            bs = np.array([share(arr(keys, "obs", b), arr(keys, m, b)) for b in range(boot)])
            out[m] = {"share": pt, "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}
            txt += f"   {name} {pt:+.2f} [{out[m]['lo']:+.2f}, {out[m]['hi']:+.2f}]"
        d31 = np.array([share(arr(keys, "obs", b), arr(keys, "m3", b)) - share(arr(keys, "obs", b), arr(keys, "m1", b))
                        for b in range(boot)])
        d32 = np.array([share(arr(keys, "obs", b), arr(keys, "m3", b)) - share(arr(keys, "obs", b), arr(keys, "m2", b))
                        for b in range(boot)])
        out["m3_minus_m1"] = [float(np.percentile(d31, 2.5)), float(np.percentile(d31, 97.5))]
        out["m3_minus_m2"] = [float(np.percentile(d32, 2.5)), float(np.percentile(d32, 97.5))]
        txt += (f"   threshold − mean [{out['m3_minus_m1'][0]:+.2f}, {out['m3_minus_m1'][1]:+.2f}]"
                f"   threshold − blind [{out['m3_minus_m2'][0]:+.2f}, {out['m3_minus_m2'][1]:+.2f}]")
        print(txt)
        return out

    for ds in frames:
        res["Q"][ds] = line(ds, [k for k in cells if k[0] == ds])
    if len(frames) > 1:
        res["Q"]["all"] = line("all collections", list(cells))
        if "treccovid" in frames:
            res["Q"]["all_but_treccovid"] = line("all but treccovid", [k for k in cells if k[0] != "treccovid"])
    ci, n_ex = [], 0
    for k in cells:
        for l in (1, 2, 4, 5):
            v = np.array([draws[k][b][l]["obs"] for b in range(boot)])
            lo, hi = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
            ex = lo > 0 or hi < 0
            n_ex += ex
            ci.append({"collection": k[0], "judge": k[1], "level": l, "obs": point[k][l]["obs"],
                       "m3": point[k][l]["m3"], "m2": point[k][l]["m2"], "m1": point[k][l]["m1"],
                       "lo": lo, "hi": hi, "excludes_zero": bool(ex)})
    res["Q"]["cells"] = ci
    big = [c for c in ci if abs(c["obs"]) >= 0.02]
    print(f"    observed Δκ: {n_ex} of {len(ci)} cells have a 95% interval that excludes 0; "
          f"{sum(c['excludes_zero'] for c in big)} of the {len(big)} cells with |Δκ| ≥ 0.02")
    return res


# ═══════════════════════════════════════════════════════════════════════════
# Selftest (synthetic data only)
# ═══════════════════════════════════════════════════════════════════════════

def selftest() -> None:
    n_ok = 0

    def check(cond, label):
        nonlocal n_ok
        if not cond:
            sys.exit(f"SELFTEST FAILED: {label}")
        n_ok += 1
        print(f"  ok  {label}")

    check(abs(auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([False, False, True, True])) - 0.75) < 1e-12,
          "AUC on a textbook example")
    rng = np.random.default_rng(3)
    rows = []
    for q in range(80):
        for c in range(15):
            h = int(rng.integers(0, 4))
            latent = h + rng.normal(0, 0.7)
            for lvl, cut in ((3, 0.0), (1, 0.35), (2, 0.0), (4, 0.0), (5, -0.2)):
                for letter in "abc":
                    for run in (1, 2):
                        s = int(np.clip(np.round(latent - cut + rng.normal(0, 0.35)), 0, 3))
                        rows.append((JUDGES[0], f"L{lvl}_{letter}", lvl, "product23", str(q), f"d{c}", run,
                                     float(s), True, h))
    d = pd.DataFrame(rows, columns="model_id prompt_id politeness_level dataset qid docid run score parse_ok human".split())
    ok = prep(d)
    o = ordering(ok)
    check(abs(o["cross"][2] - o["within_all"]) < 0.02, "a level identical in distribution to L3: cross equals within")
    check(o["cross"][1] > o["within_all"] - 0.03, "a pure threshold shift keeps the cross-level correlation at the within-level one")
    p = pair_stats(ok, 1)
    check(p["drift_raw"] < -0.2 and p["auc_m3"] > p["auc_m2"] and p["rho_m3"] > p["rho_m2"],
          "threshold-shifted synthetic judge: the threshold model predicts which pairs move better than the blind one")
    f = noise_floor(d)
    check(f["se_diff"] > 0 and abs(f["dk"][2]) < 3 * f["se_diff"], "noise floor: a null level stays within three s.e.")
    cell = FastCell(ok, 3, None)
    ev = cell.evaluate(np.ones(len(cell.qids)))
    ref = {c["level"]: c for c in st.counterfactual(d, 3, None)}
    check(all(abs(ev[l][m] - ref[l][m]) < 1e-9 for l in (1, 2, 4, 5) for m in ("obs", "m3", "m2", "m1")),
          "unit weights: the fast cell reproduces round3_structure.counterfactual")
    w = rng.multinomial(80, np.full(80, 1 / 80)).astype(float)
    qs = cell.qids
    rep = pd.concat([d[d.qid == qs[i]].assign(qid=f"{qs[i]}_{c}") for i in range(80) for c in range(int(w[i]))])
    ref2 = {c["level"]: c for c in st.counterfactual(rep, 3, None)}
    ev2 = cell.evaluate(w)
    check(all(abs(ev2[l][m] - ref2[l][m]) < 1e-9 for l in (1, 2, 4, 5) for m in ("obs", "m3", "m2", "m1")),
          "bootstrap weights: the fast cell equals the row-level computation on the resampled queries")
    print(f"selftest: {n_ok} checks passed")


def main():
    global JUDGES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dataset", nargs="+", default=["dl21", "dl22", "antique", "treccovid", "product23"],
                    choices=sorted(DATASETS))
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    ap.add_argument("--qrels-file", action="append", default=[], metavar="DATASET=PATH")
    ap.add_argument("--all-judges", action="store_true")
    ap.add_argument("--boot", type=int, default=BOOT)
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
    qrels_files = dict(x.split("=", 1) for x in args.qrels_file)
    print(f"ROUND-3 PAIRS  git {b4.git_hash()}  datasets {args.dataset}")
    frames = {}
    for ds in args.dataset:
        df = fu.load_rows(ds, data_dir, qrels_files, models=None if args.all_judges else JUDGES)
        if df is not None:
            frames[ds] = df
    if args.all_judges:
        present = set().union(*(set(df.model_id.unique()) for df in frames.values()))
        JUDGES = tuple([j for j in JUDGES if j in present] + sorted(present - set(JUDGES)))
        print("judges:", ", ".join(JUDGES))
    res = report(frames, args.boot)
    if args.json:
        res.update({"git": b4.git_hash(), "datasets": list(frames), "boot": args.boot})
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, default=float)
        print(f"\n[json] {args.json}")


if __name__ == "__main__":
    main()
