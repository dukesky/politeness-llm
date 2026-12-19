"""Structure readings behind the tone effect (post hoc; nothing here is registered).

Sections:
  [C]  shift counterfactual.  Take a judge's L3 labels and move them WITHOUT looking
       at the human grade until the judge's score distribution equals the one observed
       at level l; the kappa of the moved labels minus kappa(L3) is the kappa change
       that a pure operating-point shift implies.
         M3 (threshold shift): as M2, and inside each score the labels that move are
            the ones nearest the threshold by the judge's own replicates (the pair's
            mean L3 score).
         M2 (marginal-matched): comonotone transport of the L3 score distribution onto
            each level-l paraphrase's distribution (the least movement between two
            ordered distributions), mean over the paraphrases, against the same
            quantity for the L3 paraphrases.
         M1 (mean-matched): every movable label steps one grade toward the sign of
            D(l) with one probability chosen to reproduce D(l); the envelope is the
            range over the single-boundary shifts that reproduce D(l).
       Compared with the observed dk(l) = kappa(l) - kappa(L3).
  [D]  choosing the dial level on one half of the queries and reading the realised
       kappa change on the other: the offset rule (argmin |Delta + D(l)|) against the
       level M3 implies is best (with abstention when the implied gain is a tie).
  [D2] the same choice from n = 100 / 200 labeled pairs, repeated draws (not in the
       default sections; --sections D2).
  [K]  Kitagawa decomposition of a difference in Delta between two samples into a
       grade-mix part and a conditional-bias part, per judge, query-bootstrap intervals.
  [N]  noise control: a judge that is the human grade plus symmetric latent noise
       (kappa-matched), and the same with one common shift (Delta- and kappa-matched);
       their conditional-bias profiles against the observed one.
  [B]  boundary form P(judge >= k) against P(human >= k), the reverse conditional
       E[human | judge = j] - j, and the row-normalised confusion matrix at L3.
  [W]  grade-mix sensitivity: Delta and kappa at L3 after reweighting the sample to
       another grade mix (equal mix; the mix of every other collection on the same
       scale; product23: the eligible pool).

Usage:
    python scripts/round3_structure.py --selftest
    python scripts/round3_structure.py --data-dir $DATA_DIR --dataset dl21 dl22 antique treccovid product23
    (dl19 / dl20 need human grades: ir_datasets or --qrels-file DATASET=PATH)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares
from scipy.stats import kendalltau, norm, spearmanr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from src.qrels import DATASETS, ROUND3  # noqa: E402
import batch4_correction as b4  # noqa: E402
import round3_stepc as r3  # noqa: E402
import round3_followup as fu  # noqa: E402
from round3_sign import JUDGES  # noqa: E402

LEVELS = (1, 2, 3, 4, 5)
TIE = 0.005
BOOT = 2000
SEED = 20261219
POOL_COUNTS = {"product23": r3.POOL_COUNTS_PRODUCT23}


# ═══════════════════════════════════════════════════════════════════════════
# Basics
# ═══════════════════════════════════════════════════════════════════════════

def ok_rows(d: pd.DataFrame) -> pd.DataFrame:
    return d[d.parse_ok & d.score.notna()]


def cm_of(x: pd.DataFrame, top: int) -> np.ndarray:
    """Confusion counts [human grade, judge score] on the analysis scale 0..top."""
    cm = np.zeros((top + 1, top + 1))
    np.add.at(cm, (x.human.to_numpy(dtype=int), x.score.to_numpy(dtype=int)), 1.0)
    return cm


def kappa_cm(cm: np.ndarray) -> float:
    """Linear-weighted Cohen kappa of a K x K matrix (rows human, columns judge)."""
    k = cm.shape[0]
    w = np.abs(np.subtract.outer(np.arange(k), np.arange(k))).astype(float)
    o = cm / cm.sum()
    e = np.outer(o.sum(axis=1), o.sum(axis=0))
    den = float((w * e).sum())
    return float("nan") if den == 0 else 1.0 - float((w * o).sum()) / den


def delta_cm(cm: np.ndarray) -> float:
    k = cm.shape[0]
    g = np.arange(k)
    return float((cm * (g[None, :] - g[:, None])).sum() / cm.sum())


def short(j: str) -> str:
    return j.split("/")[1]


# ═══════════════════════════════════════════════════════════════════════════
# [C] grade-blind shift counterfactual
# ═══════════════════════════════════════════════════════════════════════════

def comonotone(m_from: np.ndarray, m_to: np.ndarray) -> np.ndarray:
    """Coupling C[s, s'] of two distributions on ordered grades with the least movement
    (north-west corner rule); rows sum to m_from, columns to m_to."""
    k = len(m_from)
    a, b = m_from.astype(float).copy(), m_to.astype(float).copy()
    c = np.zeros((k, k))
    i = j = 0
    while i < k and j < k:
        x = min(a[i], b[j])
        c[i, j] += x
        a[i] -= x
        b[j] -= x
        if a[i] <= 1e-15:
            i += 1
        elif b[j] <= 1e-15:
            j += 1
    return c


def transition(m_from: np.ndarray, m_to: np.ndarray) -> np.ndarray:
    """Row-stochastic T[s, s']: where a label s goes, the same for every human grade."""
    c = comonotone(m_from, m_to)
    t = np.eye(len(m_from))
    for s in range(len(m_from)):
        if m_from[s] > 0:
            t[s] = c[s] / m_from[s]
    return t


def t_uniform(m: np.ndarray, shift: float) -> np.ndarray:
    """Every label that can move steps one grade in the direction of ``shift`` with one
    probability q; q reproduces the mean shift (capped at 1)."""
    k = len(m)
    t = np.eye(k)
    if shift == 0:
        return t
    up = shift > 0
    movable = 1.0 - (m[k - 1] if up else m[0])
    q = min(1.0, abs(shift) / movable) if movable > 0 else 0.0
    for s in range(k):
        s2 = s + 1 if up else s - 1
        if 0 <= s2 < k:
            t[s, s] = 1 - q
            t[s, s2] = q
    return t


def t_boundary(m: np.ndarray, shift: float, b: int):
    """Only the boundary between grades b and b+1 moves; None when it cannot carry the shift."""
    k = len(m)
    t = np.eye(k)
    src, dst = (b, b + 1) if shift > 0 else (b + 1, b)
    if m[src] <= 0 or abs(shift) > m[src]:
        return None
    f = abs(shift) / m[src]
    t[src, src] = 1 - f
    t[src, dst] = f
    return t


def fold_columns(cm_raw: np.ndarray, fold) -> np.ndarray:
    """[human, raw score 0..3] -> [human, analysis-scale score]; ``fold`` None keeps the raw scale."""
    if fold is None:
        return cm_raw
    out = np.zeros((cm_raw.shape[0], max(fold) + 1))
    for s_raw, s in enumerate(fold):
        out[:, s] += cm_raw[:, s_raw]
    return out


class LatentOrder:
    """The L3 labels of one judge, ordered inside each raw score by the pair's mean L3 score
    (the judge's own replicates; the human grade is not used to order them)."""

    def __init__(self, raw: np.ndarray, human: np.ndarray, z: np.ndarray, top: int):
        self.top = top
        self.groups = {}
        for s in range(4):
            sel = raw == s
            if not sel.any():
                continue
            zs, inv = np.unique(z[sel], return_inverse=True)          # ascending latent
            hist = np.zeros((len(zs), top + 1))
            np.add.at(hist, (inv, human[sel]), 1.0)
            hi = np.cumsum(hist.sum(axis=1)) / sel.sum()
            self.groups[s] = (np.concatenate([[0.0], hi[:-1]]), hi, hist)

    def moved(self, t: np.ndarray) -> np.ndarray:
        """[human, raw score] after the transition t, with the lowest-latent labels of each
        score taking the lowest destinations (a threshold shift on the judge's own ordering)."""
        cm = np.zeros((self.top + 1, 4))
        for s, (lo, hi, hist) in self.groups.items():
            edges = np.concatenate([[0.0], np.cumsum(t[s])])
            for dest in range(4):
                a, b = edges[dest], edges[dest + 1]
                if b - a <= 1e-15:
                    continue
                ov = np.clip(np.minimum(hi, b) - np.maximum(lo, a), 0.0, None) / (hi - lo)
                cm[:, dest] += (ov[:, None] * hist).sum(axis=0)
        return cm


def counterfactual(d: pd.DataFrame, top: int, fold=None) -> list:
    """Cells of one judge.  M2 and M3 move the RAW 0-3 labels (the scale the judge answers on)
    and fold afterwards; M1 works on the analysis scale, where D(l) is defined."""
    ok = ok_rows(d)
    if "score_raw" not in ok.columns:
        ok = ok.assign(score_raw=ok.score)
    l3 = ok[ok.politeness_level == 3]
    raw3 = l3.score_raw.to_numpy(dtype=int)
    h3 = l3.human.to_numpy(dtype=int)
    z3 = l3.groupby(["qid", "docid"]).score_raw.transform("mean").to_numpy(dtype=float)
    cm3r = np.zeros((top + 1, 4))
    np.add.at(cm3r, (h3, raw3), 1.0)
    m3r = cm3r.sum(axis=0) / cm3r.sum()
    latent = LatentOrder(raw3, h3, z3, top)
    cm3 = fold_columns(cm3r, fold)
    m3 = cm3.sum(axis=0) / cm3.sum()
    k3 = kappa_cm(cm3)
    kobs = r3.level_kappas(d)
    delta, D = r3.delta_and_D(d)
    grades = np.arange(top + 1)

    def moved(level):
        """Mean over the level's paraphrases of kappa(L3 matrix moved onto that paraphrase's raw
        score distribution): blind to the grade (M2) and along the latent order (M3).  At level 3
        this is the reference of the same convention."""
        blind, ordered = [], []
        for _, g in ok[ok.politeness_level == level].groupby("prompt_id"):
            mp = np.bincount(g.score_raw.to_numpy(dtype=int), minlength=4) / len(g)
            t = transition(m3r, mp)
            blind.append(kappa_cm(fold_columns(cm3r @ t, fold)))
            ordered.append(kappa_cm(fold_columns(latent.moved(t), fold)))
        return float(np.mean(blind)), float(np.mean(ordered))

    ref = moved(3)
    out = []
    for l in (1, 2, 4, 5):
        mv = moved(l)
        tu = t_uniform(m3, D[l])
        env = [kappa_cm(cm3 @ t) - k3 for t in (t_boundary(m3, D[l], b) for b in range(top))
               if t is not None]
        out.append({"judge": d.model_id.iloc[0], "level": l, "delta": delta, "D": D[l],
                    "k3": kobs[3], "obs": kobs[l] - kobs[3], "m2": mv[0] - ref[0], "m3": mv[1] - ref[1],
                    "m1": kappa_cm(cm3 @ tu) - k3,
                    "m1_shift": float(((m3 @ tu) * grades).sum() - (m3 * grades).sum()),
                    "lo": min(env) if env else float("nan"),
                    "hi": max(env) if env else float("nan"),
                    "A": abs(delta + D[l]) - abs(delta)})
    return out


def fit_stats(cells: list, key: str) -> dict:
    obs = np.array([c["obs"] for c in cells])
    imp = np.array([c[key] for c in cells])
    both = (np.abs(obs) >= TIE) & (np.abs(imp) >= TIE)
    return {"n": len(cells), "rho": float(spearmanr(imp, obs)[0]),
            "r": float(np.corrcoef(imp, obs)[0, 1]),
            "slope": float((imp * obs).sum() / (imp * imp).sum()),
            "share": float(1 - ((obs - imp) ** 2).sum() / (obs ** 2).sum()),
            "mae": float(np.abs(obs - imp).mean()),
            "med_obs": float(np.median(np.abs(obs))), "med_imp": float(np.median(np.abs(imp))),
            "sign_n": int(both.sum()),
            "sign_ok": int((np.sign(obs[both]) == np.sign(imp[both])).sum()),
            "tie_imp": int((np.abs(imp) < TIE).sum()), "tie_obs": int((np.abs(obs) < TIE).sum()),
            "tie_both": int(((np.abs(imp) < TIE) & (np.abs(obs) < TIE)).sum())}


def print_fit(label: str, cells: list) -> None:
    for key, name in (("m3", "M3 threshold shift"), ("m2", "M2 grade-blind"), ("m1", "M1 mean-matched")):
        s = fit_stats(cells, key)
        print(f"    {label:<28} {name:<20} cells {s['n']:>3}  rho {s['rho']:+.3f}  r {s['r']:+.3f}  "
              f"slope(obs on implied) {s['slope']:.2f}  share of Σobs² reproduced {s['share']:+.2f}  "
              f"MAE {s['mae']:.4f}  median |implied| {s['med_imp']:.4f} vs |obs| {s['med_obs']:.4f}  "
              f"sign {s['sign_ok']}/{s['sign_n']}  ties implied {s['tie_imp']} observed {s['tie_obs']} both {s['tie_both']}")


def section_C(frames: dict) -> dict:
    print("\n" + "=" * 110)
    print("[C] shift counterfactual: the κ change implied by moving the judge's L3 labels, without looking at")
    print("    the human grade, until the score distribution of level l is reproduced.  M3: inside each score the")
    print("    labels move in the order of the pair's mean L3 score (a threshold shift on the judge's own")
    print("    ordering).  M2: the labels that move are drawn at random inside each score (grade-blind).")
    print("    M1: one step probability for every label, matched to the mean D(l) only.")
    print("    obs = κ(l) − κ(L3), paraphrase-mean κ.  M2: the pooled L3 matrix moved onto each paraphrase's score")
    print("    distribution, mean over the level's paraphrases, minus the same quantity for the L3 paraphrases.")
    print("    M1: κ(moved pooled L3 matrix) − κ(pooled L3 matrix).")
    print("    obs − M3 is what the level changes beyond a threshold shift.")
    print("=" * 110)
    allc = {}
    for ds, df in frames.items():
        for fold in fu.folds_of(ds):
            x = fu.refold(df, ds, fold)
            top = int(x.human.max())
            cells = []
            for j in JUDGES:
                d = x[x.model_id == j]
                if not d.empty:
                    cells += counterfactual(d, top, r3.fold_tuple(ds, fold or "primary"))
            if not cells:
                continue
            name = fu.tag(ds, fold)
            allc[name] = cells
            print(f"\n  {name}")
            print(f"    {'judge':<22} {'lvl':>3} {'Δ':>8} {'D(l)':>8} {'obs dk':>8} {'M3':>8} {'M2':>8} {'M1':>8} "
                  f"{'M1 envelope':>20} {'obs−M3':>8} {'obs−M2':>8}")
            for c in cells:
                assert abs(c["m1_shift"] - c["D"]) < 1e-9 or abs(c["D"]) > 0.9
                print(f"    {short(c['judge']):<22} L{c['level']:<2} {c['delta']:>+8.4f} {c['D']:>+8.4f} "
                      f"{c['obs']:>+8.4f} {c['m3']:>+8.4f} {c['m2']:>+8.4f} {c['m1']:>+8.4f} "
                      f"[{c['lo']:>+8.4f}, {c['hi']:>+8.4f}] {c['obs'] - c['m3']:>+8.4f} {c['obs'] - c['m2']:>+8.4f}")
    print("\n  implied against observed")
    for name, cells in allc.items():
        print_fit(name, cells)
    prim = {n: c for n, c in allc.items() if not n.endswith("/robust")}
    if len(prim) > 1:
        print_fit("all collections (primary)", [c for cells in prim.values() for c in cells])
    print("\n  per judge over the collections above (primary), M3")
    for j in JUDGES:
        cells = [c for cs in prim.values() for c in cs if c["judge"] == j]
        if cells:
            s = fit_stats(cells, "m3")
            print(f"    {short(j):<22} cells {s['n']:>3}  rho {s['rho']:+.3f}  slope {s['slope']:.2f}  "
                  f"share {s['share']:+.2f}  median |implied| {s['med_imp']:.4f} vs |obs| {s['med_obs']:.4f}  "
                  f"sign {s['sign_ok']}/{s['sign_n']}")
    return allc


# ═══════════════════════════════════════════════════════════════════════════
# [D] choosing the dial level
# ═══════════════════════════════════════════════════════════════════════════

def dial_choices(fit: pd.DataFrame, top: int, fold) -> dict:
    """Levels chosen on the fit rows.  'offset': the level minimising |Δ + D(l)| (the rule of
    batch4_correction.best_level).  'shift': the level with the largest κ change implied by the
    threshold-shift model M3, kept only when that change reaches the tie band; otherwise L3."""
    delta, D = r3.delta_and_D(fit)
    cells = {c["level"]: c["m3"] for c in counterfactual(fit, top, fold)}
    best = max(cells, key=lambda l: (cells[l], -l))
    return {"offset": b4.best_level(delta, D), "shift": best if cells[best] >= TIE else 3,
            "implied": cells}


def dial_crossfit(d: pd.DataFrame, ds: str, top: int, fold) -> dict:
    """Two-fold query-disjoint cross-fit (the folds of batch4_correction): choose on one half,
    read the realised κ change on the other, swap, average."""
    half = d.qid.astype(str).map(lambda q: b4.fold_of(ds, q, 42)).to_numpy()
    out = {"offset": [], "shift": [], "oracle": [], "levels": [], "implied": [], "k3": []}
    for f in (0, 1):
        fit, ev = d[half == f], d[half != f]
        ch = dial_choices(fit, top, fold)
        k = r3.level_kappas(ev)
        dk = {l: k[l] - k[3] for l in LEVELS}
        out["offset"].append(dk[ch["offset"]])
        out["shift"].append(dk[ch["shift"]])
        out["oracle"].append(max(dk.values()))
        out["levels"].append((ch["offset"], ch["shift"], max(dk, key=dk.get)))
        out["implied"].append(ch["implied"].get(ch["shift"], 0.0))
        out["k3"].append(k[3])
    return {k: (float(np.mean(v)) if k != "levels" else v) for k, v in out.items()}


def section_D(frames: dict) -> list:
    print("\n" + "=" * 110)
    print("[D] choosing the dial level, two-fold query-disjoint cross-fit; realised κ change on the held-out half.")
    print("    offset rule: argmin |Δ + D(l)|.  shift rule: the level with the largest κ change implied by M3 on")
    print(f"    the fit half, used only when that change is at least {TIE}; otherwise the neutral level (abstain).")
    print("    oracle: the best level of the held-out half itself.  levels: offset / shift / oracle per half.")
    print("=" * 110)
    rows, out = [], []
    for ds, df in frames.items():
        for fold in fu.folds_of(ds):
            x = fu.refold(df, ds, fold)
            top = int(x.human.max())
            name = fu.tag(ds, fold)
            print(f"\n  {name}")
            print(f"    {'judge':<22} {'κ(L3)':>7} {'offset rule':>12} {'shift rule':>11} {'implied':>8} {'oracle':>8}   levels")
            for j in JUDGES:
                d = x[x.model_id == j]
                if d.empty:
                    continue
                r = dial_crossfit(d, ds, top, r3.fold_tuple(ds, fold or "primary"))
                rows.append((name, j, r))
                out.append({"collection": name, "judge": j, **{k: v for k, v in r.items() if k != "levels"},
                            "levels": [list(map(int, t)) for t in r["levels"]]})
                lv = "; ".join(f"L{a} / L{b} / L{c}" for a, b, c in r["levels"])
                print(f"    {short(j):<22} {r['k3']:>7.4f} {r['offset']:>+12.4f} {r['shift']:>+11.4f} {r['implied']:>+8.4f} "
                      f"{r['oracle']:>+8.4f}   {lv}")
    print("\n  summary (held-out κ change; helps: > +0.005, hurts: < −0.005)")
    names = list(dict.fromkeys(n for n, _, _ in rows))
    for label, sel in [(n, [r for m, _, r in rows if m == n]) for n in names] + \
                      [("all (primary folds)", [r for m, _, r in rows if not m.endswith("/robust")])]:
        for rule in ("offset", "shift", "oracle"):
            v = np.array([r[rule] for r in sel])
            print(f"    {label:<22} {rule:<7} mean {v.mean():+.4f}  helps {int((v > TIE).sum())}  "
                  f"hurts {int((v < -TIE).sum())}  of {len(v)}   min {v.min():+.4f}  max {v.max():+.4f}")
    return out


class DialSampler:
    """One judge on one collection, prepared for repeated small calibration draws.
    Labeled: the L3 judgments of the n drawn pairs (human grade known).  Unlabeled and free: the
    judge's score distributions at every level over all pairs, which give the transitions."""

    def __init__(self, d: pd.DataFrame, top: int, fold):
        self.top, self.fold = top, fold
        ok = ok_rows(d)
        if "score_raw" not in ok.columns:
            ok = ok.assign(score_raw=ok.score)
        key = ok.qid.astype(str) + "|" + ok.docid.astype(str)
        codes, uniq = pd.factorize(key)
        self.ok = ok.assign(pair=codes)
        qcodes, _ = pd.factorize(ok.qid.astype(str))
        self.n_queries = int(qcodes.max()) + 1
        pq = pd.DataFrame({"pair": codes, "q": qcodes}).drop_duplicates("pair").sort_values("pair")
        self.pair_q = pq.q.to_numpy()
        self.query_pairs = [np.sort(pq.pair[pq.q == q].to_numpy()) for q in range(self.n_queries)]
        self.n_pairs = len(uniq)
        l3 = self.ok[self.ok.politeness_level == 3]
        self.l3_pair = l3.pair.to_numpy()
        self.l3_raw = l3.score_raw.to_numpy(dtype=int)
        self.l3_h = l3.human.to_numpy(dtype=int)
        self.l3_z = l3.groupby("pair").score_raw.transform("mean").to_numpy(dtype=float)
        m3 = np.bincount(self.l3_raw, minlength=4) / len(l3)
        self.trans = {l: [transition(m3, np.bincount(g.score_raw.to_numpy(dtype=int), minlength=4) / len(g))
                          for _, g in self.ok[self.ok.politeness_level == l].groupby("prompt_id")]
                      for l in LEVELS}
        # per-pair sums for the offset rule: score sum and count by level, human grade
        self.cnt = np.zeros((self.n_pairs, 6))
        self.sum = np.zeros((self.n_pairs, 6))
        np.add.at(self.cnt, (codes, ok.politeness_level.to_numpy(dtype=int)), 1.0)
        np.add.at(self.sum, (codes, ok.politeness_level.to_numpy(dtype=int)), ok.score.to_numpy(dtype=float))
        self.pair_h = np.zeros(self.n_pairs)
        self.pair_h[codes] = ok.human.to_numpy(dtype=float)
        # per-query confusion counts by paraphrase, analysis scale, for the held-out kappa
        variants = sorted(ok.prompt_id.unique())
        vi = {v: i for i, v in enumerate(variants)}
        lvl = ok.drop_duplicates("prompt_id").set_index("prompt_id").politeness_level.astype(int)
        self.by_level = {l: [vi[v] for v in variants if lvl[v] == l] for l in LEVELS}
        self.cm = np.zeros((self.n_queries, len(variants), top + 1, top + 1))
        np.add.at(self.cm, (qcodes, ok.prompt_id.map(vi).to_numpy(), ok.human.to_numpy(dtype=int),
                            ok.score.to_numpy(dtype=int)), 1.0)
        # the same counts per pair, for the direct rule (kappa of each level on the labeled pairs)
        self.cm_pair = np.zeros((self.n_pairs, len(variants), top + 1, top + 1), dtype=np.float32)
        np.add.at(self.cm_pair, (codes, ok.prompt_id.map(vi).to_numpy(), ok.human.to_numpy(dtype=int),
                                 ok.score.to_numpy(dtype=int)), 1.0)

    def draw(self, n: int, rng) -> np.ndarray:
        """n distinct pairs, collected query by query (the last query is cut)."""
        chosen: list = []
        for q in rng.permutation(self.n_queries):
            chosen.extend(self.query_pairs[q][: n - len(chosen)])
            if len(chosen) >= n:
                break
        return np.asarray(chosen)

    def choose(self, pairs: np.ndarray) -> dict:
        cnt, tot = self.cnt[pairs].sum(axis=0), self.sum[pairs].sum(axis=0)
        means = {l: tot[l] / cnt[l] for l in LEVELS}
        delta = means[3] - self.pair_h[pairs].mean()
        offset = b4.best_level(delta, {l: means[l] - means[3] for l in LEVELS})
        sel = np.isin(self.l3_pair, pairs)
        latent = LatentOrder(self.l3_raw[sel], self.l3_h[sel], self.l3_z[sel], self.top)
        imp = {l: float(np.mean([kappa_cm(fold_columns(latent.moved(t), self.fold)) for t in self.trans[l]]))
               for l in LEVELS}
        imp = {l: imp[l] - imp[3] for l in (1, 2, 4, 5)}
        best = max(imp, key=lambda l: (imp[l], -l))
        # direct rule: the level whose kappa on the labeled pairs themselves is highest,
        # with the same abstention band (it needs the judge's labels at every level on those pairs)
        tot = self.cm_pair[pairs].sum(axis=0).astype(float)
        kc = {l: float(np.mean([kappa_cm(tot[v]) for v in self.by_level[l]])) for l in LEVELS}
        gain = {l: kc[l] - kc[3] for l in (1, 2, 4, 5)}
        bd = max(gain, key=lambda l: (gain[l], -l))
        return {"offset": offset, "shift": best if imp[best] >= TIE else 3,
                "direct": bd if gain[bd] >= TIE else 3}

    def heldout_dk(self, pairs: np.ndarray) -> dict:
        qmask = np.ones(self.n_queries, dtype=bool)
        qmask[np.unique(self.pair_q[pairs])] = False
        tot = self.cm[qmask].sum(axis=0)
        k = {l: float(np.mean([kappa_cm(tot[v]) for v in self.by_level[l]])) for l in LEVELS}
        return {l: k[l] - k[3] for l in LEVELS}


def section_D2(frames: dict, draws: int, sizes=(100, 200)) -> list:
    out = []
    print("\n" + "=" * 110)
    print(f"[D2] choosing the dial level from n labeled pairs ({draws} draws per cell, pairs drawn query by query).")
    print("     Labeled: the L3 judgments of the n pairs.  The transitions of the shift rule come from the judge's")
    print("     score distributions over all pairs (no labels).  Realised κ change on the queries not drawn.")
    print("     use: share of draws in which the rule leaves the neutral level.")
    print("     direct: the level with the highest κ on the labeled pairs themselves, same abstention band")
    print("     (mean, use, P(<−.005), P(>+.005)); it needs the judge's labels at every level on those pairs.")
    print("=" * 110)
    rows = []
    for ds, df in frames.items():
        for fold in fu.folds_of(ds):
            x = fu.refold(df, ds, fold)
            top = int(x.human.max())
            name = fu.tag(ds, fold)
            print(f"\n  {name}")
            print(f"    {'judge':<22} {'n':>4}   {'offset: mean':>12} {'use':>5} {'P(<−.005)':>9} {'P(>+.005)':>9}   "
                  f"{'shift: mean':>12} {'use':>5} {'P(<−.005)':>9} {'P(>+.005)':>9}   {'oracle':>8}")
            for j in JUDGES:
                d = x[x.model_id == j]
                if d.empty:
                    continue
                sm = DialSampler(d, top, r3.fold_tuple(ds, fold or "primary"))
                for n in sizes:
                    rng = np.random.default_rng(SEED + 1000 * n + JUDGES.index(j))
                    res = {"offset": [], "shift": [], "direct": [], "oracle": [],
                           "use_offset": [], "use_shift": [], "use_direct": []}
                    for _ in range(draws):
                        pairs = sm.draw(n, rng)
                        ch, dk = sm.choose(pairs), sm.heldout_dk(pairs)
                        res["offset"].append(dk[ch["offset"]])
                        res["shift"].append(dk[ch["shift"]])
                        res["direct"].append(dk[ch["direct"]])
                        res["oracle"].append(max(dk.values()))
                        res["use_offset"].append(ch["offset"] != 3)
                        res["use_shift"].append(ch["shift"] != 3)
                        res["use_direct"].append(ch["direct"] != 3)
                    r = {k: np.asarray(v, dtype=float) for k, v in res.items()}
                    rows.append((name, j, n, r))
                    out.append({"collection": name, "judge": j, "n": n,
                                **{f"{k}_mean": float(r[k].mean()) for k in ("offset", "shift", "direct", "oracle")},
                                **{f"{k}_lo": float(np.percentile(r[k], 2.5)) for k in ("offset", "shift", "direct")},
                                **{f"{k}_hi": float(np.percentile(r[k], 97.5)) for k in ("offset", "shift", "direct")},
                                **{f"{k}_hurt": float((r[k] < -TIE).mean()) for k in ("offset", "shift", "direct")},
                                **{f"{k}_help": float((r[k] > TIE).mean()) for k in ("offset", "shift", "direct")},
                                "use_offset": float(r["use_offset"].mean()),
                                "use_shift": float(r["use_shift"].mean()),
                                "use_direct": float(r["use_direct"].mean())})
                    print(f"    {short(j):<22} {n:>4}   {r['offset'].mean():>+12.4f} {r['use_offset'].mean():>5.2f} "
                          f"{(r['offset'] < -TIE).mean():>9.2f} {(r['offset'] > TIE).mean():>9.2f}   "
                          f"{r['shift'].mean():>+12.4f} {r['use_shift'].mean():>5.2f} "
                          f"{(r['shift'] < -TIE).mean():>9.2f} {(r['shift'] > TIE).mean():>9.2f}   {r['oracle'].mean():>+8.4f}"
                          f"   direct: {r['direct'].mean():>+8.4f} {r['use_direct'].mean():>5.2f} "
                          f"{(r['direct'] < -TIE).mean():>5.2f} {(r['direct'] > TIE).mean():>5.2f}")
    print("\n  summary over judges (mean of the per-cell means; cells whose mean change is > +0.005 / < −0.005)")
    names = list(dict.fromkeys(m for m, _, _, _ in rows))
    for n in sizes:
        for label, sel in [(m, [r for mm, _, nn, r in rows if mm == m and nn == n]) for m in names] + \
                          [("all (primary folds)", [r for mm, _, nn, r in rows if nn == n and not mm.endswith("/robust")])]:
            line = f"    n={n:<4} {label:<22}"
            for rule in ("offset", "shift", "direct", "oracle"):
                v = np.array([r[rule].mean() for r in sel])
                line += f"  {rule}: mean {v.mean():+.4f} helps {int((v > TIE).sum())} hurts {int((v < -TIE).sum())} of {len(v)}"
                if rule != "oracle":
                    line += f" P(draw<−.005) {np.mean([(r[rule] < -TIE).mean() for r in sel]):.3f}"
            print(line)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# [K] Kitagawa decomposition
# ═══════════════════════════════════════════════════════════════════════════

def query_tables(d: pd.DataFrame, top: int) -> dict:
    """Per-query sums: pair counts by grade; L3 parse_ok row counts and (score − grade) sums by grade."""
    pairs = d.drop_duplicates(["qid", "docid"])
    qids = sorted(pairs.qid.astype(str).unique())
    qi = {q: i for i, q in enumerate(qids)}
    npair = np.zeros((len(qids), top + 1))
    np.add.at(npair, (pairs.qid.astype(str).map(qi).to_numpy(), pairs.human.to_numpy(dtype=int)), 1.0)
    l3 = ok_rows(d)
    l3 = l3[l3.politeness_level == 3]
    q = l3.qid.astype(str).map(qi).to_numpy()
    h = l3.human.to_numpy(dtype=int)
    n = np.zeros_like(npair)
    s = np.zeros_like(npair)
    np.add.at(n, (q, h), 1.0)
    np.add.at(s, (q, h), l3.score.to_numpy(dtype=float) - h)
    return {"npair": npair, "n": n, "s": s}


def mix_bias(t: dict, w=None) -> tuple:
    """(p_g, b_g) from per-query tables, optionally with bootstrap weights w (B x queries)."""
    if w is None:
        w = np.ones((1, t["npair"].shape[0]))
    p = w @ t["npair"]
    p = p / p.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (w @ t["s"]) / (w @ t["n"])
    return p, np.nan_to_num(b)


def kitagawa(pa, ba, pb, bb) -> tuple:
    """Delta_A − Delta_B = mix part + bias part (symmetric weights)."""
    mix = ((pa - pb) * (ba + bb) / 2).sum(axis=-1)
    bias = ((ba - bb) * (pa + pb) / 2).sum(axis=-1)
    return mix, bias


def boot_weights(nq: int, rng) -> np.ndarray:
    return rng.multinomial(nq, np.full(nq, 1.0 / nq), size=BOOT).astype(float)


def decompose(ta: dict, tb: dict, seed: int, same_queries: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    pa, ba = mix_bias(ta)
    pb, bb = mix_bias(tb)
    mix, bias = kitagawa(pa, ba, pb, bb)
    wa = boot_weights(ta["npair"].shape[0], rng)
    wb = wa if same_queries else boot_weights(tb["npair"].shape[0], rng)
    pab, bab = mix_bias(ta, wa)
    pbb, bbb = mix_bias(tb, wb)
    mixb, biasb = kitagawa(pab, bab, pbb, bbb)
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))  # noqa: E731
    return {"da": float((pa * ba).sum()), "db": float((pb * bb).sum()),
            "a_bias_b_mix": float((pb * ba).sum()), "b_bias_a_mix": float((pa * bb).sum()),
            "mix": float(mix[0]), "bias": float(bias[0]), "mix_ci": ci(mixb), "bias_ci": ci(biasb),
            "total_ci": ci(mixb + biasb)}


K_ROWS: list = []


def print_kitagawa(label_a: str, label_b: str, rows: list) -> None:
    K_ROWS.extend({"a": label_a, "b": label_b, "judge": j, **r} for j, r in rows)
    print(f"\n  {label_a} − {label_b}")
    print(f"    {'judge':<22} {'Δ_A':>8} {'Δ_B':>8} {'A−B':>8} {'[95%]':>20}   {'mix part':>9} {'[95%]':>20}   "
          f"{'bias part':>9} {'[95%]':>20}   {'b_A on mix_B':>12} {'b_B on mix_A':>12}")
    for j, r in rows:
        print(f"    {short(j):<22} {r['da']:>+8.4f} {r['db']:>+8.4f} {r['da'] - r['db']:>+8.4f} "
              f"[{r['total_ci'][0]:>+8.4f}, {r['total_ci'][1]:>+8.4f}]   {r['mix']:>+9.4f} "
              f"[{r['mix_ci'][0]:>+8.4f}, {r['mix_ci'][1]:>+8.4f}]   {r['bias']:>+9.4f} "
              f"[{r['bias_ci'][0]:>+8.4f}, {r['bias_ci'][1]:>+8.4f}]   {r['a_bias_b_mix']:>+12.4f} {r['b_bias_a_mix']:>+12.4f}")


def section_K(frames: dict) -> None:
    print("\n" + "=" * 110)
    print("[K] Kitagawa decomposition of Δ_A − Δ_B (Δ = Σ_g p_g b_g at L3):")
    print("    mix part  = Σ_g (p_A − p_B)(b_A + b_B)/2   what the different grade mix contributes")
    print("    bias part = Σ_g (b_A − b_B)(p_A + p_B)/2   what the different conditional bias contributes")
    print(f"    intervals: query bootstrap, B = {BOOT}, queries resampled within each sample.")
    print("=" * 110)
    names = list(frames)
    tabs = {}
    for ds in names:
        top = int(frames[ds].human.max())
        tabs[ds] = {j: query_tables(frames[ds][frames[ds].model_id == j], top)
                    for j in JUDGES if (frames[ds].model_id == j).any()}
    for ia, a in enumerate(names):
        for b in names[ia + 1:]:
            if frames[a].human.max() != frames[b].human.max():
                continue
            rows = [(j, decompose(tabs[a][j], tabs[b][j], SEED + JUDGES.index(j)))
                    for j in JUDGES if j in tabs[a] and j in tabs[b]]
            print_kitagawa(a, b, rows)
    if "product23" in frames:
        df = frames["product23"]
        if "title_only" in df.columns and df.title_only.any():
            rows = []
            for j in JUDGES:
                d = df[df.model_id == j]
                if d.empty:
                    continue
                rows.append((j, decompose(query_tables(d[d.title_only], 3), query_tables(d[~d.title_only], 3),
                                          SEED + JUDGES.index(j))))
            print_kitagawa("product23 title-only", "product23 with text", rows)


# ═══════════════════════════════════════════════════════════════════════════
# [N] noise control
# ═══════════════════════════════════════════════════════════════════════════

def noisy_judge(top: int, mu: float, sigma: float) -> np.ndarray:
    """P[h, s] of a judge that reports the human grade plus mu plus N(0, sigma²), rounded to 0..top."""
    cuts = np.concatenate([[-np.inf], np.arange(top) + 0.5, [np.inf]])
    h = np.arange(top + 1)[:, None]
    cdf = norm.cdf((cuts[None, :] - h - mu) / sigma)
    return np.diff(cdf, axis=1)


def noise_fit(cm3: np.ndarray) -> dict:
    top = cm3.shape[0] - 1
    ph = cm3.sum(axis=1) / cm3.sum()
    grades = np.arange(top + 1)
    k_obs, d_obs = kappa_cm(cm3), delta_cm(cm3)
    b_obs = (cm3 * grades[None, :]).sum(axis=1) / cm3.sum(axis=1) - grades

    def model(mu, sigma):
        P = noisy_judge(top, mu, sigma)
        cm = ph[:, None] * P
        return kappa_cm(cm), delta_cm(cm), (P * grades[None, :]).sum(axis=1) - grades

    s0 = brentq(lambda s: model(0.0, s)[0] - k_obs, 0.05, 20.0)
    k0, d0, b0 = model(0.0, s0)
    sol = least_squares(lambda v: [model(v[0], np.exp(v[1]))[0] - k_obs,
                                   model(v[0], np.exp(v[1]))[1] - d_obs],
                        x0=[d_obs, np.log(s0)], xtol=1e-12, ftol=1e-12)
    mu1, s1 = float(sol.x[0]), float(np.exp(sol.x[1]))
    k1, d1, b1 = model(mu1, s1)
    return {"kappa": k_obs, "delta": d_obs, "b_obs": b_obs, "ph": ph,
            "sigma0": s0, "delta0": d0, "b0": b0,
            "mu1": mu1, "sigma1": s1, "kappa1": k1, "delta1": d1, "b1": b1,
            "rmse0": float(np.sqrt((ph * (b_obs - b0) ** 2).sum())),
            "rmse1": float(np.sqrt((ph * (b_obs - b1) ** 2).sum()))}


def section_N(frames: dict) -> list:
    out = []
    print("\n" + "=" * 110)
    print("[N] noise control at L3.  N0: judge = human grade + N(0, σ²) rounded to the scale, σ set so that κ")
    print("    equals the judge's (no shift: any conditional bias comes from the bounded scale alone).")
    print("    N1: the same with one common shift μ, (μ, σ) set so that Δ and κ both equal the judge's.")
    print("    b = E[judge | human = g] − g.  rmse: grade-mix-weighted distance between the observed and the")
    print("    model profile.  obs − N1 shows where the judge departs from 'one shift plus noise'.")
    print("=" * 110)
    for ds, df in frames.items():
        for fold in fu.folds_of(ds):
            x = fu.refold(df, ds, fold)
            top = int(x.human.max())
            print(f"\n  {fu.tag(ds, fold)}")
            f = lambda v: " ".join(f"{u:+.2f}" for u in v)  # noqa: E731
            print(f"    {'judge':<22} {'κ':>6} {'Δ':>7}  {'b observed':<24} {'σ0':>5} {'Δ(N0)':>7} {'b under N0':<24} {'rmse0':>6}"
                  f"  {'μ':>6} {'σ1':>5} {'b under N1':<24} {'rmse1':>6}  obs − N1")
            for j in JUDGES:
                d = ok_rows(x[x.model_id == j])
                if d.empty:
                    continue
                r = noise_fit(cm_of(d[d.politeness_level == 3], top))
                out.append({"collection": fu.tag(ds, fold), "judge": j,
                            **{k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in r.items()}})
                print(f"    {short(j):<22} {r['kappa']:>6.3f} {r['delta']:>+7.3f}  {f(r['b_obs']):<24} {r['sigma0']:>5.2f} "
                      f"{r['delta0']:>+7.3f} {f(r['b0']):<24} {r['rmse0']:>6.3f}  {r['mu1']:>+6.2f} {r['sigma1']:>5.2f} "
                      f"{f(r['b1']):<24} {r['rmse1']:>6.3f}  {f(r['b_obs'] - r['b1'])}")
    return out


# ═══════════════════════════════════════════════════════════════════════════
# [B] boundary form, reverse conditional, confusion matrix
# ═══════════════════════════════════════════════════════════════════════════

def section_B(frames: dict) -> None:
    print("\n" + "=" * 110)
    print("[B] L3, pooled paraphrases.  Boundaries: P(judge ≥ k) / P(human ≥ k) for k = 1..top.")
    print("    Reverse conditional: E[human | judge = j] − j with the share of labels at j.")
    print("    Rows of P(judge = s | human = g) follow.")
    print("=" * 110)
    for ds, df in frames.items():
        for fold in fu.folds_of(ds):
            x = fu.refold(df, ds, fold)
            top = int(x.human.max())
            g = np.arange(top + 1)
            print(f"\n  {fu.tag(ds, fold)}")
            for j in JUDGES:
                d = ok_rows(x[x.model_id == j])
                if d.empty:
                    continue
                cm = cm_of(d[d.politeness_level == 3], top)
                o = cm / cm.sum()
                pj, ph = o.sum(axis=0), o.sum(axis=1)
                ge = "  ".join(f"k={k}: {pj[k:].sum():.3f}/{ph[k:].sum():.3f}" for k in range(1, top + 1))
                with np.errstate(invalid="ignore", divide="ignore"):
                    rev = (o * g[:, None]).sum(axis=0) / pj - g
                rv = "  ".join(f"j={s}: {rev[s]:+.2f} ({pj[s]:.2f})" for s in range(top + 1))
                rows = " | ".join(f"g={h}: " + " ".join(f"{v:.2f}" for v in cm[h] / cm[h].sum())
                                  for h in range(top + 1))
                print(f"    {short(j):<22} ≥k judge/human  {ge}")
                print(f"    {'':<22} reverse         {rv}")
                print(f"    {'':<22} P(s | g)        {rows}")


# ═══════════════════════════════════════════════════════════════════════════
# [W] grade-mix sensitivity
# ═══════════════════════════════════════════════════════════════════════════

def reweight(cm: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The confusion matrix with its human-grade rows rescaled to the mix ``target``."""
    rows = cm / cm.sum(axis=1, keepdims=True)
    return rows * (np.asarray(target, dtype=float) / np.sum(target))[:, None]


def section_W(frames: dict) -> None:
    print("\n" + "=" * 110)
    print("[W] grade-mix sensitivity at L3 (pooled paraphrases): the same judgments, human-grade rows reweighted")
    print("    to another mix.  Δ and κ per judge; rank = order of the judges by κ (1 = highest).")
    print("=" * 110)
    mixes = {}
    for ds, df in frames.items():
        top = int(df.human.max())
        pairs = df[df.model_id == JUDGES[0]].drop_duplicates(["qid", "docid"])
        mixes[ds] = np.array([(pairs.human == g).mean() for g in range(top + 1)])
    for ds, df in frames.items():
        for fold in fu.folds_of(ds):
            x = fu.refold(df, ds, fold)
            top = int(x.human.max())
            targets = [("own", None), ("equal", np.ones(top + 1))]
            targets += [(f"mix of {o}", m) for o, m in mixes.items() if o != ds and len(m) == top + 1]
            if ds in POOL_COUNTS:
                targets.append(("eligible pool", np.array([POOL_COUNTS[ds][g] for g in range(top + 1)], float)))
            cms = {j: cm_of(ok_rows(x[x.model_id == j]).query("politeness_level == 3"), top)
                   for j in JUDGES if (x.model_id == j).any()}
            res = {}
            for name, t in targets:
                res[name] = {j: (lambda m: (delta_cm(m), kappa_cm(m)))(cm if t is None else reweight(cm, t))
                             for j, cm in cms.items()}
            print(f"\n  {fu.tag(ds, fold)}   own mix " + "/".join(f"{v:.2f}" for v in mixes[ds]))
            print(f"    {'judge':<22} " + " ".join(f"{n[:18]:>24}" for n, _ in targets))
            print(f"    {'':<22} " + " ".join(f"{'Δ      κ   rank':>24}" for _ in targets))
            ranks = {}
            for name, _ in targets:
                order = sorted(cms, key=lambda j: -res[name][j][1])
                ranks[name] = {j: order.index(j) + 1 for j in cms}
            for j in cms:
                print(f"    {short(j):<22} " + " ".join(
                    f"{res[n][j][0]:>+10.4f} {res[n][j][1]:>7.4f} {ranks[n][j]:>4}  " for n, _ in targets))
            for name, _ in targets[1:]:
                d_own = np.array([res["own"][j][0] for j in cms])
                d_new = np.array([res[name][j][0] for j in cms])
                tau = kendalltau([ranks["own"][j] for j in cms], [ranks[name][j] for j in cms])[0]
                print(f"    own → {name:<18} Δ range {d_own.min():+.3f}..{d_own.max():+.3f} → {d_new.min():+.3f}..{d_new.max():+.3f}; "
                      f"sign changes {int((np.sign(d_own) != np.sign(d_new)).sum())} of {len(cms)}; "
                      f"κ range {min(res['own'][j][1] for j in cms):.3f}..{max(res['own'][j][1] for j in cms):.3f} → "
                      f"{min(res[name][j][1] for j in cms):.3f}..{max(res[name][j][1] for j in cms):.3f}; "
                      f"Kendall τ of the κ order {tau:+.2f}")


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

    rng = np.random.default_rng(0)
    a, b = np.array([0.4, 0.3, 0.2, 0.1]), np.array([0.25, 0.35, 0.15, 0.25])
    c = comonotone(a, b)
    check(np.allclose(c.sum(1), a) and np.allclose(c.sum(0), b), "comonotone coupling has both marginals")
    check(np.allclose(np.tril(c, -1), 0), "b is stochastically larger: no label moves down")
    check(np.allclose(transition(a, a), np.eye(4)), "identical distributions: nothing moves")
    check(np.allclose(a @ transition(a, b), b), "the transition reproduces the target distribution")
    g = np.arange(4)
    for shift in (0.07, -0.12):
        t = t_uniform(a, shift)
        check(abs(((a @ t) * g).sum() - (a * g).sum() - shift) < 1e-12, f"uniform step reproduces a mean shift of {shift:+.2f}")
        tb = t_boundary(a, shift, 1)
        check(abs(((a @ tb) * g).sum() - (a * g).sum() - shift) < 1e-12, f"single-boundary shift reproduces {shift:+.2f}")
    check(t_boundary(a, 0.5, 2) is None, "a boundary that cannot carry the shift is reported as infeasible")

    # kappa helper against batch1r_stats
    cm = rng.integers(1, 50, size=(4, 4)).astype(float)
    check(abs(kappa_cm(cm) - fu.kappa_from_cm(cm)) < 1e-12, "kappa_cm equals batch1r_stats.kappa_from_cm on 4 x 4")
    cm3 = np.zeros((4, 4))
    cm3[:3, :3] = cm[:3, :3]
    check(abs(kappa_cm(cm[:3, :3]) - fu.kappa_from_cm(cm3)) < 1e-12, "3 x 3 kappa equals the padded 4 x 4 one")

    # counterfactual on data where level 1 IS a grade-blind move of the L3 labels
    rows, T = [], t_uniform(np.full(4, 0.25), -0.15)
    for q in range(200):
        for cidx in range(20):
            h = int(rng.integers(0, 4))
            for letter in "abc":
                s3 = min(3, max(0, h + int(rng.choice([-1, 0, 1, 1]))))
                s1 = int(rng.choice(4, p=T[s3]))
                for lvl, s in ((3, s3), (1, s1), (2, s3), (4, s3), (5, s3)):
                    rows.append((JUDGES[0], f"L{lvl}_{letter}", lvl, "product23", str(q), f"d{cidx}", 1, float(s), True, h))
    d = pd.DataFrame(rows, columns="model_id prompt_id politeness_level dataset qid docid run score parse_ok human".split())
    cf = {c_["level"]: c_ for c_ in counterfactual(d, 3)}
    check(abs(cf[1]["obs"] - cf[1]["m2"]) < 0.01, "a grade-blind move of the L3 labels: M2 reproduces the observed dk")
    lo_ = LatentOrder(np.array([1, 1, 1, 1]), np.array([0, 0, 1, 1]), np.array([0.5, 0.5, 1.5, 1.5]), 3)
    t_half = np.eye(4)
    t_half[1] = [0.5, 0.5, 0, 0]
    check(np.allclose(lo_.moved(t_half)[:, :2], [[2, 0], [0, 2], [0, 0], [0, 0]]),
          "threshold shift: the half of the labels with the lower latent score moves down")
    check(np.allclose(lo_.moved(np.eye(4))[:, 1], [2, 2, 0, 0]), "threshold shift: the identity moves nothing")
    check(np.allclose(fold_columns(np.arange(12.).reshape(3, 4), (0, 0, 1, 2)), [[1, 2, 3], [9, 6, 7], [17, 10, 11]]),
          "fold_columns merges raw scores 0 and 1 under the primary fold")
    check(abs(cf[2]["obs"]) < 1e-12 and abs(cf[2]["m2"]) < 1e-12, "a level identical to L3: observed and implied dk are 0")
    check(abs(cf[1]["m1_shift"] - cf[1]["D"]) < 1e-9, "M1 reproduces D(l)")
    check(cf[1]["lo"] <= cf[1]["hi"], "single-boundary envelope is ordered")

    ch = dial_choices(d, 3, None)
    check(set(ch["implied"]) == {1, 2, 4, 5} and ch["shift"] in LEVELS and ch["offset"] in LEVELS,
          "dial choices: one implied change per non-neutral level, both rules return a level")
    dc = dial_crossfit(d, "product23", 3, None)
    check(dc["oracle"] >= max(dc["offset"], dc["shift"]) - 1e-12, "the held-out oracle is never below either rule")

    sm = DialSampler(d, 3, None)
    pr = sm.draw(100, np.random.default_rng(1))
    check(len(pr) == 100 and len(set(pr.tolist())) == 100, "a calibration draw has exactly n distinct pairs")
    allp = np.arange(sm.n_pairs)
    full = dial_choices(d, 3, None)
    check(sm.choose(allp)["offset"] == full["offset"] and sm.choose(allp)["shift"] == full["shift"],
          "with every pair labeled the sampler makes the full-data choices")
    hd = sm.heldout_dk(pr)
    keep = ~d.qid.astype(str).isin(set(d.qid.astype(str).to_numpy()[np.isin(sm.ok.pair.to_numpy(), pr)]))
    kk = r3.level_kappas(d[keep])
    check(all(abs(hd[l] - (kk[l] - kk[3])) < 1e-9 for l in LEVELS), "held-out dk from per-query counts equals the row-level one")

    # Kitagawa
    t1 = query_tables(d, 3)
    scale = np.array([0.5, 1.0, 1.0, 2.0])          # same conditional bias, another grade mix
    t2 = {k: v * scale[None, :] for k, v in t1.items()}
    r = decompose(t1, t2, 1)
    check(abs(r["mix"] + r["bias"] - (r["da"] - r["db"])) < 1e-12, "mix part + bias part = Δ_A − Δ_B")
    check(abs(r["bias"]) < 1e-12 and abs(r["mix"]) > 1e-4,
          "same conditional bias, different mix: the whole difference is the mix part")
    p, bb = mix_bias(t1)
    check(abs((p * bb).sum() - r3.delta_and_D(d)[0]) < 1e-9, "Σ p_g b_g equals Δ without parse failures")
    check(r["mix_ci"][0] <= r["mix"] <= r["mix_ci"][1], "bootstrap interval covers the point value")

    # noise control
    P = noisy_judge(3, 0.0, 0.8)
    check(np.allclose(P.sum(1), 1), "noisy-judge rows sum to 1")
    mean = (P * g).sum(1) - g
    check(mean[0] > 0 > mean[3] and abs(mean[1] + mean[2]) < 1e-12, "unshifted noise: positive bias at grade 0, negative at the top, symmetric inside")
    cmn = np.array([0.4, 0.3, 0.2, 0.1])[:, None] * noisy_judge(3, 0.3, 0.9) * 1e6
    f = noise_fit(cmn)
    check(abs(f["mu1"] - 0.3) < 1e-4 and abs(f["sigma1"] - 0.9) < 1e-4 and f["rmse1"] < 1e-4, "N1 recovers a shifted noisy judge exactly")
    check(abs(kappa_cm(np.array([0.4, 0.3, 0.2, 0.1])[:, None] * noisy_judge(3, 0, f["sigma0"])) - f["kappa"]) < 1e-8,
          "N0 matches the judge's kappa")

    # reweighting
    own = cm.sum(1) / cm.sum()
    check(abs(kappa_cm(reweight(cm, own)) - kappa_cm(cm)) < 1e-12 and abs(delta_cm(reweight(cm, own)) - delta_cm(cm)) < 1e-12,
          "reweighting to the own mix changes nothing")
    bg = (cm * g[None, :]).sum(1) / cm.sum(1) - g
    check(abs(delta_cm(reweight(cm, np.ones(4))) - bg.mean()) < 1e-12, "equal mix: Δ is the plain mean of the conditional biases")
    print(f"selftest: {n_ok} checks passed")


def main():
    global JUDGES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dataset", nargs="+", default=["dl21", "dl22", "antique", "treccovid", "product23"],
                    choices=sorted(DATASETS))
    ap.add_argument("--sections", nargs="+", default=["C", "D", "K", "N", "B", "W"],
                    choices=["C", "D", "D2", "K", "N", "B", "W"])
    ap.add_argument("--draws", type=int, default=500, help="draws per cell in [D2]")
    ap.add_argument("--json", default=None, help="also write the section results to this JSON file")
    ap.add_argument("--all-judges", action="store_true",
                    help="every judge with rows in the collections (default: the six Round 3 judges)")
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    ap.add_argument("--qrels-file", action="append", default=[], metavar="DATASET=PATH")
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
    print(f"ROUND-3 STRUCTURE  git {b4.git_hash()}  datasets {args.dataset}  sections {args.sections}")
    frames = {}
    for ds in args.dataset:
        df = fu.load_rows(ds, data_dir, qrels_files, models=None if args.all_judges else JUDGES)
        if df is None:
            continue
        if ds == "product23":
            import json
            with open(data_dir / "inputs" / "pairs_product23.jsonl", encoding="utf-8") as f:
                flag = {(str(p["qid"]), str(p["docid"])): bool(p["title_only"]) for p in map(json.loads, f)}
            df["title_only"] = [flag[k] for k in zip(df.qid.astype(str), df.docid.astype(str))]
        frames[ds] = df
    if args.all_judges:
        # judge selection only: the six registered judges first, then the others by name
        present = set().union(*(set(df.model_id.unique()) for df in frames.values()))
        JUDGES = tuple([j for j in JUDGES if j in present] + sorted(present - set(JUDGES)))
        print("judges:", ", ".join(JUDGES))
    res = {"git": b4.git_hash(), "datasets": list(frames), "sections": args.sections}
    if "C" in args.sections:
        res["C"] = section_C(frames)
    if "D" in args.sections:
        res["D"] = section_D(frames)
    if "D2" in args.sections:
        res["D2"] = section_D2(frames, args.draws)
        res["draws"] = args.draws
    if "K" in args.sections:
        section_K(frames)
        res["K"] = K_ROWS
    if "N" in args.sections:
        res["N"] = section_N(frames)
    if args.json:
        import json
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, default=float)
        print(f"\n[json] {args.json}")
    if "B" in args.sections:
        section_B(frames)
    if "W" in args.sections:
        section_W(frames)


if __name__ == "__main__":
    main()
