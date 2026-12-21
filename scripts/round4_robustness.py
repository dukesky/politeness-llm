"""Robustness of the tone results (post hoc; written after the fourth independent review).

Nothing here changes a registered prediction or its verdict.  Four questions, each on the
judgments already collected:

    [N] noise floor   How many tone effects on kappa remain once the variation between the
                      wrappers of one level is counted as noise, next to the sampling of queries?
                      Per judge and collection: s.d. of kappa between wrappers of a level, an
                      F test of the level effect against it (15 wrapper kappas, 4 and 10 d.f.),
                      and per cell a standard error with both components.
    [S] scales        Do the sign rule and the shift models depend on how grades are matched
                      and sampled?  Re-run with both sides binarised (relevant = upper half of
                      the scale), with the alternative TREC-COVID fold, and with Product Search
                      reweighted to the grade mix of its judged pool.
    [R] rivals        A stronger rival for the threshold shift: the same number of labels move,
                      taken from the pairs the judge is least stable on, without regard to the
                      side of the threshold they lean to ("unstable pairs are re-rolled").
                      Also centred R^2, intercept and slope for every model.
    [P] placebo dial  The gain from choosing, with the same labeled pairs, the best of the three
                      NEUTRAL wrappers: what selection among wrappers yields without any tone.

Usage:
    python scripts/round4_robustness.py --data-dir $DATA_DIR [--json out.json]
    python scripts/round4_robustness.py --data-dir $DATA_DIR --dataset dl19 dl20 --all-judges \
        --qrels-file dl19=... --qrels-file dl20=... --sections N R
    python scripts/round4_robustness.py --selftest
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import batch4_correction as b4  # noqa: E402
import round3_followup as fu  # noqa: E402
import round3_pairs as rp  # noqa: E402
import round3_stepc as r3  # noqa: E402
import round3_structure as st  # noqa: E402
from round3_sign import JUDGES  # noqa: E402

LEVELS = (1, 2, 3, 4, 5)
OTHER = (1, 2, 4, 5)
TIE = 0.005
D_MIN = 0.02
SEED = 20261222
BOOT = 500


def short(j: str) -> str:
    return j.split("/")[1]


# ───────────────────────────── [N] noise floor ─────────────────────────────

class QKappa:
    """Per-query confusion counts by wrapper: kappa of every wrapper as a function of query weights."""

    def __init__(self, ok: pd.DataFrame, top: int):
        self.qids = pd.Index(ok.qid.astype(str).unique())
        q = self.qids.get_indexer(ok.qid.astype(str))
        self.variants = sorted(ok.prompt_id.unique())
        vi = {v: i for i, v in enumerate(self.variants)}
        lvl = ok.drop_duplicates("prompt_id").set_index("prompt_id").politeness_level.astype(int)
        self.level = np.array([int(lvl[v]) for v in self.variants])
        self.cm = np.zeros((len(self.qids), len(self.variants), top + 1, top + 1))
        np.add.at(self.cm, (q, ok.prompt_id.map(vi).to_numpy(), ok.human.to_numpy(dtype=int), ok.score.to_numpy(dtype=int)), 1.0)

    def kappas(self, w=None) -> np.ndarray:
        tot = self.cm.sum(axis=0) if w is None else np.tensordot(w, self.cm, axes=(0, 0))
        return np.array([st.kappa_cm(tot[i]) for i in range(tot.shape[0])])

    def dk(self, kv: np.ndarray) -> dict:
        m = {l: float(kv[self.level == l].mean()) for l in LEVELS}
        return {l: m[l] - m[3] for l in OTHER}


def wrapper_noise(kv: np.ndarray, level: np.ndarray) -> dict:
    """Pooled s.d. of kappa between the wrappers of a level, and the F test of the level effect
    against it (one-way layout: levels fixed, wrappers within a level random)."""
    groups = [kv[level == l] for l in LEVELS]
    k, n = len(groups), sum(len(g) for g in groups)
    within = sum(((g - g.mean()) ** 2).sum() for g in groups)
    grand = kv.mean()
    between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    msw, msb = within / (n - k), between / (k - 1)
    fstat = msb / msw if msw > 0 else float("inf")
    return {"sd": float(np.sqrt(msw)), "F": float(fstat), "p": float(f_dist.sf(fstat, k - 1, n - k)),
            "se_diff": float(np.sqrt(msw) * np.sqrt(sum(1.0 / len(g) for g in (groups[0], groups[2])))),
            "range_L3": float(groups[2].max() - groups[2].min())}


def section_N(frames: dict, boot: int) -> list:
    print("\n" + "=" * 118)
    print("[N] noise floor.  s.d.: pooled s.d. of κ between the three wrappers of a level.  F, p: level effect against")
    print("    that s.d. (4 and 10 d.f.).  Per level: Δκ and z = Δκ / s.e., s.e.² = (wrapper s.d.)²·2/3 + query-bootstrap")
    print(f"    variance (B = {boot}); * marks |z| > 2.  The two components overlap in part, so the s.e. is on the high side.")
    print("=" * 118)
    print(f"    {'collection':<12} {'judge':<22} {'s.d.':>7} {'range L3':>8} {'F':>6} {'p':>7}   " + " ".join(f"{'L%d Δκ (z)' % l:>17}" for l in OTHER))
    rng = np.random.default_rng(SEED)
    out = []
    for ds, df in frames.items():
        top = int(df.human.max())
        cells = {j: QKappa(st.ok_rows(df[df.model_id == j]), top) for j in JUDGES if (df.model_id == j).any()}
        union = sorted(set().union(*(set(c.qids) for c in cells.values())))
        ws = [rng.multinomial(len(union), np.full(len(union), 1.0 / len(union))).astype(float) for _ in range(boot)]
        for j, c in cells.items():
            idx = pd.Index(union).get_indexer(c.qids)
            kv = c.kappas()
            nz = wrapper_noise(kv, c.level)
            pt = c.dk(kv)
            draws = [c.dk(c.kappas(w[idx])) for w in ws]
            row = {"collection": ds, "judge": j, **nz, "levels": {}}
            txt = ""
            for l in OTHER:
                d = np.array([x[l] for x in draws])
                se_q = float(d.std(ddof=1))
                se = float(np.sqrt(nz["se_diff"] ** 2 + se_q ** 2))
                lo, hi = np.percentile(d, 2.5), np.percentile(d, 97.5)
                row["levels"][l] = {"dk": pt[l], "se_query": se_q, "se": se, "z": pt[l] / se, "query_ci_excl0": bool(lo > 0 or hi < 0)}
                txt += f" {pt[l]:>+8.4f} ({pt[l] / se:>+5.1f}){'*' if abs(pt[l] / se) > 2 else ' '}"
            out.append(row)
            print(f"    {ds:<12} {short(j):<22} {nz['sd']:>7.4f} {nz['range_L3']:>8.4f} {nz['F']:>6.2f} {nz['p']:>7.4f}  {txt}")
    cells = [(r, l, v) for r in out for l, v in r["levels"].items()]
    n = len(cells)
    big = [c for c in cells if abs(c[2]["dk"]) >= 0.02]
    print(f"\n    cells {n}: |Δκ| ≥ 0.02 in {len(big)};  query-bootstrap interval excludes zero in {sum(c[2]['query_ci_excl0'] for c in cells)};  "
          f"|z| > 2 with the wrapper component in {sum(abs(c[2]['z']) > 2 for c in cells)} "
          f"(of the {len(big)} larger effects: {sum(abs(c[2]['z']) > 2 for c in big)})")
    print("    |z| > 2 by level: " + "  ".join(f"L{l} {sum(abs(c[2]['z']) > 2 for c in cells if c[1] == l)}/{sum(1 for c in cells if c[1] == l)}" for l in OTHER))
    print("    |z| > 2 by collection: " + "  ".join(f"{ds} {sum(abs(c[2]['z']) > 2 for c in cells if c[0]['collection'] == ds)}/{sum(1 for c in cells if c[0]['collection'] == ds)}" for ds in frames))
    by_judge = {}
    for c in cells:
        if abs(c[2]["z"]) > 2:
            by_judge[short(c[0]["judge"])] = by_judge.get(short(c[0]["judge"]), 0) + 1
    print("    |z| > 2 by judge: " + "  ".join(f"{k} {v}" for k, v in sorted(by_judge.items(), key=lambda x: -x[1])))
    sig = [r for r in out if r["p"] < 0.05]
    print(f"    level effect against the wrapper s.d. (F test, p < 0.05): {len(sig)} of {len(out)} judge–collection blocks: "
          + ", ".join(f"{short(r['judge'])}/{r['collection']}" for r in sig))
    print(f"    wrapper s.d.: median {np.median([r['sd'] for r in out]):.4f}, largest {max(r['sd'] for r in out):.4f}; "
          f"range of κ over the three neutral wrappers: median {np.median([r['range_L3'] for r in out]):.4f}, largest {max(r['range_L3'] for r in out):.4f}")
    return out


# ───────────────────────────── [S] scales and sampling ─────────────────────────────

def kappa_binary(cm: np.ndarray) -> float:
    """Kappa after both sides are cut into relevant / not relevant at the middle of the scale
    (4 grades: >= 2; 3 grades: >= 1).  The judge side may still be on its raw 4 grades."""
    kh, kj = cm.shape
    th, tj = (2 if kh == 4 else 1), (2 if kj == 4 else 1)
    b = np.array([[cm[:th, :tj].sum(), cm[:th, tj:].sum()], [cm[th:, :tj].sum(), cm[th:, tj:].sum()]])
    o = b / b.sum()
    pe = o.sum(axis=1) @ o.sum(axis=0)
    return float("nan") if pe >= 1 else float((np.trace(o) - pe) / (1 - pe))


@contextmanager
def kappa_as(fn):
    keep = st.kappa_cm
    st.kappa_cm = fn
    try:
        yield
    finally:
        st.kappa_cm = keep


def weight_grades(cell: rp.FastCell, w: np.ndarray) -> None:
    """Reweight a cell by human grade (in place).  Only for collections without a fold: the raw
    score histograms are rebuilt from the confusion counts."""
    if cell.fold is not None:
        raise ValueError("grade weights are implemented for unfolded collections only")
    cell.cm = cell.cm * w[None, None, :, None]
    cell.raw = cell.cm.sum(axis=2)
    cell.groups = {s: g * w[None, None, :] for s, g in cell.groups.items()}


def offsets(cell: rp.FastCell, binary: bool) -> tuple:
    """Δ and D(l) from the cell's counts: mean grades, or shares at or above the cut."""
    tot = cell.cm.sum(axis=0)
    k = tot.shape[-1]

    def stat(m, axis):
        v = m.sum(axis=1 - axis)
        g = (np.arange(k) >= (2 if k == 4 else 1)).astype(float) if binary else np.arange(k)
        return float((v * g).sum() / v.sum())
    lv = {l: tot[cell.by_level[l]].sum(axis=0) for l in LEVELS}
    s = {l: stat(lv[l], 1) for l in LEVELS}
    return s[3] - stat(lv[3], 0), {l: s[l] - s[3] for l in OTHER}


def scale_rows(df: pd.DataFrame, ds: str, fold, binary: bool, pool=None) -> list:
    x = fu.refold(df, ds, fold)
    top = int(x.human.max())
    rows = []
    for j in JUDGES:
        d = x[x.model_id == j]
        if d.empty:
            continue
        cell = rp.FastCell(rp.prep(d), top, r3.fold_tuple(ds, fold or "primary"))
        if pool is not None:
            own = np.array([(d.drop_duplicates(["qid", "docid"]).human == g).mean() for g in range(top + 1)])
            weight_grades(cell, (pool / pool.sum()) / own)
        one = np.ones(len(cell.qids))
        if binary:
            with kappa_as(kappa_binary):
                ev = cell.evaluate(one)
        else:
            ev = cell.evaluate(one)
        delta, drift = offsets(cell, binary)
        for l in OTHER:
            rows.append({"judge": j, "level": l, "delta": delta, "D": drift[l], "A": abs(delta + drift[l]) - abs(delta), **ev[l]})
    return rows


def summarise(rows: list) -> dict:
    obs = np.array([r["obs"] for r in rows])
    a = np.array([r["A"] for r in rows])
    calls = [r for r in rows if abs(r["D"]) >= D_MIN and abs(r["delta"]) >= 0.01]
    hit = sum(1 for r in calls if abs(r["obs"]) >= TIE and np.sign(r["obs"]) == -np.sign(r["A"]))
    miss = sum(1 for r in calls if abs(r["obs"]) >= TIE and np.sign(r["obs"]) == np.sign(r["A"]))
    out = {"cells": len(rows), "delta_lo": float(min(abs(r["delta"]) for r in rows)), "delta_hi": float(max(abs(r["delta"]) for r in rows)),
           "delta_signs": sorted({int(np.sign(r["delta"])) for r in rows}), "rho": float(spearmanr(a, obs)[0]),
           "calls": len(calls), "hit": hit, "miss": miss, "ties": int((np.abs(obs) < TIE).sum()), "max_abs_dk": float(np.abs(obs).max())}
    for key in ("m3", "m2", "m1"):
        out[key] = rp.share(obs, np.array([r[key] for r in rows]))
    return out


def section_S(frames: dict) -> list:
    print("\n" + "=" * 118)
    print("[S] scales and sampling.  The sign rule and the three shift models under other ways of matching the grades.")
    print("    binary: both sides cut at the middle of the scale, Δ and D are differences of the share judged relevant.")
    print("    calls: cells with |D| ≥ 0.02 and |Δ| ≥ 0.01 (the registered abstention band), read by the sign rule now;")
    print("    hit / miss among those whose |Δκ| ≥ 0.005.  share: 1 − Σ(obs − implied)² / Σ obs².")
    print("=" * 118)
    print(f"    {'collection':<12} {'variant':<22} {'|Δ| range':>13} {'sign':>6} {'ρ(A,Δκ)':>8} {'calls':>5} {'hit':>4} {'miss':>4} {'ties':>5} {'max|Δκ|':>8}   {'M3':>6} {'M2':>6} {'M1':>6}")
    out = []

    def line(ds, name, rows):
        s = summarise(rows)
        sign = "".join({-1: "−", 0: "0", 1: "+"}[x] for x in s["delta_signs"])
        print(f"    {ds:<12} {name:<22} {s['delta_lo']:>5.2f}–{s['delta_hi']:<5.2f}   {sign:>6} {s['rho']:>+8.2f} {s['calls']:>5} {s['hit']:>4} {s['miss']:>4} "
              f"{s['ties']:>5} {s['max_abs_dk']:>8.4f}   {s['m3']:>+6.2f} {s['m2']:>+6.2f} {s['m1']:>+6.2f}")
        out.append({"collection": ds, "variant": name, **s, "rows": rows})

    for ds, df in frames.items():
        line(ds, "as in the paper", scale_rows(df, ds, None if len(fu.folds_of(ds)) == 1 else "primary", False))
        for fold in fu.folds_of(ds):
            if fold not in (None, "primary"):
                line(ds, f"fold {fold}", scale_rows(df, ds, fold, False))
        for fold in fu.folds_of(ds):
            line(ds, "binary" + ("" if fold in (None, "primary") else f", fold {fold}"), scale_rows(df, ds, fold, True))
        if ds in st.POOL_COUNTS:
            top = int(df.human.max())
            pool = np.array([st.POOL_COUNTS[ds][g] for g in range(top + 1)], float)
            line(ds, "pool grade mix", scale_rows(df, ds, None, False, pool))
            line(ds, "pool grade mix, binary", scale_rows(df, ds, None, True, pool))
    for name in ("as in the paper", "binary"):
        sel = [r for o in out if o["variant"] == name for r in o["rows"]]
        if sel:
            s = summarise(sel)
            print(f"    {'all':<12} {name:<22} {'':>13} {'':>6} {s['rho']:>+8.2f} {s['calls']:>5} {s['hit']:>4} {s['miss']:>4} {s['ties']:>5} {s['max_abs_dk']:>8.4f}   "
                  f"{s['m3']:>+6.2f} {s['m2']:>+6.2f} {s['m1']:>+6.2f}")
    return [{k: v for k, v in o.items() if k != "rows"} for o in out]


# ───────────────────────────── [R] rivals ─────────────────────────────

def unstable_moved(raw: np.ndarray, human: np.ndarray, z: np.ndarray, top: int, t: np.ndarray) -> np.ndarray:
    """[human, raw score] after the transition t when the labels that move out of a score are the
    ones whose pair the judge is least stable on (largest |pair mean − score|), whichever side
    the pair leans to; the movers are spread over the destinations in the proportions of t."""
    cm = np.zeros((top + 1, 4))
    for s in range(4):
        sel = raw == s
        if not sel.any():
            continue
        move = 1.0 - t[s, s]
        u = -np.abs(z[sel] - s)                                     # ascending: most unstable first
        us, inv = np.unique(u, return_inverse=True)
        hist = np.zeros((len(us), top + 1))
        np.add.at(hist, (inv, human[sel]), 1.0)
        hi = np.cumsum(hist.sum(axis=1)) / sel.sum()
        lo = np.concatenate([[0.0], hi[:-1]])
        frac = np.clip(np.minimum(hi, move) - lo, 0.0, None) / (hi - lo)   # share of each group that moves
        cm[:, s] += ((1 - frac)[:, None] * hist).sum(axis=0)
        if move > 1e-15:
            gone = (frac[:, None] * hist).sum(axis=0)
            for d in range(4):
                if d != s:
                    cm[:, d] += gone * t[s, d] / move
    return cm


def rival_cells(d: pd.DataFrame, top: int, fold) -> dict:
    """level -> kappa change implied by the unstable-pairs rival (same convention as the other
    models: mean over the level's wrappers, minus the same quantity for the neutral wrappers)."""
    ok = st.ok_rows(d)
    if "score_raw" not in ok.columns:
        ok = ok.assign(score_raw=ok.score)
    l3 = ok[ok.politeness_level == 3]
    raw3 = l3.score_raw.to_numpy(dtype=int)
    h3 = l3.human.to_numpy(dtype=int)
    z3 = l3.groupby(["qid", "docid"]).score_raw.transform("mean").to_numpy(dtype=float)
    m3r = np.bincount(raw3, minlength=4) / len(raw3)

    def moved(level):
        vals = []
        for _, g in ok[ok.politeness_level == level].groupby("prompt_id"):
            mp = np.bincount(g.score_raw.to_numpy(dtype=int), minlength=4) / len(g)
            vals.append(st.kappa_cm(st.fold_columns(unstable_moved(raw3, h3, z3, top, st.transition(m3r, mp)), fold)))
        return float(np.mean(vals))

    ref = moved(3)
    return {l: moved(l) - ref for l in OTHER}


def fit(obs: np.ndarray, imp: np.ndarray) -> dict:
    """Share reproduced (uncentred, as in the paper), centred R², and the line obs = a + b·implied."""
    sse = float(((obs - imp) ** 2).sum())
    b, a = np.polyfit(imp, obs, 1) if np.ptp(imp) > 0 else (float("nan"), float("nan"))
    both = (np.abs(obs) >= TIE) & (np.abs(imp) >= TIE)
    return {"share": 1 - sse / float((obs ** 2).sum()), "r2c": 1 - sse / float(((obs - obs.mean()) ** 2).sum()),
            "corr": float(np.corrcoef(obs, imp)[0, 1]) if np.ptp(imp) > 0 else float("nan"), "intercept": float(a), "slope": float(b),
            "sign": [int((np.sign(obs[both]) == np.sign(imp[both])).sum()), int(both.sum())], "mae": float(np.abs(obs - imp).mean())}


MODELS = (("m3", "threshold shift"), ("mu", "unstable pairs"), ("m2", "grade-blind"), ("m1", "mean only"))


def section_R(frames: dict) -> dict:
    print("\n" + "=" * 118)
    print("[R] rivals.  unstable pairs: the labels that move are those of the pairs the judge is least stable on, in both")
    print("    directions.  share = 1 − Σ(obs − implied)² / Σ obs² (as in the paper); R²c = the same with obs centred;")
    print("    line: obs = a + b · implied.")
    print("=" * 118)
    cells = []
    for ds, df in frames.items():
        top = int(df.human.max())
        fold = r3.fold_tuple(ds)
        for j in JUDGES:
            d = df[df.model_id == j]
            if d.empty:
                continue
            ev = rp.FastCell(rp.prep(d), top, fold).evaluate(np.ones(d.qid.astype(str).nunique()))
            mu = rival_cells(d, top, fold)
            for l in OTHER:
                cells.append({"collection": ds, "judge": j, "level": l, **ev[l], "mu": mu[l]})
    res = {"cells": cells, "fit": {}}

    def block(label, sel):
        if not sel:
            return
        obs = np.array([c["obs"] for c in sel])
        res["fit"][label] = {}
        print(f"    {label} ({len(sel)} cells)")
        for key, name in MODELS:
            f = fit(obs, np.array([c[key] for c in sel]))
            res["fit"][label][key] = f
            print(f"      {name:<16} share {f['share']:>+6.3f}   R²c {f['r2c']:>+6.3f}   corr {f['corr']:>+5.2f}   a {f['intercept']:>+7.4f}  b {f['slope']:>5.2f}   "
                  f"sign {f['sign'][0]}/{f['sign'][1]}   mean |err| {f['mae']:.4f}")

    for ds in frames:
        block(ds, [c for c in cells if c["collection"] == ds])
    block("all", cells)
    if "treccovid" in frames:
        block("without treccovid", [c for c in cells if c["collection"] != "treccovid"])
    by = {}
    for c in cells:
        by.setdefault(c["judge"], []).append(c)
    print("    per judge, share: " + "  ".join(
        f"{short(j)} M3 {rp.share(np.array([c['obs'] for c in v]), np.array([c['m3'] for c in v])):.2f} / unstable "
        f"{rp.share(np.array([c['obs'] for c in v]), np.array([c['mu'] for c in v])):.2f}" for j, v in by.items()))
    better = sum(1 for j, v in by.items() if rp.share(np.array([c['obs'] for c in v]), np.array([c['m3'] for c in v]))
                 > rp.share(np.array([c['obs'] for c in v]), np.array([c['mu'] for c in v])))
    print(f"    threshold shift above the unstable-pairs rival for {better} of {len(by)} judges")
    res["m3_above_mu_judges"] = [better, len(by)]
    # difference of the shares, judge-collection blocks resampled (the four cells of a block stay together)
    blocks = {}
    for c in cells:
        blocks.setdefault((c["collection"], c["judge"]), []).append(c)
    keys = list(blocks)
    arr = {k: np.array([[c["obs"], c["m3"], c["mu"], c["m2"]] for c in v]) for k, v in blocks.items()}
    rng = np.random.default_rng(SEED + 7)
    d_mu, d_m2 = [], []
    for _ in range(2000):
        x = np.concatenate([arr[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        s3 = rp.share(x[:, 0], x[:, 1])
        d_mu.append(s3 - rp.share(x[:, 0], x[:, 2]))
        d_m2.append(s3 - rp.share(x[:, 0], x[:, 3]))
    obs = np.array([c["obs"] for c in cells])
    pt_mu = rp.share(obs, np.array([c["m3"] for c in cells])) - rp.share(obs, np.array([c["mu"] for c in cells]))
    pt_m2 = rp.share(obs, np.array([c["m3"] for c in cells])) - rp.share(obs, np.array([c["m2"] for c in cells]))
    res["diff"] = {"m3_minus_mu": [float(pt_mu), float(np.percentile(d_mu, 2.5)), float(np.percentile(d_mu, 97.5))],
                   "m3_minus_m2": [float(pt_m2), float(np.percentile(d_m2, 2.5)), float(np.percentile(d_m2, 97.5))], "blocks": len(keys)}
    print(f"    share difference, {len(keys)} judge–collection blocks resampled (B = 2000): threshold − unstable {pt_mu:+.3f} "
          f"[{np.percentile(d_mu, 2.5):+.3f}, {np.percentile(d_mu, 97.5):+.3f}];  threshold − grade-blind {pt_m2:+.3f} "
          f"[{np.percentile(d_m2, 2.5):+.3f}, {np.percentile(d_m2, 97.5):+.3f}]")
    return res


# ───────────────────────────── [P] placebo dial ─────────────────────────────

def section_P(frames: dict, draws: int, n: int = 200) -> list:
    print("\n" + "=" * 118)
    print(f"[P] placebo dial, n = {n} labeled pairs, {draws} draws (the draws of round3_structure [D2]: same seeds).")
    print("    The best of the three NEUTRAL wrappers by κ on the labeled pairs, kept only if it is at least 0.005 above")
    print("    their mean; realised on the queries not drawn as κ(chosen wrapper) − mean κ of the three neutral wrappers.")
    print("    direct: the tone rule of the paper on the same draws (best level by κ on the labeled pairs).")
    print("=" * 118)
    print(f"    {'collection':<12} {'judge':<22} {'placebo: mean':>13} {'use':>5} {'P(<−.005)':>9} {'P(>+.005)':>9}   {'direct: mean':>12} {'P(<−.005)':>9}")
    out = []
    for ds, df in frames.items():
        top = int(df.human.max())
        for j in JUDGES:
            d = df[df.model_id == j]
            if d.empty:
                continue
            sm = st.DialSampler(d, top, r3.fold_tuple(ds))
            rng = np.random.default_rng(st.SEED + 1000 * n + JUDGES.index(j))
            l3 = sm.by_level[3]
            plc, use, direct = [], [], []
            for _ in range(draws):
                pairs = sm.draw(n, rng)
                tot = sm.cm_pair[pairs].sum(axis=0).astype(float)
                kl = np.array([st.kappa_cm(tot[v]) for v in l3])
                qmask = np.ones(sm.n_queries, dtype=bool)
                qmask[np.unique(sm.pair_q[pairs])] = False
                held = sm.cm[qmask].sum(axis=0)
                kh = np.array([st.kappa_cm(held[v]) for v in l3])
                best = int(np.argmax(kl))
                take = kl[best] - kl.mean() >= TIE
                plc.append(kh[best] - kh.mean() if take else 0.0)
                use.append(take)
                kc = {l: float(np.mean([st.kappa_cm(tot[v]) for v in sm.by_level[l]])) for l in LEVELS}
                gain = {l: kc[l] - kc[3] for l in OTHER}
                bd = max(gain, key=lambda l: (gain[l], -l))
                khl = {l: float(np.mean([st.kappa_cm(held[v]) for v in sm.by_level[l]])) for l in LEVELS}
                direct.append(khl[bd] - khl[3] if gain[bd] >= TIE else 0.0)
            p, dr = np.array(plc), np.array(direct)
            out.append({"collection": ds, "judge": j, "n": n, "placebo_mean": float(p.mean()), "placebo_use": float(np.mean(use)),
                        "placebo_hurt": float((p < -TIE).mean()), "placebo_help": float((p > TIE).mean()),
                        "direct_mean": float(dr.mean()), "direct_hurt": float((dr < -TIE).mean())})
            print(f"    {ds:<12} {short(j):<22} {p.mean():>+13.4f} {np.mean(use):>5.2f} {(p < -TIE).mean():>9.2f} {(p > TIE).mean():>9.2f}   "
                  f"{dr.mean():>+12.4f} {(dr < -TIE).mean():>9.2f}")
    for label, sel in [(ds, [r for r in out if r["collection"] == ds]) for ds in frames] + [("all", out)]:
        pm = np.array([r["placebo_mean"] for r in sel])
        dm = np.array([r["direct_mean"] for r in sel])
        print(f"    {label:<12} placebo: mean {pm.mean():+.4f}, cells above +0.005: {int((pm > TIE).sum())}, below −0.005: {int((pm < -TIE).sum())} of {len(sel)}, "
              f"P(draw < −0.005) {np.mean([r['placebo_hurt'] for r in sel]):.3f}   direct: mean {dm.mean():+.4f}, above {int((dm > TIE).sum())}, below {int((dm < -TIE).sum())}, "
              f"P(draw < −0.005) {np.mean([r['direct_hurt'] for r in sel]):.3f}")
    return out


# ───────────────────────────── selftest ─────────────────────────────

def selftest() -> None:
    n_ok = 0

    def check(cond, label):
        nonlocal n_ok
        if not cond:
            sys.exit(f"SELFTEST FAILED: {label}")
        n_ok += 1
        print(f"  ok  {label}")

    rng = np.random.default_rng(11)
    rows = []
    cut = {1: 0.35, 2: 0.1, 3: 0.0, 4: 0.0, 5: 0.2}
    for q in range(50):
        for c in range(10):
            h = int(rng.integers(0, 4))
            lat = h + rng.normal(0, 0.7) + 0.4
            for l, cc in cut.items():
                for letter in "abc":
                    for run in (1, 2):
                        s = int(np.clip(np.round(lat - cc + rng.normal(0, 0.3)), 0, 3))
                        rows.append(("j", f"L{l}_{letter}", l, "dl21", str(q), f"d{c}", run, float(s), True, h))
    df = pd.DataFrame(rows, columns="model_id prompt_id politeness_level dataset qid docid run score parse_ok human".split())
    ok = st.ok_rows(df)
    qk = QKappa(ok, 3)
    vk = r3.variant_kappas(df)
    kv = qk.kappas()
    check(all(abs(kv[i] - vk[v]) < 1e-9 for i, v in enumerate(qk.variants)), "wrapper kappas from per-query counts equal the row-level ones")
    lk = r3.level_kappas(df)
    check(all(abs(qk.dk(kv)[l] - (lk[l] - lk[3])) < 1e-9 for l in OTHER), "level differences equal the paper's convention (mean of wrapper kappas)")
    nz = wrapper_noise(kv, qk.level)
    import scipy.stats as ss
    fref = ss.f_oneway(*[kv[qk.level == l] for l in LEVELS])
    check(abs(nz["F"] - fref.statistic) < 1e-8 and abs(nz["p"] - fref.pvalue) < 1e-10 and
          abs(nz["sd"] - rp.noise_floor(df)["sd_within"]) < 1e-9 and abs(nz["se_diff"] - rp.noise_floor(df)["se_diff"]) < 1e-9,
          "F test equals scipy's one-way ANOVA; wrapper s.d. equals the noise floor of round3_pairs")

    cm = np.array([[30.0, 5, 2, 1], [8, 20, 6, 2], [2, 7, 18, 6], [1, 2, 6, 15]])
    from sklearn.metrics import cohen_kappa_score
    hh, jj = np.nonzero(cm)
    rep = cm[hh, jj].astype(int)
    a, b = np.repeat(hh, rep) >= 2, np.repeat(jj, rep) >= 2
    check(abs(kappa_binary(cm) - cohen_kappa_score(a, b)) < 1e-12, "binary kappa equals sklearn's on the cut labels")
    cell = rp.FastCell(rp.prep(df), 3, None)
    one = np.ones(len(cell.qids))
    before = cell.evaluate(one)
    with kappa_as(kappa_binary):
        binary = cell.evaluate(one)
    after = cell.evaluate(one)
    okb = ok.assign(hb=(ok.human >= 2).astype(int), sb=(ok.score >= 2).astype(int))
    kb = okb.groupby("prompt_id").apply(lambda g: cohen_kappa_score(g.hb, g.sb))
    lvl = ok.drop_duplicates("prompt_id").set_index("prompt_id").politeness_level
    kbl = kb.groupby(lvl).mean()
    check(all(abs(binary[l]["obs"] - (kbl[l] - kbl[3])) < 1e-9 for l in OTHER) and all(abs(before[l]["obs"] - after[l]["obs"]) < 1e-15 for l in OTHER)
          and st.kappa_cm is not kappa_binary, "binary evaluation equals the row-level binary kappas, and the weighted kappa is restored afterwards")
    delta, drift = offsets(cell, False)
    d0, D0 = r3.delta_and_D(df)
    check(abs(delta - d0) < 1e-9 and all(abs(drift[l] - D0[l]) < 1e-9 for l in OTHER), "Δ and D from the cell's counts equal the paper's")
    db, Db = offsets(cell, True)
    check(abs(db - (okb[okb.politeness_level == 3].sb.mean() - okb[okb.politeness_level == 3].hb.mean())) < 1e-9
          and abs(Db[1] - (okb[okb.politeness_level == 1].sb.mean() - okb[okb.politeness_level == 3].sb.mean())) < 1e-9,
          "binary Δ and D are differences of the share judged relevant")

    w = np.array([3.0, 1.0, 0.5, 0.25])
    cw = rp.FastCell(rp.prep(df), 3, None)
    weight_grades(cw, w)
    reps = {0: 12, 1: 4, 2: 2, 3: 1}                                  # the same weights as whole copies of the rows
    big = pd.concat([df[df.human == g].assign(docid=lambda x, i=i: x.docid + f"#{i}") for g, n in reps.items() for i in range(n)], ignore_index=True)
    cb = rp.FastCell(rp.prep(big), 3, None)
    ew, eb = cw.evaluate(one), cb.evaluate(np.ones(len(cb.qids)))
    check(all(abs(ew[l][k] - eb[l][k]) < 1e-9 for l in OTHER for k in ("obs", "m2", "m3", "m1")),
          "grade weights equal whole copies of the rows (observed and implied changes)")

    l3 = ok[ok.politeness_level == 3]
    raw3, h3 = l3.score.to_numpy(dtype=int), l3.human.to_numpy(dtype=int)
    z3 = l3.groupby(["qid", "docid"]).score.transform("mean").to_numpy(dtype=float)
    m3r = np.bincount(raw3, minlength=4) / len(raw3)
    cm3 = np.zeros((4, 4))
    np.add.at(cm3, (h3, raw3), 1.0)
    check(np.allclose(unstable_moved(raw3, h3, z3, 3, np.eye(4)), cm3), "rival: the identity transition leaves the neutral matrix unchanged")
    mp = np.bincount(ok[ok.politeness_level == 1].score.to_numpy(dtype=int), minlength=4) / (ok.politeness_level == 1).sum()
    t = st.transition(m3r, mp)
    mv = unstable_moved(raw3, h3, z3, 3, t)
    check(np.allclose(mv.sum(axis=0) / mv.sum(), mp) and np.allclose(mv.sum(axis=1), cm3.sum(axis=1)) and np.allclose(mv.sum(axis=0), (cm3 @ t).sum(axis=0)),
          "rival: the moved labels have the target score distribution and the human grades are untouched")
    ri = rival_cells(df, 3, None)
    cf = {c["level"]: c for c in st.counterfactual(df, 3)}
    check(cf[1]["m3"] > ri[1] > cf[1]["m2"] - 0.01 and cf[1]["obs"] > 0.01,
          "synthetic threshold-shift judge: the directional model implies more than the direction-blind rival")
    f = fit(np.array([0.01, 0.02, -0.01, 0.04]), np.array([0.01, 0.02, -0.01, 0.04]))
    g = fit(np.array([0.03, 0.04, 0.05]), np.array([0.02, 0.03, 0.04]))
    check(abs(f["share"] - 1) < 1e-12 and abs(f["r2c"] - 1) < 1e-12 and abs(f["slope"] - 1) < 1e-9 and abs(g["share"] - (1 - 3e-4 / 5e-3)) < 1e-9
          and abs(g["r2c"] - (1 - 3e-4 / 2e-4)) < 1e-9 and abs(g["intercept"] - 0.01) < 1e-9,
          "fit: share, centred R² and the calibration line on worked examples")
    print(f"selftest: {n_ok} checks passed")


def main():
    global JUDGES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dataset", nargs="+", default=["dl21", "dl22", "antique", "treccovid", "product23"])
    ap.add_argument("--sections", nargs="+", default=["N", "S", "R", "P"], choices=["N", "S", "R", "P"])
    ap.add_argument("--all-judges", action="store_true")
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--draws", type=int, default=500)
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
    print(f"ROUND-4 ROBUSTNESS  git {b4.git_hash()}  datasets {args.dataset}  sections {args.sections}")
    frames = {}
    for ds in args.dataset:
        df = fu.load_rows(ds, data_dir, dict(x.split("=", 1) for x in args.qrels_file), models=None if args.all_judges else JUDGES)
        if df is not None:
            frames[ds] = df
    if args.all_judges:
        present = set().union(*(set(df.model_id.unique()) for df in frames.values()))
        JUDGES = tuple([j for j in JUDGES if j in present] + sorted(present - set(JUDGES)))
        st.JUDGES = JUDGES
        print("judges:", ", ".join(JUDGES))
    res = {"git": b4.git_hash(), "datasets": list(frames), "sections": args.sections}
    if "N" in args.sections:
        res["N"] = section_N(frames, args.boot)
    if "S" in args.sections:
        res["S"] = section_S(frames)
    if "R" in args.sections:
        res["R"] = section_R(frames)
    if "P" in args.sections:
        res["P"] = section_P(frames, args.draws)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
        print(f"\n[json] {args.json}")


if __name__ == "__main__":
    main()
