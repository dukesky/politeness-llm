"""A margin-free view of the tone effects (post hoc; written after the fifth independent review).

Linearly weighted kappa rewards matching marginals, so "the mean moved toward the assessors'
and kappa rose" is partly arithmetic.  This script asks what is left when the marginals are
taken out, in two ways.  Nothing here changes a registered prediction or its verdict.

    [A] ordinal AUC against the human grades: over all pairs of query-document pairs with
        different human grades, the probability that the judge's score orders them the same way
        (ties count one half).  The score is the mean of a wrapper's runs on the pair.  It does
        not change under any monotone relabelling of the judge's scale, so a pure shift of the
        thresholds leaves it where it was, up to ties.  Level value = mean over the level's
        wrappers, as for kappa.  Reported beside kappa for every tone cell, with a standard
        error that counts the sampling of queries and the variation between wrappers.
    [B] summaries that say where the AUC moves: by tone level, and separately for the cells whose
        kappa rises or falls by at least 0.02.
        (A second reading, kappa after every wrapper is re-cut to one grade distribution, was
        tried and dropped: on a four-grade scale the re-cut has to split large groups of tied
        pairs at random, which lowers kappa for any wrapper whose distribution differs from the
        reference, whatever the wrapper does.)
    [C] the same reading for the control conditions of round 4 (and for the judge served
        by two providers), when the round-4 records are present.

Usage:
    python scripts/round4_invariant.py --data-dir $DATA_DIR [--json out.json]
    python scripts/round4_invariant.py --data-dir $DATA_DIR --dataset dl19 dl20 --all-judges \
        --qrels-file dl19=... --qrels-file dl20=... --no-controls
    python scripts/round4_invariant.py --selftest
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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
SEED = 20261223
BOOT = 500
GRID = 37                      # scores 0..3 in steps of 1/12: means of one to four runs fall on it


def short(j: str) -> str:
    return j.split("/")[1]


def auc_table(t: np.ndarray) -> float:
    """Ordinal AUC from counts t[human grade, score bin] (bins ascending)."""
    below = np.cumsum(t, axis=1) - t                     # same grade, strictly lower score
    conc = pairs = 0.0
    for g in range(t.shape[0]):
        for h in range(g + 1, t.shape[0]):
            conc += float((below[g] * t[h]).sum()) + 0.5 * float((t[g] * t[h]).sum())
            pairs += float(t[g].sum() * t[h].sum())
    return float("nan") if pairs == 0 else conc / pairs


class Cell:
    """One judge on one collection: per-query tables for kappa (analysis scale) and for the
    ordinal AUC (pair means of the raw score, by wrapper)."""

    def __init__(self, d: pd.DataFrame, top: int):
        ok = st.ok_rows(d)
        if "score_raw" not in ok.columns:
            ok = ok.assign(score_raw=ok.score)
        self.qids = pd.Index(ok.qid.astype(str).unique())
        self.variants = sorted(ok.prompt_id.unique())
        vi = {v: i for i, v in enumerate(self.variants)}
        lvl = ok.drop_duplicates("prompt_id").set_index("prompt_id").politeness_level.astype(int)
        self.level = np.array([int(lvl[v]) for v in self.variants])
        q = self.qids.get_indexer(ok.qid.astype(str))
        self.cm = np.zeros((len(self.qids), len(self.variants), top + 1, top + 1))
        np.add.at(self.cm, (q, ok.prompt_id.map(vi).to_numpy(), ok.human.to_numpy(dtype=int), ok.score.to_numpy(dtype=int)), 1.0)
        pm = ok.groupby(["qid", "docid", "prompt_id"], sort=False).agg(s=("score_raw", "mean"), h=("human", "first")).reset_index()
        b = np.rint(pm.s.to_numpy(dtype=float) * 12).astype(int)
        if not np.allclose(pm.s.to_numpy(dtype=float) * 12, b, atol=1e-6):
            sys.exit("ERROR: a pair has more than four runs of one wrapper; the score grid is too coarse.")
        self.tab = np.zeros((len(self.qids), len(self.variants), top + 1, GRID))
        np.add.at(self.tab, (self.qids.get_indexer(pm.qid.astype(str)), pm.prompt_id.map(vi).to_numpy(), pm.h.to_numpy(dtype=int), b), 1.0)

    def values(self, w=None) -> tuple:
        """Per wrapper: kappa and ordinal AUC."""
        cm = self.cm.sum(axis=0) if w is None else np.tensordot(w, self.cm, axes=(0, 0))
        tab = self.tab.sum(axis=0) if w is None else np.tensordot(w, self.tab, axes=(0, 0))
        n = range(len(self.variants))
        return np.array([st.kappa_cm(cm[i]) for i in n]), np.array([auc_table(tab[i]) for i in n])

    def at_or_above(self) -> dict:
        """Shares of labels at or above each grade (analysis scale): the assessors' on the neutral
        rows, and the judge's at every level.  Where the judge's curve lies above the assessors'
        its thresholds sit too low."""
        tot = self.cm.sum(axis=0)
        k = tot.shape[-1]
        tail = lambda v: [float(v[g:].sum() / v.sum()) for g in range(1, k)]
        out = {"human": tail(tot[self.level == 3].sum(axis=0).sum(axis=1))}
        for l in np.unique(self.level):
            out[f"L{int(l)}"] = tail(tot[self.level == l].sum(axis=0).sum(axis=0))
        return out

    def by_level(self, x: np.ndarray, levels=LEVELS) -> dict:
        return {l: float(x[self.level == l].mean()) for l in levels if (self.level == l).any()}


def pooled_sd(x: np.ndarray, level: np.ndarray) -> float:
    ss = df = 0.0
    for l in np.unique(level):
        g = x[level == l]
        if len(g) > 1:
            ss += float(((g - g.mean()) ** 2).sum())
            df += len(g) - 1
    return float(np.sqrt(ss / df)) if df else float("nan")


def cell_rows(cell: Cell, ws: list, others=OTHER, ref=3) -> list:
    """Per level: kappa and AUC changes against the reference level, each with a z score whose
    standard error has a query-bootstrap and a between-wrapper component."""
    kv, av = cell.values()
    sk, sa = pooled_sd(kv, cell.level), pooled_sd(av, cell.level)
    k, a = cell.by_level(kv, others + (ref,)), cell.by_level(av, others + (ref,))
    draws = [cell.values(w) for w in ws]
    out = []
    for l in others:
        if l not in k:
            continue
        dk = np.array([cell.by_level(d[0], (l, ref))[l] - cell.by_level(d[0], (l, ref))[ref] for d in draws])
        da = np.array([cell.by_level(d[1], (l, ref))[l] - cell.by_level(d[1], (l, ref))[ref] for d in draws])
        n_l, n_r = int((cell.level == l).sum()), int((cell.level == ref).sum())
        f = 1.0 / n_l + 1.0 / n_r
        out.append({"level": l, "k_ref": k[ref], "auc_ref": a[ref], "dk": k[l] - k[ref], "dauc": a[l] - a[ref],
                    "dk_z": float((k[l] - k[ref]) / np.sqrt(dk.var(ddof=1) + sk ** 2 * f)),
                    "dauc_z": float((a[l] - a[ref]) / np.sqrt(da.var(ddof=1) + sa ** 2 * f)),
                    "dauc_ci": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))], "sd_k": sk, "sd_auc": sa})
    return out


def weights(qsets: dict, boot: int, rng) -> dict:
    """One draw of queries per replicate, shared by the judges of a collection."""
    union = sorted(set().union(*(set(q) for q in qsets.values())))
    ws = [rng.multinomial(len(union), np.full(len(union), 1.0 / len(union))).astype(float) for _ in range(boot)]
    ui = pd.Index(union)
    return {k: [w[ui.get_indexer(q)] for w in ws] for k, q in qsets.items()}


def summary(rows: list, label: str) -> dict:
    dk = np.array([r["dk"] for r in rows])
    da = np.array([r["dauc"] for r in rows])
    up, down = dk >= 0.02, dk <= -0.02
    z2 = [r for r in rows if abs(r["dauc_z"]) > 2]
    out = {"cells": len(rows), "dk_absmax": float(np.abs(dk).max()), "dk_sd": float(dk.std(ddof=1)), "dauc_absmax": float(np.abs(da).max()),
           "dauc_sd": float(da.std(ddof=1)), "dauc_absmed": float(np.median(np.abs(da))), "dk_absmed": float(np.median(np.abs(dk))),
           "n_dk_z2": int(sum(abs(r["dk_z"]) > 2 for r in rows)), "n_dauc_z2": len(z2), "n_dauc_z2_neg": int(sum(r["dauc"] < 0 for r in z2)),
           "corr": float(np.corrcoef(dk, da)[0, 1]),
           "up": int(up.sum()), "up_dauc_med": float(np.median(da[up])) if up.any() else float("nan"),
           "up_dauc_range": [float(da[up].min()), float(da[up].max())] if up.any() else None,
           "up_dauc_z2": int(sum(abs(r["dauc_z"]) > 2 for r, b in zip(rows, up) if b)),
           "down": int(down.sum()), "down_dauc_med": float(np.median(da[down])) if down.any() else float("nan"),
           "down_dauc_range": [float(da[down].min()), float(da[down].max())] if down.any() else None,
           "down_dauc_z2": int(sum(abs(r["dauc_z"]) > 2 for r, b in zip(rows, down) if b)),
           "auc_ref_range": [float(min(r["auc_ref"] for r in rows)), float(max(r["auc_ref"] for r in rows))],
           "sd_auc_med": float(np.median([r["sd_auc"] for r in rows])), "sd_k_med": float(np.median([r["sd_k"] for r in rows]))}
    print(f"    {label}: {out['cells']} cells.  Δκ: s.d. {out['dk_sd']:.4f}, median |Δκ| {out['dk_absmed']:.4f}, largest {out['dk_absmax']:.4f}, beyond two s.e. {out['n_dk_z2']}.  "
          f"ΔAUC: s.d. {out['dauc_sd']:.4f}, median |ΔAUC| {out['dauc_absmed']:.4f}, largest {out['dauc_absmax']:.4f}, beyond two s.e. {out['n_dauc_z2']} ({out['n_dauc_z2_neg']} negative).")
    print(f"      correlation of Δκ and ΔAUC {out['corr']:+.2f};  wrapper s.d.: κ {out['sd_k_med']:.4f}, AUC {out['sd_auc_med']:.4f};  AUC at the reference {out['auc_ref_range'][0]:.3f}–{out['auc_ref_range'][1]:.3f}")
    if out["up"]:
        print(f"      κ rises by ≥ 0.02 in {out['up']} cells: median ΔAUC {out['up_dauc_med']:+.4f}, range {out['up_dauc_range'][0]:+.4f} to {out['up_dauc_range'][1]:+.4f}, beyond two s.e. {out['up_dauc_z2']}")
    if out["down"]:
        print(f"      κ falls by ≥ 0.02 in {out['down']} cells: median ΔAUC {out['down_dauc_med']:+.4f}, range {out['down_dauc_range'][0]:+.4f} to {out['down_dauc_range'][1]:+.4f}, beyond two s.e. {out['down_dauc_z2']}")
    return out


def section_tone(frames: dict, boot: int) -> dict:
    print("\n" + "=" * 118)
    print("[A], [B] tone cells.  Δκ and ΔAUC against the neutral level (z: query bootstrap and wrapper variation, as in")
    print("    round4_robustness [N]).")
    print("=" * 118)
    print(f"    {'collection':<11} {'judge':<22} {'κ(L3)':>6} {'AUC(L3)':>7}   " + "  ".join(f"{'L%d: Δκ (z)    ΔAUC (z)' % l:>31}" for l in OTHER))
    rng = np.random.default_rng(SEED)
    rows = []
    thresholds = []
    for ds, df in frames.items():
        top = int(df.human.max())
        cells = {j: Cell(df[df.model_id == j], top) for j in JUDGES if (df.model_id == j).any()}
        thresholds += [{"collection": ds, "judge": j, **c.at_or_above()} for j, c in cells.items()]
        ws = weights({j: c.qids for j, c in cells.items()}, boot, rng)
        for j, c in cells.items():
            rr = cell_rows(c, ws[j])
            txt = ""
            for r in rr:
                r.update({"collection": ds, "judge": j})
                txt += f"  {r['dk']:>+8.4f} ({r['dk_z']:>+4.1f}) {r['dauc']:>+8.4f} ({r['dauc_z']:>+4.1f})"
            rows += rr
            print(f"    {ds:<11} {short(j):<22} {rr[0]['k_ref']:>6.3f} {rr[0]['auc_ref']:>7.3f} {txt}")
    print()
    res = {"cells": rows, "thresholds": thresholds, "summary": {"all": summary(rows, "all")}}
    for ds in frames:
        res["summary"][ds] = summary([r for r in rows if r["collection"] == ds], ds)
    res["by_level"] = {}
    for l in OTHER:
        v = np.array([r["dauc"] for r in rows if r["level"] == l])
        zz = [r for r in rows if r["level"] == l and abs(r["dauc_z"]) > 2]
        res["by_level"][l] = {"mean": float(v.mean()), "negative": int((v < 0).sum()), "cells": len(v), "z2": len(zz), "z2_neg": int(sum(r["dauc"] < 0 for r in zz))}
        print(f"    L{l}: mean ΔAUC {v.mean():+.4f}, negative in {int((v < 0).sum())}/{len(v)}, beyond two s.e. {len(zz)} ({res['by_level'][l]['z2_neg']} negative)")
    by = {}
    for r in rows:
        by.setdefault(r["judge"], []).append(r)
    print("    per judge (cells; |Δκ| ≥ 0.02; Δκ beyond two s.e.; largest |Δκ|; largest |ΔAUC|; ΔAUC beyond two s.e.):")
    res["per_judge"] = {}
    for j, v in by.items():
        pj = {"cells": len(v), "big": int(sum(abs(r["dk"]) >= 0.02 for r in v)), "dk_z2": int(sum(abs(r["dk_z"]) > 2 for r in v)),
              "dk_absmax": float(max(abs(r["dk"]) for r in v)), "dauc_absmax": float(max(abs(r["dauc"]) for r in v)),
              "dauc_z2": int(sum(abs(r["dauc_z"]) > 2 for r in v))}
        res["per_judge"][j] = pj
        print(f"      {short(j):<24} {pj['cells']:>3} {pj['big']:>4} {pj['dk_z2']:>4}   {pj['dk_absmax']:.4f}   {pj['dauc_absmax']:.4f} {pj['dauc_z2']:>4}")
    return res


def section_controls(data_dir: Path, qrels_files: dict, boot: int) -> dict:
    import round4_analysis as ra
    import round4_control as rc
    frames, beside = rc.load(data_dir, qrels_files)
    frames = {k: v for k, v in frames.items() if rc.has_baseline(v) and v.politeness_level.isin(list(rc.CONDITIONS)).any()}
    print("\n" + "=" * 118)
    print("[C] control conditions of round 4 (three judges), the same two readings; L1 and L5 beside them where the")
    print("    baseline of the judge has them.")
    print("=" * 118)
    rng = np.random.default_rng(SEED + 1)
    names = {1: "L1", 5: "L5", 6: "filler", 7: "stripped", 8: "low", 9: "high"}
    rows = []
    by_ds = {}
    for k, df in frames.items():
        by_ds.setdefault(k[1], {})[k] = df[df.politeness_level.isin([3] + list(names))]
    for ds, group in by_ds.items():
        cells = {k: Cell(v, 3) for k, v in group.items()}
        ws = weights({k: c.qids for k, c in cells.items()}, boot, rng)
        for k, c in cells.items():
            others = tuple(l for l in names if (c.level == l).any())
            print(f"    {short(k[0])} — {ds}   κ(L3) {c.by_level(c.values()[0], (3,))[3]:.3f}  AUC(L3) {c.by_level(c.values()[1], (3,))[3]:.3f}")
            for r in cell_rows(c, ws[k], others):
                r.update({"judge": k[0], "collection": ds, "cond": names[r["level"]]})
                rows.append(r)
                print(f"      {r['cond']:<9} Δκ {r['dk']:>+8.4f} (z {r['dk_z']:>+4.1f})   ΔAUC {r['dauc']:>+8.4f} (z {r['dauc_z']:>+4.1f}) "
                      f"[{r['dauc_ci'][0]:+.4f}, {r['dauc_ci'][1]:+.4f}]")
    ctl = [r for r in rows if r["cond"] not in ("L1", "L5")]
    print()
    res = {"cells": rows, "summary": summary(ctl, "control cells")}
    for cond in ("stripped", "filler", "low", "high"):
        sel = [r for r in ctl if r["cond"] == cond]
        print(f"    {cond:<9} ΔAUC {min(r['dauc'] for r in sel):+.4f} .. {max(r['dauc'] for r in sel):+.4f}; beyond two s.e. in {sum(abs(r['dauc_z']) > 2 for r in sel)}/{len(sel)}")
    # the judge served by two providers: neutral level at each
    prov = []
    for k, old in beside.items():
        new = frames.get(k)
        if new is None:
            continue
        a = new[new.politeness_level == 3].assign(politeness_level=1)
        a = a.assign(prompt_id=a.prompt_id + "@new")
        both = pd.concat([old[old.politeness_level == 3], a], ignore_index=True)
        c = Cell(both, 3)
        w = weights({k: c.qids}, boot, rng)[k]
        r = cell_rows(c, w, (1,))[0]
        r.update({"judge": k[0], "collection": k[1]})
        prov.append(r)
        print(f"    provider, {short(k[0])} — {k[1]}: new − earlier at L3: Δκ {r['dk']:+.4f} (z {r['dk_z']:+.1f})   ΔAUC {r['dauc']:+.4f} (z {r['dauc_z']:+.1f})")
    res["provider"] = prov
    return res


# ───────────────────────────── selftest ─────────────────────────────

def selftest() -> None:
    n_ok = 0

    def check(cond, label):
        nonlocal n_ok
        if not cond:
            sys.exit(f"SELFTEST FAILED: {label}")
        n_ok += 1
        print(f"  ok  {label}")

    rng = np.random.default_rng(3)
    h = rng.integers(0, 4, 400)
    s = np.clip(np.round((h + rng.normal(0, 1.0, 400)) * 2) / 2, 0, 3)
    t = np.zeros((4, GRID))
    np.add.at(t, (h, np.rint(s * 12).astype(int)), 1.0)
    conc = pairs = 0.0
    for i in range(400):
        for j in range(400):
            if h[i] < h[j]:
                pairs += 1
                conc += 1.0 if s[i] < s[j] else (0.5 if s[i] == s[j] else 0.0)
    check(abs(auc_table(t) - conc / pairs) < 1e-12, "ordinal AUC from the count table equals the pair-by-pair definition (ties one half)")
    t2 = np.zeros((4, GRID))
    np.add.at(t2, (h, np.rint(np.minimum(s, 2.0) * 12).astype(int)), 1.0)      # merge the top score values
    t3 = np.zeros((4, 2 * GRID))
    t3[:, ::2] = t                                                              # an order-preserving relabelling
    check(abs(auc_table(t3) - auc_table(t)) < 1e-15 and auc_table(t2) < auc_table(t),
          "an order-preserving relabelling leaves the AUC unchanged; merging score values creates ties and lowers it here")

    rows = []
    cut = {1: 0.4, 2: 0.0, 3: 0.0, 4: -0.3, 5: 0.2}
    for q in range(60):
        for c in range(10):
            hh = int(rng.integers(0, 4))
            lat = hh + rng.normal(0, 0.7) + 0.4
            for l, cc in cut.items():
                for letter in "abc":
                    for run in (1, 2):
                        sc = int(np.clip(np.round(lat - cc + rng.normal(0, 0.3)), 0, 3))
                        rows.append(("j", f"L{l}_{letter}", l, "dl21", str(q), f"d{c}", run, float(sc), True, hh))
    df = pd.DataFrame(rows, columns="model_id prompt_id politeness_level dataset qid docid run score parse_ok human".split())
    cell = Cell(df, 3)
    kv, av = cell.values()
    vk = r3.variant_kappas(df)
    check(all(abs(kv[i] - vk[v]) < 1e-9 for i, v in enumerate(cell.variants)), "wrapper kappas equal the row-level ones")
    pm = df.groupby(["qid", "docid", "prompt_id"]).agg(s=("score", "mean"), h=("human", "first")).reset_index()
    g = pm[pm.prompt_id == cell.variants[0]]
    hs, ss = g.h.to_numpy(), g.s.to_numpy()
    lt = hs[:, None] < hs[None, :]
    ref = ((ss[:, None] < ss[None, :]) * lt + 0.5 * (ss[:, None] == ss[None, :]) * lt).sum() / lt.sum()
    check(abs(av[0] - ref) < 1e-12, "wrapper AUC equals the pair-by-pair value on the pair means")
    one = np.ones(len(cell.qids))
    w = rng.multinomial(len(one), one / len(one)).astype(float)
    rep = np.repeat(np.arange(len(one)), w.astype(int))
    dfb = pd.concat([df[df.qid == cell.qids[i]].assign(qid=f"{cell.qids[i]}#{n}") for n, i in enumerate(rep)], ignore_index=True)
    cb = Cell(dfb, 3)
    check(all(np.allclose(cell.values(w)[i], cb.values()[i]) for i in range(2)), "weighted values equal the values on the resampled rows")
    ta = cell.at_or_above()
    okr = st.ok_rows(df)
    l1 = okr[okr.politeness_level == 1]
    check(abs(ta["L1"][1] - float((l1.score >= 2).mean())) < 1e-12 and abs(ta["human"][0] - float((okr[okr.politeness_level == 3].human >= 1).mean())) < 1e-12
          and ta["L1"][0] < ta["L3"][0], "shares at or above a grade equal the row-level shares; the stricter level lies below the neutral one")
    rr = {r["level"]: r for r in cell_rows(cell, [rng.multinomial(len(one), one / len(one)).astype(float) for _ in range(60)])}
    check(abs(rr[1]["dk"]) > 0.02 and abs(rr[4]["dk"]) > 0.02 and all(abs(rr[l]["dauc"]) < 0.01 for l in OTHER),
          "synthetic threshold-shift judge: kappa moves with the cut, the AUC stays within 0.01")
    noisy = df.copy()
    sel = noisy.politeness_level == 5
    noisy.loc[sel, "score"] = np.clip(noisy.loc[sel, "score"] + rng.integers(-1, 2, int(sel.sum())), 0, 3)
    rn = {r["level"]: r for r in cell_rows(Cell(noisy, 3), [one, one * 1.0])}
    check(rn[5]["dauc"] < -0.02, "a level that adds noise lowers the AUC")
    print(f"selftest: {n_ok} checks passed")


def main():
    global JUDGES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dataset", nargs="+", default=["dl21", "dl22", "antique", "treccovid", "product23"])
    ap.add_argument("--all-judges", action="store_true")
    ap.add_argument("--no-controls", action="store_true")
    ap.add_argument("--boot", type=int, default=BOOT)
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
    print(f"ROUND-4 INVARIANT  git {b4.git_hash()}  datasets {args.dataset}")
    frames = {}
    for ds in args.dataset:
        df = fu.load_rows(ds, data_dir, qf, models=None if args.all_judges else JUDGES)
        if df is not None:
            frames[ds] = df
    if args.all_judges:
        present = set().union(*(set(df.model_id.unique()) for df in frames.values()))
        JUDGES = tuple([j for j in JUDGES if j in present] + sorted(present - set(JUDGES)))
        print("judges:", ", ".join(JUDGES))
    res = {"git": b4.git_hash(), "datasets": list(frames), "boot": args.boot, "tone": section_tone(frames, args.boot)}
    if not args.no_controls:
        res["controls"] = section_controls(data_dir, qf, args.boot)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
        print(f"\n[json] {args.json}")


if __name__ == "__main__":
    main()
