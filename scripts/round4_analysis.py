"""Round 4, after the unboxing: the control conditions read with the tools of round 3.

Post hoc.  Run only after `round4_control.py stepc` (it refuses before the Step B entry is in
paper/PREDICTIONS.md).  Nothing here changes a registered prediction or its verdict.

The round-3 tools are written for the five tone levels.  They are reused unchanged by giving a
control condition the slot of a level in a copy of the frame (the neutral level keeps slot 3):

    view "conditions":  TI -> 1, SL -> 2, SH -> 4, NF -> 5
    view "matched":     L1 -> 1, TI -> 2, NF -> 4, L5 -> 5   (a tone level beside its control)
    view "provider":    the neutral level of the earlier provider -> 3, of the new one -> 1

Sections
    [1] every control cell: drift, observed kappa change, and the change implied by the
        threshold-shift model (M3), the grade-blind move (M2) and the mean-only move (M1);
        query-bootstrap intervals; share of the observed changes each model reproduces
    [2] a tone level beside its control: L1 beside TI (terse imperative without the rudeness),
        L5 beside NF (neutral filler of the same length); differences with intervals
    [3] ordered model: threshold term and discrimination term of each condition
    [4] ordering of the pairs: neutral against a condition, beside neutral against neutral
    [5] the judge served by two providers: means, kappa, agreement between the providers beside
        agreement between two runs of one provider; the provider difference read as a level

Usage:
    python scripts/round4_analysis.py --data-dir $DATA_DIR [--json out.json] [--boot 1000]
    python scripts/round4_analysis.py --selftest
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

import round3_pairs as rp  # noqa: E402
import round3_stepc as r3  # noqa: E402
import round3_structure as st  # noqa: E402
import round4_control as rc  # noqa: E402

VIEW_COND = {7: 1, 8: 2, 9: 4, 6: 5}
VIEW_MATCHED = {1: 1, 7: 2, 6: 4, 5: 5}
NAME_COND = {1: "TI", 2: "SL", 4: "SH", 5: "NF"}
NAME_MATCHED = {1: "L1", 2: "TI", 4: "NF", 5: "L5"}
TIE = 0.005
SEED = 20261221
BOOT_M = 100
TOP = 3


def short(j: str) -> str:
    return j.split("/")[1]


def view(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """Copy of the frame with the neutral level and the mapped codes only, the codes renamed."""
    x = df[df.politeness_level.isin([3] + list(mapping))].copy()
    x["politeness_level"] = x.politeness_level.map({3: 3, **mapping}).astype(int)
    return x


class QMeans:
    """Per-query score sums per slot: mean drifts as functions of query weights."""

    def __init__(self, ok: pd.DataFrame, qids: pd.Index):
        q = qids.get_indexer(ok.qid.astype(str))
        self.s = np.zeros((len(qids), 6))
        self.n = np.zeros((len(qids), 6))
        lv = ok.politeness_level.to_numpy(dtype=int)
        np.add.at(self.s, (q, lv), ok.score.to_numpy(dtype=float))
        np.add.at(self.n, (q, lv), 1.0)

    def drift(self, w: np.ndarray) -> dict:
        m = (w @ self.s) / np.maximum(w @ self.n, 1e-12)
        return {l: float(m[l] - m[3]) for l in (1, 2, 4, 5)}


def wrapper_sd(cell) -> float:
    """Pooled s.d. of kappa between the wrappers of one slot (level or condition) of a cell."""
    tot = cell.cm.sum(axis=0)
    kv = np.array([st.kappa_cm(tot[i]) for i in range(tot.shape[0])])
    ss = df = 0.0
    for idx in cell.by_level.values():
        if len(idx) > 1:
            ss += float(((kv[idx] - kv[idx].mean()) ** 2).sum())
            df += len(idx) - 1
    return float(np.sqrt(ss / df))


def z_score(x: float, draws, sd_w: float) -> float:
    """x over a standard error with two components: the query bootstrap, and the wrapper s.d.
    for a difference of two three-wrapper means (the two overlap in part: the s.e. is on the high side)."""
    return float(x / np.sqrt(np.var(np.asarray(draws, dtype=float), ddof=1) + sd_w ** 2 * 2.0 / 3.0))


def ci(draws) -> list:
    a = np.asarray(draws, dtype=float)
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def block_cells(df: pd.DataFrame, mapping: dict) -> tuple:
    v = view(df, mapping)
    ok = rp.prep(v)
    cell = rp.FastCell(ok, TOP, None)
    return v, ok, cell, QMeans(ok, cell.qids)


def draw_weights(frames: dict, boot: int, seed: int) -> dict:
    """One multinomial draw of queries per collection and replicate, shared by its judges
    (as in round 3); returned per block, aligned with the block's own query index."""
    rng = np.random.default_rng(seed)
    qs = {k: pd.Index(df.qid.astype(str).unique()) for k, df in frames.items()}
    out = {k: [] for k in frames}
    for ds in sorted({k[1] for k in frames}):
        keys = [k for k in frames if k[1] == ds]
        union = sorted(set().union(*(set(qs[k]) for k in keys)))
        for _ in range(boot):
            w = rng.multinomial(len(union), np.full(len(union), 1.0 / len(union))).astype(float)
            for k in keys:
                out[k].append((pd.Index(union), w))
    return out


def aligned(draw, qids: pd.Index) -> np.ndarray:
    union, w = draw
    return w[union.get_indexer(qids)]


# ───────────────────────────── sections ─────────────────────────────

def section_cells(frames: dict, weights: dict, boot: int) -> dict:
    print("\n" + "=" * 118)
    print("[1] control cells.  D = mean under the condition − mean at L3; dk = κ(condition) − κ(L3), mean of the paraphrase")
    print("    kappas; M3 = threshold-shift model, M2 = grade-blind move, M1 = mean-only move (all from the L3 labels,")
    print(f"    no fitted parameter).  Intervals: 95% query bootstrap, B = {boot}.")
    print("=" * 118)
    print(f"    {'judge':<22} {'coll.':<8} {'cond':<4} {'D':>8} {'95% CI':>19} {'dk':>8} {'95% CI':>19} {'M3':>8} {'M2':>8} {'M1':>8}")
    rows, draws = [], []
    for k, df in frames.items():
        _, ok, cell, qm = block_cells(df, VIEW_COND)
        one = np.ones(len(cell.qids))
        pt, dpt = cell.evaluate(one), qm.drift(one)
        bs = [(cell.evaluate(aligned(w, cell.qids)), qm.drift(aligned(w, cell.qids))) for w in weights[k]]
        sdw = wrapper_sd(cell)
        for slot, name in NAME_COND.items():
            r = {"judge": k[0], "dataset": k[1], "cond": name, "D": dpt[slot], "D_ci": ci([b[1][slot] for b in bs]),
                 "dk": pt[slot]["obs"], "dk_ci": ci([b[0][slot]["obs"] for b in bs]),
                 "sd_w": sdw, "dk_z": z_score(pt[slot]["obs"], [b[0][slot]["obs"] for b in bs], sdw),
                 "m3": pt[slot]["m3"], "m2": pt[slot]["m2"], "m1": pt[slot]["m1"]}
            rows.append(r)
            draws.append([{f: b[0][slot][f] for f in ("obs", "m3", "m2", "m1")} for b in bs])
            print(f"    {short(k[0]):<22} {k[1]:<8} {name:<4} {r['D']:>+8.4f} [{r['D_ci'][0]:+.4f}, {r['D_ci'][1]:+.4f}] "
                  f"{r['dk']:>+8.4f} [{r['dk_ci'][0]:+.4f}, {r['dk_ci'][1]:+.4f}] {r['m3']:>+8.4f} {r['m2']:>+8.4f} {r['m1']:>+8.4f}")
    obs = np.array([r["dk"] for r in rows])
    out = {"cells": rows, "fit": {}}
    print()
    for key, label in (("m3", "threshold shift (M3)"), ("m2", "grade-blind (M2)"), ("m1", "mean only (M1)")):
        imp = np.array([r[key] for r in rows])
        sh = rp.share(obs, imp)
        shd = np.array([rp.share(np.array([d[b]["obs"] for d in draws]), np.array([d[b][key] for d in draws])) for b in range(boot)])
        lo, hi = rp.bc_interval(sh, shd)
        both = (np.abs(obs) >= TIE) & (np.abs(imp) >= TIE)
        same = int((np.sign(obs[both]) == np.sign(imp[both])).sum())
        slope = float((obs * imp).sum() / (imp * imp).sum())
        out["fit"][key] = {"share": sh, "share_ci": [lo, hi], "sign": [same, int(both.sum())], "med_abs": float(np.median(np.abs(obs - imp))),
                           "max_abs": float(np.abs(obs - imp).max()), "slope": slope}
        print(f"    {label:<22} share of the observed changes reproduced {sh:+.3f}  [{lo:+.3f}, {hi:+.3f}]   sign {same}/{int(both.sum())}   "
              f"median |obs − implied| {np.median(np.abs(obs - imp)):.4f}   slope obs on implied {slope:.2f}")
    sig = sum(1 for r in rows if r["dk_ci"][0] > 0 or r["dk_ci"][1] < 0)
    sigd = sum(1 for r in rows if r["D_ci"][0] > 0 or r["D_ci"][1] < 0)
    out["n_dk_excl0"], out["n_D_excl0"] = sig, sigd
    out["n_dk_z2"] = sum(1 for r in rows if abs(r["dk_z"]) > 2)
    print(f"    intervals excluding zero: drift {sigd}/{len(rows)}, kappa change {sig}/{len(rows)}; "
          f"kappa change beyond two s.e. once the variation between wrappers is added: {out['n_dk_z2']}/{len(rows)} "
          f"({', '.join(short(r['judge']) + ' ' + r['dataset'] + ' ' + r['cond'] for r in rows if abs(r['dk_z']) > 2)})")
    for name in ("NF", "TI", "SL", "SH"):
        sel = [r for r in rows if r["cond"] == name]
        print(f"    {name}: drift excludes zero in {sum(1 for r in sel if r['D_ci'][0] > 0 or r['D_ci'][1] < 0)}/{len(sel)}, "
              f"kappa change in {sum(1 for r in sel if r['dk_ci'][0] > 0 or r['dk_ci'][1] < 0)}/{len(sel)}")
    return out


def section_matched(frames: dict, weights: dict, boot: int) -> list:
    print("\n" + "=" * 118)
    print("[2] a tone level beside its control (same judge, same provider, same pairs).  TI is an L1 wrapper without the")
    print("    rude parts; NF is the neutral wrapper padded to the length of L5.  ratio = D(control) / D(tone level).")
    print("=" * 118)
    out = []
    for k, df in frames.items():
        _, ok, cell, qm = block_cells(df, VIEW_MATCHED)
        one = np.ones(len(cell.qids))
        pt, dpt = cell.evaluate(one), qm.drift(one)
        bs = [(cell.evaluate(aligned(w, cell.qids)), qm.drift(aligned(w, cell.qids))) for w in weights[k]]
        m = ok.groupby(["pair", "politeness_level"]).score_raw.mean().unstack("politeness_level")
        rho = m.corr(method="spearman")
        sdw = wrapper_sd(cell)
        r = {"judge": k[0], "dataset": k[1], "sd_w": sdw}
        for tone, ctrl, a, b in (("L1", "TI", 1, 2), ("L5", "NF", 5, 4)):
            r[f"{tone}_{ctrl}"] = {
                "D_tone": dpt[a], "D_tone_ci": ci([x[1][a] for x in bs]), "D_ctrl": dpt[b], "D_ctrl_ci": ci([x[1][b] for x in bs]),
                "D_diff": dpt[a] - dpt[b], "D_diff_ci": ci([x[1][a] - x[1][b] for x in bs]),
                "ratio": dpt[b] / dpt[a] if abs(dpt[a]) >= 0.02 else None,
                "ratio_ci": ci([x[1][b] / x[1][a] for x in bs if abs(x[1][a]) > 1e-9]) if abs(dpt[a]) >= 0.02 else None,
                "dk_tone": pt[a]["obs"], "dk_tone_ci": ci([x[0][a]["obs"] for x in bs]),
                "dk_tone_z": z_score(pt[a]["obs"], [x[0][a]["obs"] for x in bs], sdw),
                "dk_ctrl_z": z_score(pt[b]["obs"], [x[0][b]["obs"] for x in bs], sdw),
                "dk_diff_z": z_score(pt[a]["obs"] - pt[b]["obs"], [x[0][a]["obs"] - x[0][b]["obs"] for x in bs], sdw),
                "dk_ctrl": pt[b]["obs"], "dk_ctrl_ci": ci([x[0][b]["obs"] for x in bs]),
                "dk_diff": pt[a]["obs"] - pt[b]["obs"], "dk_diff_ci": ci([x[0][a]["obs"] - x[0][b]["obs"] for x in bs]),
                "rho_tone_ctrl": float(rho.loc[a, b]), "rho_tone_L3": float(rho.loc[a, 3]), "rho_ctrl_L3": float(rho.loc[b, 3])}
            c = r[f"{tone}_{ctrl}"]
            ratio = "   n/a (|D| < 0.02)" if c["ratio"] is None else f"{c['ratio']:>5.2f} [{c['ratio_ci'][0]:.2f}, {c['ratio_ci'][1]:.2f}]"
            print(f"    {short(k[0]):<22} {k[1]:<8} D({tone}) {c['D_tone']:+.4f}  D({ctrl}) {c['D_ctrl']:+.4f}  ratio {ratio}  "
                  f"D({tone})−D({ctrl}) {c['D_diff']:+.4f} [{c['D_diff_ci'][0]:+.4f}, {c['D_diff_ci'][1]:+.4f}]")
            print(f"    {'':<31} dk({tone}) {c['dk_tone']:+.4f} (z {c['dk_tone_z']:+.1f})  dk({ctrl}) {c['dk_ctrl']:+.4f} (z {c['dk_ctrl_z']:+.1f})  difference {c['dk_diff']:+.4f} "
                  f"[{c['dk_diff_ci'][0]:+.4f}, {c['dk_diff_ci'][1]:+.4f}] (z {c['dk_diff_z']:+.1f})   pair scores, Spearman: {tone}–{ctrl} {c['rho_tone_ctrl']:.3f}, "
                  f"{tone}–L3 {c['rho_tone_L3']:.3f}, {ctrl}–L3 {c['rho_ctrl_L3']:.3f}")
        out.append(r)
    return out


def section_ordered(frames: dict, weights: dict) -> list:
    print("\n" + "=" * 118)
    print("[3] ordered model  P(score ≤ k | grade g, condition c) = Φ(τ_k + δ_c − (1 + γ_c) η_g).  δ > 0: every threshold")
    print("    moves up (stricter); γ: relative change of the discrimination between human grades.  share = part of the")
    print(f"    deviance the conditions explain that the threshold terms alone / the discrimination terms alone explain.  B = {BOOT_M}.")
    print("=" * 118)
    out = []
    for k, df in frames.items():
        _, ok, cell, _ = block_cells(df, VIEW_COND)
        oc = rp.OrderedCell(ok, TOP)
        idx = oc.qids
        res = oc.analyse([aligned(w, idx) for w in weights[k][:BOOT_M]])
        r = {"judge": k[0], "dataset": k[1], "share_shift": res["share_shift"], "share_slope": res["share_slope"], "dev": res["dev_tone"],
             "delta": {NAME_COND[l]: res["delta"][l] for l in NAME_COND}, "gamma": {NAME_COND[l]: res["gamma"][l] for l in NAME_COND},
             "delta_ci": {NAME_COND[l]: res["delta_ci"][l] for l in NAME_COND}, "gamma_ci": {NAME_COND[l]: res["gamma_ci"][l] for l in NAME_COND}}
        out.append(r)
        print(f"    {short(k[0]):<22} {k[1]:<8} share threshold {r['share_shift']:.2f}  discrimination {r['share_slope']:.2f}")
        for name in ("NF", "TI", "SL", "SH"):
            print(f"    {'':<31} {name}: δ {r['delta'][name]:+.3f} [{r['delta_ci'][name][0]:+.3f}, {r['delta_ci'][name][1]:+.3f}]   "
                  f"γ {r['gamma'][name]:+.3f} [{r['gamma_ci'][name][0]:+.3f}, {r['gamma_ci'][name][1]:+.3f}]")
    dev = np.array([r["dev"] for r in out])
    print(f"    deviance-weighted over the blocks: threshold terms {float((dev * [r['share_shift'] for r in out]).sum() / dev.sum()):.2f}, "
          f"discrimination terms {float((dev * [r['share_slope'] for r in out]).sum() / dev.sum()):.2f}")
    for name in ("NF", "TI", "SL", "SH"):
        nd = sum(1 for r in out if r["delta_ci"][name][0] > 0 or r["delta_ci"][name][1] < 0)
        ng = sum(1 for r in out if r["gamma_ci"][name][0] > 0 or r["gamma_ci"][name][1] < 0)
        print(f"    {name}: δ excludes zero in {nd}/{len(out)} blocks, γ in {ng}/{len(out)}; "
              f"|γ| at most {max(abs(r['gamma'][name]) for r in out):.3f}")
    return out


def section_ordering(frames: dict) -> list:
    print("\n" + "=" * 118)
    print("[4] ordering of the pairs: mean Spearman correlation of per-pair scores between two wrappers (runs averaged).")
    print("    within: two neutral wrappers.  cross: a neutral wrapper against a wrapper of the condition.")
    print("=" * 118)
    out = []
    for k, df in frames.items():
        _, ok, _, _ = block_cells(df, VIEW_COND)
        o = rp.ordering(ok)
        r = {"judge": k[0], "dataset": k[1], "within_L3": o["within_L3"], "cross": {NAME_COND[l]: o["cross"][l] for l in NAME_COND}}
        out.append(r)
        print(f"    {short(k[0]):<22} {k[1]:<8} within L3 {r['within_L3']:.3f}   " + "  ".join(f"L3–{n} {r['cross'][n]:.3f}" for n in ("NF", "TI", "SL", "SH")))
    return out


def agreement(a: pd.DataFrame, b: pd.DataFrame, keys: list) -> float:
    m = a.merge(b, on=keys, suffixes=("", "_b"))
    m = m[m.parse_ok & m.parse_ok_b & m.score.notna() & m.score_b.notna()]
    return float((m.score == m.score_b).mean())


def section_provider(frames: dict, beside: dict, weights: dict, boot: int) -> list:
    print("\n" + "=" * 118)
    print("[5] one judge, two providers: the same pairs, the same nine wrappers (L1, L3, L5), two runs each.")
    print("    agreement = share of records with the same score: between the providers (same wrapper, pair and run index),")
    print("    and between run 1 and run 2 of one provider.  The provider difference at L3 is also read as a level:")
    print("    dk = κ(new) − κ(earlier), with the change the threshold-shift model implies from the earlier provider's labels.")
    print("=" * 118)
    out = []
    for k, old in beside.items():
        new = frames[k]
        new = new[new.politeness_level.isin(rc.BASELINE_LEVELS)]
        old = old[old.politeness_level.isin(rc.BASELINE_LEVELS)]
        if new.empty or old.empty:
            continue
        pn, po = rc.PROVIDER[k[0]], "/".join(sorted(set(old.provider.astype(str))))
        r = {"judge": k[0], "dataset": k[1], "new": pn, "old": po, "levels": {}}
        kn, ko = r3.variant_kappas(new), r3.variant_kappas(old)
        keys = ["prompt_id", "qid", "docid", "run"]
        for l in rc.BASELINE_LEVELS:
            a, b = new[new.politeness_level == l], old[old.politeness_level == l]
            ids = sorted(a.prompt_id.unique())
            runs = lambda x: agreement(x[x.run == 1], x[x.run == 2], ["prompt_id", "qid", "docid"])
            r["levels"][l] = {"mean_new": float(st.ok_rows(a).score.mean()), "mean_old": float(st.ok_rows(b).score.mean()),
                              "kappa_new": float(np.mean([kn[p] for p in ids])), "kappa_old": float(np.mean([ko[p] for p in ids])),
                              "agree_providers": agreement(a, b, keys), "agree_runs_new": runs(a), "agree_runs_old": runs(b)}
        # the two providers' neutral levels as two "levels" of one frame: earlier -> slot 3, new -> slot 1
        a = new[new.politeness_level == 3].assign(politeness_level=1)
        a = a.assign(prompt_id=a.prompt_id + "@" + pn)
        both = pd.concat([old[old.politeness_level == 3], a], ignore_index=True)
        ok = rp.prep(both)
        cell = rp.FastCell(ok, TOP, None)
        qm = QMeans(ok, cell.qids)
        one = np.ones(len(cell.qids))
        pt, dpt = cell.evaluate(one)[1], qm.drift(one)[1]
        bs = [(cell.evaluate(aligned(w, cell.qids))[1], qm.drift(aligned(w, cell.qids))[1]) for w in weights[k]]
        oc = rp.OrderedCell(ok, TOP).analyse([aligned(w, rp.OrderedCell(ok, TOP).qids) for w in weights[k][:BOOT_M]])
        r["L3_as_level"] = {"D": dpt, "D_ci": ci([b[1] for b in bs]), "dk": pt["obs"], "dk_ci": ci([b[0]["obs"] for b in bs]),
                            "m3": pt["m3"], "m2": pt["m2"], "m1": pt["m1"], "delta": oc["delta"][1], "delta_ci": oc["delta_ci"][1],
                            "gamma": oc["gamma"][1], "gamma_ci": oc["gamma_ci"][1]}
        # tone drifts inside each provider, and their difference
        vn = view(new, {1: 1, 5: 5})
        vo = view(old, {1: 1, 5: 5})
        qn, qo = QMeans(rp.prep(vn), cell.qids), QMeans(rp.prep(vo), cell.qids)
        r["drift"] = {}
        for l in (1, 5):
            d = [qn.drift(aligned(w, cell.qids))[l] - qo.drift(aligned(w, cell.qids))[l] for w in weights[k]]
            r["drift"][l] = {"new": qn.drift(one)[l], "old": qo.drift(one)[l], "diff_ci": ci(d)}
        out.append(r)
        print(f"    {short(k[0])} — {k[1]}   new provider {pn}, earlier {po}")
        for l, v in r["levels"].items():
            print(f"      L{l}: mean {v['mean_new']:.4f} / {v['mean_old']:.4f}   κ {v['kappa_new']:.4f} / {v['kappa_old']:.4f}   "
                  f"same score between providers {v['agree_providers']:.4f}; between two runs {v['agree_runs_new']:.4f} ({pn}), {v['agree_runs_old']:.4f} ({po})")
        x = r["L3_as_level"]
        print(f"      L3, new − earlier: mean {x['D']:+.4f} [{x['D_ci'][0]:+.4f}, {x['D_ci'][1]:+.4f}]   κ {x['dk']:+.4f} [{x['dk_ci'][0]:+.4f}, {x['dk_ci'][1]:+.4f}]   "
              f"implied M3 {x['m3']:+.4f}  M2 {x['m2']:+.4f}  M1 {x['m1']:+.4f}")
        print(f"      ordered model: δ {x['delta']:+.3f} [{x['delta_ci'][0]:+.3f}, {x['delta_ci'][1]:+.3f}]   γ {x['gamma']:+.3f} [{x['gamma_ci'][0]:+.3f}, {x['gamma_ci'][1]:+.3f}]")
        for l, v in r["drift"].items():
            print(f"      D(L{l}): {v['new']:+.4f} ({pn}) / {v['old']:+.4f} ({po}); difference [{v['diff_ci'][0]:+.4f}, {v['diff_ci'][1]:+.4f}]")
    return out


def run(frames: dict, beside: dict, boot: int) -> dict:
    frames = {k: v for k, v in frames.items() if rc.has_baseline(v) and v.politeness_level.isin(list(rc.CONDITIONS)).any()}
    weights = draw_weights(frames, boot, SEED)
    res = {"boot": boot, "cells": section_cells(frames, weights, boot)}
    res["matched"] = section_matched(frames, weights, boot)
    res["ordered"] = section_ordered(frames, weights)
    res["ordering"] = section_ordering(frames)
    res["provider"] = section_provider(frames, {k: v for k, v in beside.items() if k in frames}, weights, boot)
    return res


# ───────────────────────────── selftest ─────────────────────────────

def synthetic(seed=3, nq=40, nd=12) -> pd.DataFrame:
    """A lenient judge with a threshold-shift response: TI and SL stricter, SH more lenient, NF none."""
    rng = np.random.default_rng(seed)
    cut = {3: 0.0, 1: 0.35, 5: 0.15, 6: 0.0, 7: 0.35, 8: 0.25, 9: -0.25}
    rows = []
    for q in range(nq):
        for c in range(nd):
            h = int(rng.integers(0, 4))
            lat = h + rng.normal(0, 0.7) + 0.4
            for code, cc in cut.items():
                for letter in "abc":
                    for run_ in (1, 2):
                        s = int(np.clip(np.round(lat - cc + rng.normal(0, 0.25)), 0, 3))
                        rows.append(("j/judge", "P", f"C{code}_{letter}", code, "dl21", str(q), f"d{c}", run_, float(s), True, h))
    return pd.DataFrame(rows, columns="model_id provider prompt_id politeness_level dataset qid docid run score parse_ok human".split())


def selftest() -> None:
    n_ok = 0

    def check(cond, label):
        nonlocal n_ok
        if not cond:
            sys.exit(f"SELFTEST FAILED: {label}")
        n_ok += 1
        print(f"  ok  {label}")

    df = synthetic()
    v = view(df, VIEW_COND)
    check(sorted(v.politeness_level.unique()) == [1, 2, 3, 4, 5] and len(v) == len(df[df.politeness_level.isin([3, 6, 7, 8, 9])])
          and set(v[v.politeness_level == 1].prompt_id) == {"C7_a", "C7_b", "C7_c"} and set(v[v.politeness_level == 5].prompt_id) == {"C6_a", "C6_b", "C6_c"},
          "view: a condition takes the slot of a level, the neutral level stays, no row is lost or duplicated")
    _, ok, cell, qm = block_cells(df, VIEW_COND)
    one = np.ones(len(cell.qids))
    pt, d = cell.evaluate(one), qm.drift(one)
    vk = r3.variant_kappas(df)
    k = lambda code: float(np.mean([vk[f"C{code}_{x}"] for x in "abc"]))
    okr = st.ok_rows(df)
    m = lambda code: float(okr[okr.politeness_level == code].score.mean())
    inv = {s: c for c, s in VIEW_COND.items()}
    check(all(abs(pt[s]["obs"] - (k(inv[s]) - k(3))) < 1e-9 for s in inv), "observed kappa change equals the Step C convention (mean of paraphrase kappas)")
    check(all(abs(d[s] - (m(inv[s]) - m(3))) < 1e-9 for s in inv), "drift from per-query sums equals the row-level mean difference")
    br = rc.blind_readings(df)["conditions"]
    check(all(abs(pt[s]["m3"] - br[NAME_COND[s]]["implied"]) < 1e-9 for s in inv), "threshold-shift value equals the one registered at Step B (round4_control.blind_readings)")
    check(pt[1]["obs"] > TIE and pt[2]["obs"] > TIE and pt[4]["obs"] < -TIE and abs(pt[5]["obs"]) < 0.01 and d[1] < -0.1 and d[4] > 0.1,
          "synthetic lenient judge: the stricter conditions raise kappa, the lenient one lowers it, the filler does neither")
    w = draw_weights({("j/judge", "dl21"): df}, 20, 1)[("j/judge", "dl21")]
    a = aligned(w[0], cell.qids)
    rep = np.repeat(np.arange(len(cell.qids)), a.astype(int))
    dfb = pd.concat([df[df.qid == cell.qids[i]].assign(qid=f"{cell.qids[i]}#{n}") for n, i in enumerate(rep)], ignore_index=True)
    _, _, cb, qb = block_cells(dfb, VIEW_COND)
    pb = cb.evaluate(np.ones(len(cb.qids)))
    check(abs(a.sum() - len(cell.qids)) < 1e-9 and all(abs(cell.evaluate(a)[s]["obs"] - pb[s]["obs"]) < 1e-9 and
                                                         abs(qm.drift(a)[s] - qb.drift(np.ones(len(cb.qids)))[s]) < 1e-9 for s in inv),
          "a weighted evaluation equals the evaluation of the resampled rows")
    _, okm, cm, qmm = block_cells(df, VIEW_MATCHED)
    dm = qmm.drift(np.ones(len(cm.qids)))
    check(abs(dm[1] - (m(1) - m(3))) < 1e-9 and abs(dm[2] - (m(7) - m(3))) < 1e-9 and abs(dm[5] - (m(5) - m(3))) < 1e-9 and abs(dm[4] - (m(6) - m(3))) < 1e-9
          and abs(dm[1] - dm[2]) < 0.03, "matched view: L1 beside TI and L5 beside NF; equal cuts give equal drifts")
    oc = rp.OrderedCell(ok, TOP).analyse()
    check(oc["delta"][1] > 0.2 and oc["delta"][4] < -0.2 and abs(oc["delta"][5]) < 0.08 and max(abs(g) for g in oc["gamma"].values()) < 0.1
          and oc["share_shift"] > 0.9, "ordered model: a moved cut shows up in the threshold term, not in the discrimination term")
    old = df[df.politeness_level.isin([1, 3, 5])].assign(provider="Q")
    new = old.assign(provider="P", score=np.clip(old.score - (np.arange(len(old)) % 7 == 0), 0, 3))
    check(abs(agreement(new, old, ["prompt_id", "qid", "docid", "run"]) - float((new.score.to_numpy() == old.score.to_numpy()).mean())) < 1e-12
          and agreement(old, old, ["prompt_id", "qid", "docid", "run"]) == 1.0, "agreement between two providers is the share of equal scores on the same key")
    five = df[df.politeness_level.isin([3, 6, 7, 8, 9])]
    v5 = view(five, VIEW_COND)
    check(abs(wrapper_sd(cell) - rp.noise_floor(v5)["sd_within"]) < 1e-9 and
          abs(z_score(0.02, [0.0, 0.01, 0.02, 0.03, 0.04], 0.01) - 0.02 / np.sqrt(0.00025 + 0.0001 * 2 / 3)) < 1e-12,
          "wrapper s.d. equals the noise floor of round3_pairs on the same frame; z uses both components")
    h = rc.STEP_B_HEADING
    check(not rc.has_heading(f'see "{h}" below\n', h) and rc.has_heading(f"{h} — x\n", h), "the gate of this analysis reads the Step B heading as a line of its own, not a quotation of it")
    print(f"selftest: {n_ok} checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    ap.add_argument("--qrels-file", action="append", default=[], metavar="DATASET=PATH")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--json", default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.data_dir:
        sys.exit("ERROR: --data-dir or $DATA_DIR is required.")
    pred = (REPO / "paper" / "PREDICTIONS.md").read_text(encoding="utf-8")
    if not rc.has_heading(pred, rc.STEP_B_HEADING):
        sys.exit(f"STOP: '{rc.STEP_B_HEADING}' is not in paper/PREDICTIONS.md. This analysis comes after Step B and Step C.")
    os.chdir(REPO)
    frames, beside = rc.load(Path(args.data_dir), dict(x.split("=", 1) for x in args.qrels_file))
    print("ROUND-4 ANALYSIS (post hoc, after Step C)")
    res = run(frames, beside, args.boot)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=lambda o: {str(k): v for k, v in o.items()} if isinstance(o, dict) else float(o)), encoding="utf-8")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
