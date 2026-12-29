#!/usr/bin/env python3
"""Round 9: the recipe on a larger judge (part main), a 0-100 answer in place of token probabilities
(part p100), the same for a newer flagship asked once each way (part flag6), and judge labels for the
documents a new kind of system brings (part holes).

Registered in paper/PREDICTIONS.md under "# Round 9 预登记" and the two notes appended to it.

    stepa     blind: counts, providers, token probabilities, drifts, the calls of the sign rule, the
              share judged relevant against the assessors' share.  No grade is compared with the
              label of its pair.
    stepc     refuses until "# Round 9 Step B 登记" is a line of paper/PREDICTIONS.md.
              [K] kappa by tone level against the calls of the sign rule (part main)
              [A] scripts/v21_recipe.py as it is, on 1 judge x 4 collections
              [F] the same rule with the 0-100 answer where the rule reads the expected grade; the
                  neutral grades and the tone wrappers are the stored ones of the main table
              [G] gpt-6-sol: one neutral grade and one 0-100 answer per pair, no tone wrapper; beside it
                  gpt-5.6-sol on the same pairs, with the first of its neutral grades only
              [H] the holes of a TREC-COVID pool filled by the judge
              [P] the registered predictions
    selftest

A pair is relevant from the assessors' grade 2 on (ANTIQUE 3 of 1-4, TREC-COVID 1 of 0-2) and from
the judge's grade 2 on.  Holes: gains need one scale, so the judge's four grades are folded to the
assessors' three, 0,1,2,3 -> 0,0,1,2 (reading `primary`) or 0,1,1,2 (`robust`, reported beside it).

    python scripts/round9_analysis.py stepa --data-dir $DATA_DIR
    python scripts/round9_analysis.py stepc --data-dir $DATA_DIR [--json OUT] [--boot 400]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

import round8_analysis as r8  # noqa: E402
import round9_collect as rc  # noqa: E402
import round9_pairs as rp  # noqa: E402

rx, r7, adj, ph = r8.rx, r8.r7, r8.adj, r8.ph
E1, M6 = rx.E1, rx.M6
STEP_B_HEADING = "# Round 9 Step B 登记"
OFF, BOUND, SHARE = 0.15, 0.15, 2 / 3
TO3 = {"antique": lambda r: r - 1, "treccovid": lambda r: r + 1 if r > 0 else 0}          # raw grade -> a scale on which 2 is relevant
NEED = {"dl21": 2, "dl22": 2, "antique": 2, "product23": 2, "treccovid": 1, rp.DATASET: 1}   # on the scale of `grades`
N_CAL, DRAWS, HOLDOUTS, HELD = 200, 500, 200, 4
FILLS = ("not relevant", "left out", "neutral", "best tone", "recipe", "recipe, always", "judge labels only")
short = lambda j: r7.short(j)


# ───────────────────────────── records ─────────────────────────────

def load(data_dir: Path, part: str) -> pd.DataFrame:
    """Records of a part that belong to the plan, with the assessors' raw grade; `fine` is the 0-100 answer."""
    rows = []
    for fp in [fp for fp, used in rc.files(data_dir, part) if used]:
        with open(fp, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                x = rc.fine_value(r.get("raw_output"), "p100") if r.get("prompt_id") == rc.P100 else None
                rows.append({**r7.record_row(r), "fine": np.nan if x is None else x})
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit(f"ERROR: no records of part {part}.")
    df = df.drop_duplicates(subset=["model_id", "prompt_id", "dataset", "qid", "docid", "run"], keep="first")
    rel = {}
    for ds in sorted({d for row in rc.PARTS[part] for d in row[1]}):
        with open(data_dir / "inputs" / rc.pairs_name(part, ds), encoding="utf-8") as f:
            rel.update({(ds, str(p["qid"]), str(p["docid"])): int(p["rel"]) for p in map(json.loads, f)})
    df["human"] = [rel.get(k, -9) for k in zip(df.dataset, df.qid, df.docid)]
    return df[df.human != -9].copy()


def grades(d: pd.DataFrame, ds: str) -> tuple:
    """(judge's grades, assessors' grades) on one scale: 0-3, or 0-2 for TREC-COVID (fold primary)."""
    s = pd.to_numeric(d.score, errors="coerce")
    if NEED[ds] == 1:
        return s.map(lambda v: r7.FOLD["primary"][int(v)] if v == v else np.nan), d.human
    return s, d.human - 1 if ds == "antique" else d.human


def blind(d: pd.DataFrame, ds: str) -> dict:
    """The assessors' grades enter through their mean and their relevant share only."""
    s, h = grades(d, ds)
    h = h[~d.duplicated(["qid", "docid"])]
    ok = d.parse_ok.astype(bool)
    mean = s[ok].groupby(d.level[ok]).mean()
    rel = float((s[ok & (d.level == 3)] >= NEED[ds]).mean())
    out = {"human_mean": float(h.mean()), "human_rel": float((h >= NEED[ds]).mean()), "mean": {int(k): float(v) for k, v in mean.items()}, "D": {}, "call": {}}
    out["delta"], out["ratio"] = float(mean[3] - h.mean()), rel / out["human_rel"]
    for l in mean.index:
        if l != 3:
            out["D"][int(l)] = float(mean[l] - mean[3])
            out["call"][int(l)] = r7.sign_call(out["delta"], out["D"][int(l)])
    return out


def level_kappa(d: pd.DataFrame, ds: str) -> dict:
    from sklearn.metrics import cohen_kappa_score
    s, h = grades(d, ds)
    ok = d.parse_ok.astype(bool)
    t = pd.DataFrame({"level": d.level, "prompt_id": d.prompt_id, "s": s, "h": h})[ok]
    labels = [0, 1, 2] if NEED[ds] == 1 else [0, 1, 2, 3]
    return {int(l): float(np.mean([cohen_kappa_score(w.h.astype(int), w.s.astype(int), weights="linear", labels=labels) for _, w in g.groupby("prompt_id")])) for l, g in t.groupby("level")}


# ───────────────────────────── units ─────────────────────────────

def tidy(d: pd.DataFrame, ds: str) -> pd.DataFrame:
    f = TO3.get(ds, lambda r: r)
    return pd.DataFrame({"prompt_id": d.prompt_id, "level": d.level.astype(int), "qid": d.qid, "docid": d.docid, "run": d.run.astype(int), "grade": pd.to_numeric(d.score, errors="coerce").where(d.parse_ok.astype(bool)), "human": d.human.map(f).astype(int)})


def unit(d: pd.DataFrame, judge: str, ds: str) -> dict:
    """Part main: one judge on one collection.  Pairs whose one neutral call has no expected grade are left out."""
    t = tidy(d, ds).assign(egrade=d.egrade)
    t["pair"] = t.qid + "\t" + t.docid
    one = t[t.prompt_id == rc.NEUTRAL]
    lack = set(t.pair) - set(one[one.egrade.notna()].pair)
    u = adj.make_unit(f"{short(judge)} | {ds} | {rc.JUDGES[judge][1]}", t[~t.pair.isin(lack)].drop(columns="pair"))
    u["no_expected_grade"] = len(lack)
    return u


def unit_fine(stored: pd.DataFrame, d: pd.DataFrame, judge: str, ds: str) -> tuple:
    """Part p100: (the stored grades with the 0-100 answer where the rule reads the expected grade, the same pairs with grades only)."""
    fine = {(q, k): x for q, k, x in zip(d.qid, d.docid, d.fine) if x == x}
    s = stored[[k in fine for k in zip(stored.qid, stored.docid)]]
    u = adj.make_unit(f"{short(judge)} | {ds} | 0-100", tidy(s, ds))
    if E1 in u["knobs"]:
        sys.exit("ERROR: the stored grades carry an expected grade.")
    x = np.array([fine[tuple(k.split("\t"))] for k in u["key"]])
    with_fine = {**u, "knobs": {**u["knobs"], E1: {"kind": "cut", "score": x, "default": 50.0, "dauc": 0.0, "calls_per_labelled_pair": 0, "calls_per_pair": 1, "values": int(len(np.unique(x)))}}}
    return with_fine, {**u, "label": u["label"].replace("0-100", "grades only")}


def unit_once(grade: pd.DataFrame, fine: pd.DataFrame, judge: str, ds: str, only=None) -> dict:
    """Part flag6: one neutral grade per pair, and one 0-100 answer where the rule reads the expected grade.
    Pairs without either are left out; ``only`` restricts the unit to the pairs of another one."""
    g = grade[(grade.prompt_id == rc.NEUTRAL) & (grade.run == 1)]
    if only is not None:
        g = g[(g.qid + "\t" + g.docid).isin(set(only))]
    u = unit_fine(g, fine, judge, ds)[0]
    return {**u, "label": u["label"].replace("0-100", "one grade, 0-100")}


def stored_grades(data_dir: Path) -> pd.DataFrame:
    """The answers of the two flagship judges in the main table, with the raw human grade of the pair files."""
    d = pd.read_parquet(data_dir / "derived" / "judgments.parquet", columns=["model_id", "politeness_level", "prompt_id", "dataset", "qid", "docid", "run", "score", "parse_ok"])
    d = d[d.model_id.isin(rc.FLAG) & d.dataset.isin(rc.SUB)].copy()
    d["qid"], d["docid"], d["level"] = d.qid.astype(str), d.docid.astype(str), d.politeness_level.astype(int)
    rel = {}
    for ds in rc.SUB:
        with open(data_dir / "inputs" / rc.pairs_name("p100", ds), encoding="utf-8") as f:
            rel.update({(ds, str(p["qid"]), str(p["docid"])): int(p["rel"]) for p in map(json.loads, f)})
    d["human"] = [rel.get(k, -9) for k in zip(d.dataset, d.qid, d.docid)]
    return d[(d.human != -9) & d.level.between(1, 5)]


def old_fine(data_dir: Path) -> pd.DataFrame:
    """The 0-100 answers of gpt-5.6-sol on dl21 (round 5); they are not collected again."""
    rows = []
    with open(data_dir / "round5" / "raw" / rc.rc5.slug(rc.GPT) / f"{rc.P100}__run1.jsonl", encoding="utf-8") as f:
        for r in map(json.loads, f):
            x = rc.fine_value(r.get("raw_output"), "p100")
            rows.append({"model_id": r["model_id"], "dataset": r["dataset"], "qid": str(r["qid"]), "docid": str(r["docid"]), "fine": np.nan if x is None else x})
    d = pd.DataFrame(rows)
    return d[d.dataset == "dl21"]


# ───────────────────────────── holes ─────────────────────────────

class Lists:
    """The ranked lists as gain look-ups: ndcg(labels) for label matrices, all systems and topics at once.
    A document without a label (nan) is skipped and the list closes up.  The ideal list is made of the labelled pairs."""

    def __init__(self, runs: dict, pairs: list):
        self.names = sorted(runs)
        self.old = np.array([runs[r]["kind"] == "old" for r in self.names])
        self.topics = sorted({q for q, _ in pairs}, key=int)
        at = {p: i for i, p in enumerate(pairs)}
        n = len(pairs)
        self.idx = np.full((len(self.names), len(self.topics), rp.DEPTH), n)
        for i, r in enumerate(self.names):
            for j, q in enumerate(self.topics):
                for k, d in enumerate(runs[r]["top"].get(q, [])):
                    self.idx[i, j, k] = at[q, d]
        width = max(sum(p[0] == q for p in pairs) for q in self.topics)
        self.of = np.full((len(self.topics), width), n)
        for j, q in enumerate(self.topics):
            v = [i for i, p in enumerate(pairs) if p[0] == q]
            self.of[j, :len(v)] = v
        self.disc = 1 / np.log2(np.arange(2, rp.DEPTH + 2))
        self.member = np.zeros((len(self.names), n), dtype=bool)
        for i in range(len(self.names)):
            v = self.idx[i].ravel()
            self.member[i, v[v < n]] = True

    def ndcg(self, label: np.ndarray) -> np.ndarray:
        """systems x topics"""
        gain = np.append(np.exp2(label) - 1, np.nan)
        g = gain[self.idx]
        seen = ~np.isnan(g)
        rank = np.cumsum(seen, axis=2) - 1
        dcg = np.where(seen, np.nan_to_num(g) * self.disc[np.clip(rank, 0, None)], 0).sum(2)
        top = -np.sort(-np.nan_to_num(gain[self.of], nan=0.0), axis=1)[:, :rp.DEPTH]
        ideal = (top * self.disc[:top.shape[1]]).sum(1)
        return np.where(ideal > 0, dcg / np.where(ideal > 0, ideal, 1), 0.0)


def boundaries(e: np.ndarray, h: np.ndarray) -> tuple:
    """Two cuts on the expected grade: above each, as many labelled pairs as the assessors put at that grade or higher."""
    v, out = np.sort(e)[::-1], []
    for g in (1, 2):
        k = int((h >= g).sum())
        out.append(np.inf if k == 0 else -np.inf if k == len(v) else (v[k - 1] + v[k]) / 2)
    return out[0], max(out)


def fill(j: dict, h: np.ndarray, cal: np.ndarray, how: str) -> np.ndarray:
    """A label for every pair from one judge, set on the labelled pairs `cal`.  j: grades (wrappers x pairs, folded), e (expected grade)."""
    g0 = j["g"][0]
    ratio = lambda g: (g[cal] >= 1).sum() / max(1, (h[cal] >= 1).sum())
    if how == "neutral" or (how == "recipe" and abs(ratio(g0) - 1) <= rx.SPARE):
        return g0
    if how == "best tone":
        return j["g"][int(np.argmin([abs(ratio(g) - 1) for g in j["g"]]))]
    a, b = boundaries(j["e"][cal], h[cal])
    return (j["e"] >= a).astype(float) + (j["e"] >= b)


def gap_errors(L: Lists, truth: np.ndarray, label: np.ndarray, new: np.ndarray, old: np.ndarray) -> np.ndarray:
    """per topic: (error of the new systems' mean NDCG, error of the gap new - old, mean |error| of a new system)"""
    e = L.ndcg(label) - truth
    return np.array([e[new].mean(0), e[new].mean(0) - e[old].mean(0), np.abs(e[new]).mean(0)])


def judge_holes(L: Lists, h: np.ndarray, j: dict, boot: int, seed: int) -> dict:
    """h: assessors' grades 0-2 of all pairs."""
    rng, truth, n = np.random.default_rng(seed), L.ndcg(h), len(h)
    new, old = np.flatnonzero(~L.old), np.flatnonzero(L.old)
    pool = L.member[old].any(0)
    P, hole = np.flatnonzero(pool), ~pool
    fills = [f for f in FILLS if f != "best tone" or len(j["g"]) > 1]
    const = {"not relevant": np.where(hole, 0.0, h), "left out": np.where(hole, np.nan, h)}
    draws = [rng.permutation(P)[:N_CAL] for _ in range(DRAWS)]
    topic = {f: [] for f in fills}
    size = {f: [] for f in fills}
    from scipy.stats import kendalltau
    order, tau = truth.mean(1), {f: [] for f in fills}
    for f in fills:
        fixed = f in const or f in ("neutral", "judge labels only")
        for c in draws[:1] if fixed else draws:
            lab = const[f] if f in const else j["g"][0] if f == "judge labels only" else np.where(hole, fill(j, h, c, f), h)
            topic[f].append(gap_errors(L, truth, lab, new, old))
            size[f].append(np.nan if f == "left out" else (lab[hole] >= 1).sum() / (h[hole] >= 1).sum())
            tau[f].append(kendalltau(L.ndcg(lab).mean(1), order).correlation)
    alone = float(np.mean([abs((j["g"][0][c] >= 1).sum() / (h[c] >= 1).sum() - 1) <= rx.SPARE for c in draws]))
    B = rng.integers(truth.shape[1], size=(boot, truth.shape[1]))
    W = np.stack([np.bincount(b, minlength=truth.shape[1]) for b in B], axis=1) / truth.shape[1]       # topics x boot
    out = {"pairs": n, "pool": int(pool.sum()), "holes": int(hole.sum()), "relevant_pool": float((h[pool] >= 1).mean()), "relevant_holes": float((h[hole] >= 1).mean()),
           "truth": {"new": float(truth[new].mean()), "old": float(truth[old].mean()), "gap": float(truth[new].mean() - truth[old].mean())}, "alone": alone, "fills": {}, "_boot": {}}
    for f in fills:
        t = np.array(topic[f])                                                    # draws x 3 x topics
        m = t.mean(2)
        g = t[:, 1] @ W                                                           # draws x boot
        out["fills"][f] = {"error_new": float(np.median(m[:, 0])), "gap_error": float(np.median(m[:, 1])), "abs_gap_error": float(np.median(np.abs(m[:, 1]))), "per_topic": float(np.median(m[:, 2])),
                           "over_draws": [float(np.quantile(m[:, 1], q)) for q in (.05, .95)], "gap_error_ci": [float(np.quantile(np.median(g, 0), q)) for q in (.025, .975)],
                           "size_of_holes": float(np.median(size[f])), "tau": float(np.median(tau[f]))}
        out["_boot"][f] = np.median(np.abs(g), 0)
    out["held_out"] = held_out(L, h, truth, j, [f for f in fills if f != "judge labels only"], np.random.default_rng(seed + 1))
    return out


def held_out(L: Lists, h, truth, j, fills, rng) -> dict:
    """HELD systems at random are the new ones, whatever their kind; the pool is that of the others."""
    acc = {f: [] for f in fills}
    for _ in range(HOLDOUTS):
        s = rng.permutation(len(L.names))
        new, old = s[:HELD], s[HELD:]
        pool = L.member[old].any(0)
        c = rng.permutation(np.flatnonzero(pool))[:N_CAL]
        for f in fills:
            x = 0.0 if f == "not relevant" else np.nan if f == "left out" else fill(j, h, c, f)
            acc[f].append(gap_errors(L, truth, np.where(pool, h, x), new, old)[1].mean())
    return {f: {"mean_abs_gap_error": float(np.mean(np.abs(v))), "mean_gap_error": float(np.mean(v))} for f, v in acc.items()}


def judge_grades(d: pd.DataFrame, judge: str, pairs: list, fold: str) -> dict:
    """Folded grades, the neutral wrapper first, and the expected grade of the neutral call, on the pairs that have all of them."""
    m, d = r7.FOLD[fold], d[(d.model_id == judge) & d.parse_ok.astype(bool)]
    wr = [w for w in next(r for r in rc.PARTS["holes"] if r[0] == judge)[2]]
    G = np.full((len(wr), len(pairs)), np.nan)
    e, at = np.full(len(pairs), np.nan), {p: i for i, p in enumerate(pairs)}
    for w, q, k, s, x in zip(d.prompt_id, d.qid, d.docid, d.score, d.egrade):
        i = at[q, k]
        G[wr.index(w), i] = m[int(s)]
        if w == rc.NEUTRAL:
            e[i] = x
    return {"g": G, "e": e, "missing": int((np.isnan(G).any(0) | np.isnan(e)).sum())}


def complete(j: dict) -> dict:
    """An answer without a grade counts as not relevant (grade 0); a grade without probabilities stands for its expected grade."""
    g = np.nan_to_num(j["g"], nan=0.0)
    return {**j, "g": g, "e": np.where(np.isnan(j["e"]), np.append(0.0, [2.0, 3.0])[g[0].astype(int)], j["e"])}


def holes(data_dir: Path, df: pd.DataFrame, boot: int) -> dict:
    with open(data_dir / "inputs" / rp.PAIRS_NAME, encoding="utf-8") as f:
        H = {(str(p["qid"]), str(p["docid"])): int(p["rel"]) for p in map(json.loads, f)}
    pairs = sorted(H)
    h = np.array([H[p] for p in pairs], dtype=float)
    L = Lists(json.loads((data_dir / "inputs" / rp.RUNS_NAME).read_text(encoding="utf-8")), pairs)
    out = {}
    for fold in ("primary", "robust"):
        for judge in [r[0] for r in rc.PARTS["holes"]]:
            j = judge_grades(df, judge, pairs, fold)
            r = out[f"{judge} | {fold}"] = judge_holes(L, h, complete(j), boot, adj.SEED + 91)
            r["missing"] = j["missing"]
            if fold == "primary" and judge == rc.QWEN:
                print(f"  pool {r['pool']} pairs (relevant {r['relevant_pool']:.2f}), holes {r['holes']} ({r['relevant_holes']:.2f}); NDCG@10 by the assessors: new {r['truth']['new']:.4f}, old {r['truth']['old']:.4f}, gap {r['truth']['gap']:+.4f}")
            print(f"\n  == {short(judge)} [{fold}]  pairs without a grade or its probabilities {r['missing']}; left alone in {r['alone']:.2f} of the draws")
            for f, x in r["fills"].items():
                ho = r["held_out"].get(f, {}).get("mean_abs_gap_error", float("nan"))
                print(f"     {f:<18} gap error {x['gap_error']:+.4f} [{x['gap_error_ci'][0]:+.4f}, {x['gap_error_ci'][1]:+.4f}]  |gap error| {x['abs_gap_error']:.4f}  error of the new {x['error_new']:+.4f}  per topic {x['per_topic']:.4f}  relevant holes / assessors' {x['size_of_holes']:.2f}  tau {x['tau']:.3f}  | systems held out at random {ho:.4f}")
    return out


# ───────────────────────────── predictions ─────────────────────────────

def verdicts(A: dict, IA: dict, F: dict, FG: dict, N: dict, H: dict) -> dict:
    """N: unit -> summary (flag6, gpt-6-sol).  A: unit -> summary (main); IA: intervals of A by collection; F, FG: unit -> summary with the 0-100 answer and with grades only; H: judge -> holes (primary)."""
    d = lambda s, v, need="align": s["rows"][f"{need} | {v}"]["distance"][0]
    met = lambda s, v="recipe", need="recall 0.9": s["rows"][f"{need} | {v}"]["met"]
    out = {}
    off = [u for u in A if d(A[u], "neutral") > OFF]
    good = sum(d(A[u], "recipe") < d(A[u], "neutral") and d(A[u], "recipe") <= BOUND for u in off)
    clear = sum(iv["align | distance | minus neutral"][2] < 0 for iv in IA.values())
    out["A1"] = ("not tested" if not off else "holds" if good >= .75 * len(off) else "does not hold", f"units off by more than {OFF}: {len(off)} of {len(A)}; of these smaller and at most {BOUND}: {good}; collections whose interval lies below zero: {clear} of {len(IA)}")
    n = sum(met(A[u]) >= SHARE for u in A)
    out["A2"] = ("holds" if n >= .75 * len(A) else "does not hold", f"recall .90 reached in two thirds of the splits: {n} of {len(A)} units")
    n = sum(d(A[u], "recipe") < d(A[u], "tone only") for u in off)
    out["A3"] = ("not tested" if not off else "holds" if n >= .75 * len(off) else "does not hold", f"size error below that of the best tone: {n} of {len(off)} units")
    new = [u for u in F if not (short(rc.GPT) in u and "| dl21 |" in u)]                          # that unit was seen before the registration
    n = sum(d(F[u], "recipe") < d(FG[u], "neutral") for u in new)
    x, y = (float(np.mean([d(s, v) for s in S])) for S, v in (([F[u] for u in new], "recipe"), ([FG[u] for u in new], "neutral")))
    out["F1"] = ("holds" if n >= 2 / 3 * len(new) and x < y else "does not hold", f"size error below the neutral grades': {n} of {len(new)} units; mean {x:.3f} against {y:.3f}")
    n = sum(met(F[u]) >= SHARE for u in new)
    p, q = (float(np.mean([S[u]["rows"]["recall 0.9 | recipe"]["precision"][0] for u in new])) for S in (F, FG))
    out["F2"] = ("holds" if n >= 2 / 3 * len(new) and p > q else "does not hold", f"recall .90 reached in two thirds of the splits: {n} of {len(new)} units; precision there {p:.3f}, with the mean of three neutral grades {q:.3f}")
    n = sum(d(N[u], "neutral") > OFF for u in N)
    out["G1"] = ("holds" if n >= 3 else "does not hold", f"units whose neutral grades miss the size by more than {OFF}: {n} of {len(N)}; " + ", ".join(f"{u.split(' | ')[1]} {d(N[u], 'neutral'):.3f} (ratio {N[u]['neutral']['ratio']:.2f})" for u in N))
    n = sum(d(N[u], "recipe") < d(N[u], "neutral") for u in N)
    x, y = (float(np.mean([d(N[u], v) for u in N])) for v in ("recipe", "neutral"))
    out["G2"] = ("holds" if n >= 4 and x < y else "does not hold", f"size error with the 0-100 answer below the neutral grade's: {n} of {len(N)} units; mean {x:.3f} against {y:.3f}")
    n = sum(met(N[u]) >= SHARE for u in N)
    out["G3"] = ("holds" if n >= 4 else "does not hold", f"recall .90 reached in two thirds of the splits: {n} of {len(N)} units")
    g = lambda j, f, k="abs_gap_error": H[j]["fills"][f][k]
    n = sum(g(j, "neutral", "gap_error") < 0 for j in H)
    out["H1"] = ("holds" if n >= .75 * len(H) else "does not hold", f"the neutral judge makes the gap too small: {n} of {len(H)} judges; " + ", ".join(f"{short(j)} {g(j, 'neutral', 'gap_error'):+.3f}" for j in H))
    n = sum(g(j, "recipe") < g(j, "neutral") for j in H)
    z = np.mean([H[j]["_boot"]["recipe"] - H[j]["_boot"]["neutral"] for j in H], axis=0)
    iv = [float(np.mean([g(j, "recipe") - g(j, "neutral") for j in H])), float(np.quantile(z, .025)), float(np.quantile(z, .975))]
    out["H2"] = ("holds" if n >= .75 * len(H) and iv[2] < 0 else "does not hold", f"|gap error| of the recipe below the neutral judge's: {n} of {len(H)} judges; mean difference {iv[0]:+.4f} [{iv[1]:+.4f}, {iv[2]:+.4f}]; recipe / neutral " + ", ".join(f"{short(j)} {g(j, 'recipe'):.3f} / {g(j, 'neutral'):.3f}" for j in H))
    n = sum(g(j, "recipe") < min(g(j, "not relevant"), g(j, "left out")) for j in H)
    out["H3"] = ("holds" if n == len(H) else "does not hold", f"|gap error| of the recipe below both ways of doing without a judge: {n} of {len(H)} judges")
    return out


# ───────────────────────────── commands ─────────────────────────────

def cmd_stepa(args) -> None:
    data_dir = Path(args.data_dir)
    print("ROUND-9 STEP A (blind: no grade of a pair is compared with the label of that pair)")
    print("  Delta = neutral mean - assessors' mean; D = level mean - neutral mean; ratio = share judged relevant / assessors' share; TREC-COVID with the judge's grades folded 0,0,1,2.")
    for part, rows in rc.PARTS.items():
        df = load(data_dir, part)
        for judge, dss, wrappers, _, _ in rows:
            for ds in dss:
                d = df[(df.model_id == judge) & (df.dataset == ds)]
                n = rc.N_PAIRS[rc.pairs_name(part, ds)] * len(wrappers)
                print(f"\n### {part} | {judge} | {ds}\n- records {len(d)} / {n}, providers {sorted(set(d.provider))} (registered {rc.JUDGES[judge][1]}), finish_reason {d.finish_reason.value_counts().to_dict()}, cost {d.cost.sum():.2f} USD")
                if d.empty:
                    continue
                if rc.P100 in wrappers:
                    y = d[d.prompt_id == rc.P100].fine
                    x, d = y.dropna(), d[d.prompt_id != rc.P100]
                    print(f"- answers with a number 0-100 {y.notna().mean():.4f}; mean {x.mean():.1f}, distinct values {x.nunique()}, quartiles {' / '.join(f'{v:.0f}' for v in x.quantile([.25, .5, .75]))}")
                if d.empty:
                    continue
                print(f"- parse_ok {d.parse_ok.mean():.4f}, an expected grade from the token probabilities {d.egrade.notna().mean():.4f}, mean probability of the likeliest grade {d.pmax.mean():.3f}")
                print("- wrapper (records / parse_ok / mean raw grade / median answer length): " + "; ".join(f"{p} {len(g)} / {g.parse_ok.mean():.4f} / {pd.to_numeric(g.score, errors='coerce').mean():.3f} / {g.out_len.median():.0f}" for p, g in d.groupby("prompt_id")))
                b = blind(d, ds)
                print(f"- neutral mean {b['mean'][3]:.4f}, assessors' mean {b['human_mean']:.4f}, Delta {b['delta']:+.4f}, ratio {b['ratio']:.3f}")
                if part == "main":
                    print("- " + "; ".join(f"L{l}: D {b['D'][l]:+.4f}, sign rule {b['call'][l]}" for l in (1, 2, 4, 5)))


def analyse(data_dir: Path, boot: int, workers: int) -> dict:
    res = {"kappa": {}, "main": {}, "main_intervals": {}, "p100": {}, "p100_grades": {}, "p100_intervals": {}, "flag6": {}, "flag6_earlier": {}, "flag6_intervals": {}}
    df = load(data_dir, "main")
    print("\n[K] kappa by tone level (linear weights); dk = kappa(level) - kappa(L3)")
    units = {}
    for judge in rc.LARGE:
        for ds in rc.FULL:
            d = df[(df.model_id == judge) & (df.dataset == ds)]
            b, k = blind(d, ds), level_kappa(d, ds)
            res["kappa"][f"{judge} | {ds}"] = k
            print(f"  {short(judge):<22} {ds:<10} kappa(L3) {k[3]:.4f}  " + "  ".join(f"L{l}: dk {k[l] - k[3]:+.4f} (call {b['call'][l]}: {r7.outcome(b['call'][l], k[l] - k[3])})" for l in sorted(k) if l != 3))
            units[judge, ds] = unit(d, judge, ds)
    print("\n[A] the recipe on the larger judge, 200 labels, held-out queries, medians over 500 splits")
    for (judge, ds), u in units.items():
        s = res["main"][u["label"]] = r8.summarise(u)
        s["no_expected_grade"], s["dropped"] = u["no_expected_grade"], u["dropped"]
        r8.print_summary(s)
        print(f"   left out: {u['no_expected_grade']} pairs whose neutral call has no expected grade, {u['dropped']} more without a grade from every wrapper")
    for ds in rc.FULL:
        res["main_intervals"][ds] = r8.intervals([units[j, ds] for j in rc.LARGE], boot, workers)
    print("\n[F] the 0-100 answer in place of the expected grade, and the grades alone")
    st, new = stored_grades(data_dir), load(data_dir, "p100")
    fine = pd.concat([new[["model_id", "dataset", "qid", "docid", "fine"]], old_fine(data_dir)], ignore_index=True)
    pair = {}
    for judge in rc.FLAG:
        for ds in rc.SUB:
            at = lambda x: x[(x.model_id == judge) & (x.dataset == ds)]
            pair[judge, ds] = f, g = unit_fine(at(st), at(fine), judge, ds)
            res["p100"][f["label"]], res["p100_grades"][f["label"]] = r8.summarise(f), r8.summarise(g)
            r8.print_summary(res["p100"][f["label"]])
            r8.print_summary(res["p100_grades"][f["label"]])
            print(f"   left out: {rc.N_PAIRS[rc.pairs_name('p100', ds)] - f['pairs']} of the registered pairs; distinct values: 0-100 answer {f['knobs'][E1]['values']}, mean of the neutral grades {f['knobs'][M6]['values']}")
    for ds in rc.SUB:
        res["p100_intervals"][ds] = r8.intervals([pair[j, ds][0] for j in rc.FLAG], boot, workers)
    print("\n[G] a newer flagship, one neutral grade and one 0-100 answer per pair; then the earlier one on the same pairs, asked as often")
    six = load(data_dir, "flag6")
    os.environ["PYTHONWARNINGS"] = "ignore:Mean of empty slice:RuntimeWarning"          # no tone wrapper here, so that column is empty (the workers read the variable)
    warnings.filterwarnings("ignore", "Mean of empty slice")
    for ds in rc.SUB:
        at = lambda x, judge: x[(x.model_id == judge) & (x.dataset == ds)]
        d = at(six, rc.GPT6)
        u = unit_once(d[d.prompt_id == rc.NEUTRAL], d[d.prompt_id == rc.P100], rc.GPT6, ds)
        w = unit_once(at(st, rc.GPT), at(fine, rc.GPT), rc.GPT, ds, only=u["key"])
        res["flag6"][u["label"]], res["flag6_earlier"][w["label"]] = r8.summarise(u), r8.summarise(w)
        r8.print_summary(res["flag6"][u["label"]])
        r8.print_summary(res["flag6_earlier"][w["label"]])
        print(f"   left out: {rc.N_PAIRS[rc.pairs_name('flag6', ds)] - u['pairs']} of the registered pairs, {u['pairs'] - w['pairs']} more for the earlier judge; distinct 0-100 values {u['knobs'][E1]['values']} and {w['knobs'][E1]['values']}")
        res["flag6_intervals"][ds] = {k: v for k, v in r8.intervals([u], boot, workers).items() if not k.endswith("tone only")}
    for name, key in (("larger judge", "main_intervals"), ("0-100 answers, mean of the two judges", "p100_intervals"), ("0-100 answers of gpt-6-sol", "flag6_intervals")):
        print(f"\n[Q] {name}: queries resampled ({boot} draws), recipe minus neutral or minus the best tone [95% interval]")
        for ds, iv in res[key].items():
            for k, v in iv.items():
                if k.split(" | ")[1] in ("distance", "precision", "recall", "f1") and "0.8 " not in k:
                    print(f"  {ds:<10} {k:<46} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    print("\n[H] judge labels for the holes of the pool: 8 systems without a neural model made the pool, 7 with one are new")
    H = holes(data_dir, load(data_dir, "holes"), 2000)
    print("\n[P] registered predictions")
    res["predictions"] = verdicts(res["main"], res["main_intervals"], res["p100"], res["p100_grades"], res["flag6"], {k.split(" | ")[0]: v for k, v in H.items() if k.endswith("| primary")})
    for k, (v, why) in res["predictions"].items():
        print(f"  {k}: {v}.  {why}")
    res["holes"] = {k: {a: b for a, b in v.items() if a != "_boot"} for k, v in H.items()}
    return res


def incomplete(data_dir: Path) -> list:
    """Cells of the plan (part, judge, collection, wrapper) with records for fewer than 99% of their pairs."""
    out = []
    for part, rows in rc.PARTS.items():
        n = load(data_dir, part).groupby(["model_id", "dataset", "prompt_id"]).size().to_dict()
        out += [(part, j, ds, w) for j, dss, wrappers, _, _ in rows for ds in dss for w in wrappers if n.get((j, ds, w), 0) < .99 * rc.rc5.n_lines(data_dir / "inputs" / rc.pairs_name(part, ds))]
    return out


def cmd_stepc(args) -> None:
    if not adj.registered(STEP_B_HEADING):
        sys.exit(f"STOP: '{STEP_B_HEADING}' is not in paper/PREDICTIONS.md; nothing that compares round-9 records with the labels of their pairs is computed before it.")
    gaps = incomplete(Path(args.data_dir))
    if gaps:
        sys.exit(f"STOP: {len(gaps)} cells of the plan are not complete: {gaps[:5]}. Finish the collection, or report.")
    print("ROUND-9 STEP C")
    res = analyse(Path(args.data_dir), args.boot, args.workers)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        print("wrote", args.json)


def synthetic(data_dir: Path, seed: int = 0) -> None:
    """Small collections for every part; the judges order the pairs well and are strict."""
    rng = np.random.default_rng(seed)
    inp = data_dir / "inputs"
    inp.mkdir(parents=True)
    rows = {}
    for ds, n_q, per_q in (("dl21", 40, 10), ("dl22", 40, 10), ("antique", 40, 10), ("treccovid", 40, 10), ("product23", 40, 10), (rp.DATASET, 30, 40)):
        n = n_q * per_q
        qid, z = np.repeat([str(i + 1) for i in range(n_q)], per_q), rng.normal(size=n)
        y = np.digitize(z + rng.normal(0, .4, n), (-.2, .4, 1.2)) if NEED[ds] == 2 else np.digitize(z + rng.normal(0, .4, n), (0, .6))
        y = y + (ds == "antique")
        rows[ds] = [{"dataset": ds, "qid": q, "docid": f"{ds}-{i}", "rel": int(r)} for i, (q, r) in enumerate(zip(qid, y))]
        text = "".join(json.dumps(p) + "\n" for p in rows[ds])
        (inp / f"pairs_{ds}.jsonl").write_text(text)
        (inp / f"pairs_{ds}_flagship40.jsonl").write_text(text)
        rows[ds] = (rows[ds], z)
    runs = {}
    P, z = rows[rp.DATASET]
    for k in range(15):                                                            # the new systems rank by the quality of the pair and search the second half of the documents too
        new, top = k >= 8, {}
        for q in sorted({p["qid"] for p in P}, key=int):
            i = np.array([a for a, p in enumerate(P) if p["qid"] == q])
            i = i if new else i[:20]
            s = z[i] * (1 if new else .4) + rng.normal(0, .5, len(i))
            top[q] = [P[a]["docid"] for a in i[np.argsort(-s)][:10]]
        runs[f"s{k:02d}"] = {"kind": "new" if new else "old", "cover": 1.0, "top": top}
    kept = {(q, d) for r in runs.values() for q, v in r["top"].items() for d in v}
    keep = [i for i, p in enumerate(P) if (p["qid"], p["docid"]) in kept]
    rows[rp.DATASET] = ([P[i] for i in keep], z[keep])
    (inp / rp.PAIRS_NAME).write_text("".join(json.dumps(P[i]) + "\n" for i in keep))
    (inp / rp.RUNS_NAME).write_text(json.dumps(runs))
    move = {"L1": -.15, "L5": .1}

    def answers(z, shift, pid):
        x = z + rng.normal(0, .25, len(z)) + shift + move.get(pid[:2], 0)
        cdf = 1 / (1 + np.exp(-(np.array([-.2, .4, 1.2])[None] - x[:, None]) / .15))
        p = np.clip(np.diff(np.concatenate([np.zeros((len(z), 1)), cdf, np.ones((len(z), 1))], 1), axis=1), 1e-9, 1)
        return p.argmax(1), p, x

    main_rows = []
    for part, plan in rc.PARTS.items():
        for judge, dss, wrappers, _, _ in plan:
            d = data_dir / rc.subtree(part, judge) / "raw" / rc.rc5.slug(judge)
            d.mkdir(parents=True, exist_ok=True)
            for pid in wrappers:
                with open(d / f"{pid}__run1.jsonl", "w") as f:
                    for ds in dss:
                        g, p, x = answers(rows[ds][1], -.6, pid)
                        for i, pr in enumerate(rows[ds][0]):
                            r = {"model_id": judge, "provider": rc.JUDGES[judge][1], "prompt_id": pid, "politeness_level": int(pid[1]), "dataset": ds, "qid": pr["qid"], "docid": pr["docid"], "run": 1, "finish_reason": "stop", "usage": {"cost": 1e-5}}
                            if pid == rc.P100:
                                r.update(score=None, parse_ok=False, raw_output=json.dumps({"score": int(np.clip(50 + 25 * x[i], 0, 100))}))
                            else:
                                r.update(score=int(g[i]), parse_ok=True, raw_output=str(g[i]), grade_logprobs=[{"token": str(g[i]), "logprob": float(np.log(p[i, g[i]])), "top": [[str(c), float(np.log(p[i, c]))] for c in range(4)]}])
                            f.write(json.dumps(r) + "\n")
    old = data_dir / "round5" / "raw" / rc.rc5.slug(rc.GPT)
    old.mkdir(parents=True)
    _, _, x = answers(rows["dl21"][1], -.6, "L3")
    (old / f"{rc.P100}__run1.jsonl").write_text("".join(json.dumps({"model_id": rc.GPT, "dataset": "dl21", "qid": p["qid"], "docid": p["docid"], "raw_output": json.dumps({"score": int(np.clip(50 + 25 * v, 0, 100))})}) + "\n" for p, v in zip(rows["dl21"][0], x)))
    for judge in rc.FLAG:
        for ds in rc.SUB:
            for l in range(1, 6):
                for k in "abc":
                    g, _, _ = answers(rows[ds][1], -.6, f"L{l}")
                    main_rows += [{"model_id": judge, "politeness_level": l, "prompt_id": f"L{l}_{k}", "dataset": ds, "qid": p["qid"], "docid": p["docid"], "run": 1, "score": int(v), "parse_ok": True} for p, v in zip(rows[ds][0], g)]
    (data_dir / "derived").mkdir()
    pd.DataFrame(main_rows).to_parquet(data_dir / "derived" / "judgments.parquet")


def selftest(args) -> None:
    import contextlib
    import io
    import tempfile
    n_ok = 0

    def check(c, label):
        nonlocal n_ok
        if not c:
            sys.exit(f"SELFTEST FAILED: {label}")
        n_ok += 1
        print(f"  ok  {label}", flush=True)

    rng = np.random.default_rng(3)
    pairs = [(str(q), f"d{i}") for q in range(1, 6) for i in range(25)]
    runs = {f"r{k}": {"kind": "old" if k < 3 else "new", "top": {str(q): [f"d{i}" for i in rng.permutation(25)[:rng.integers(6, 11)]] for q in range(1, 6)}} for k in range(5)}
    L, lab = Lists(runs, pairs), rng.integers(0, 3, len(pairs)).astype(float)
    lab[rng.random(len(pairs)) < .2] = np.nan
    look = dict(zip(pairs, lab))

    def slow(r, q):
        v = [2 ** look[q, d] - 1 for d in runs[r]["top"][q] if look[q, d] == look[q, d]]
        I = sorted((2 ** x - 1 for (a, _), x in look.items() if a == q and x == x), reverse=True)[:10]
        dcg = lambda y: sum(g / np.log2(i + 2) for i, g in enumerate(y))
        return dcg(v) / dcg(I) if dcg(I) else 0.0

    check(np.allclose(L.ndcg(lab), [[slow(r, q) for q in L.topics] for r in L.names]), "NDCG@10 equals a plain computation, unlabelled documents skipped")
    e, h = np.array([.1, .2, .9, 1.4, 2.2, 2.8]), np.array([0, 0, 1, 1, 2, 2.])
    a, b = boundaries(e, h)
    check(.2 < a < .9 and 1.4 < b < 2.2 and boundaries(e, np.zeros(6)) == (np.inf, np.inf), "the two boundaries leave the assessors' counts above them")
    j = {"g": np.array([[0, 0, 0, 0, 1, 2.], [0, 0, 1, 1, 2, 2.]]), "e": e}
    cal = np.arange(6)
    check((fill(j, h, cal, "neutral") == j["g"][0]).all() and (fill(j, h, cal, "best tone") == j["g"][1]).all() and (fill(j, h, cal, "recipe") == h).all()
          and (fill({**j, "g": j["g"][::-1]}, h, cal, "recipe") == j["g"][1]).all(), "fillers: the neutral call, the wrapper with the right size, the boundaries, and a judge that is right already is left alone")
    c = complete({"g": np.array([[0, 1, np.nan, 2.]]), "e": np.array([.3, np.nan, np.nan, np.nan])})
    check((c["g"][0] == [0, 1, 0, 2]).all() and (c["e"] == [.3, 2, 0, 3]).all(), "answers without a grade or without probabilities")
    d = pd.DataFrame({"score": [2, 3, 0], "human": [1, 4, 2], "parse_ok": True})
    check(list(grades(d, "antique")[1]) == [0, 3, 1] and list(grades(d, "treccovid")[0]) == [1, 2, 0] and list(grades(d, "dl21")[0]) == [2, 3, 0], "scales of the collections")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        synthetic(d)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cmd_stepa(argparse.Namespace(data_dir=tmp))
        check(buf.getvalue().count("###") == 22 and "kappa" not in buf.getvalue(), "step A prints the 22 judge-collection cells and no agreement")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = analyse(d, 6, args.workers)
        if args.show:
            print(buf.getvalue())
        json.dumps(res, default=float)
        one = d / rc.subtree("main", rc.GLM) / "raw" / rc.rc5.slug(rc.GLM) / "L4_a__run1.jsonl"
        full = one.read_text()
        one.write_text("".join(full.splitlines(True)[:900]))
        cut = incomplete(d)
        one.write_text(full)
        check(incomplete(d) == [] and {c[2] for c in cut} == {"antique", "treccovid"} and {c[3] for c in cut} == {"L4_a"}, "a cell that is not complete is named")
        V = {k: v[0] for k, v in res["predictions"].items()}
        check(len(res["main"]) == 4 and len(res["p100"]) == 10 and len(res["flag6"]) == len(res["flag6_earlier"]) == 5 and len(res["holes"]) == 8 and set(V) == {"A1", "A2", "A3", "F1", "F2", "G1", "G2", "G3", "H1", "H2", "H3"}, "step C covers 4 + 10 + 5 + 8 cells and eleven predictions")
        check(all(V[k] == "holds" for k in ("A1", "A3", "F1", "G1", "G2", "H1", "H2", "H3")), f"strict synthetic judges are corrected ({V})")
        check(rc.GPT.split("/")[1] in " ".join(res["p100"]) and any("| dl21 |" in u and short(rc.GPT) in u for u in res["p100"]), "the dl21 unit of gpt-5.6-sol is named as the verdicts expect")
        check(all("recall 0.9 | tone only" not in s["rows"] for s in res["flag6"].values()) and not any("tone" in k or v[0] != v[0] for iv in res["flag6_intervals"].values() for k, v in iv.items()), "the newer flagship has no tone wrapper and nothing is compared with one")
        st, six = stored_grades(d), load(d, "flag6")
        six = six[six.dataset == "dl22"]
        lost = six[(six.prompt_id == rc.P100)].index[:7]
        g, x = six[six.prompt_id == rc.NEUTRAL], six[six.prompt_id == rc.P100].assign(fine=lambda t: t.fine.where(~t.index.isin(lost)))
        u, at = unit_once(g, x, rc.GPT6, "dl22"), st[(st.model_id == rc.GPT) & (st.dataset == "dl22")]
        w = unit_once(at, x.assign(fine=50.0), rc.GPT, "dl22", only=u["key"])
        one = at[at.prompt_id == rc.NEUTRAL].assign(pair=lambda t: t.qid + "\t" + t.docid).set_index("pair").score
        check(u["pairs"] == 393 and list(w["key"]) == list(u["key"]) and (w["knobs"]["none"]["R"][0] == (one.loc[w["key"]].to_numpy() >= 2)).all() and set(u["knobs"]["none"]["R"][0]) <= {0.0, 1.0}, "both flagships on the same pairs, one neutral grade each; a pair without a 0-100 answer is left out")
        big = {k: dict(v, fills={f: dict(x, abs_gap_error=.1, gap_error=.1) for f, x in v["fills"].items()}, _boot={"recipe": np.ones(5), "neutral": np.ones(5)}) for k, v in list(res["holes"].items())[:4]}
        flat = {u: {"rows": {k: {**r, "distance": [.1] * 3, "met": 0.0} for k, r in s["rows"].items()}} for u, s in res["main"].items()}
        f1 = {u: {"rows": {k: {**r, "distance": [.1] * 3, "met": 0.0} for k, r in s["rows"].items()}} for u, s in res["p100"].items()}
        g1 = {u: {**s, "rows": {k: {**r, "distance": [.1] * 3, "met": 0.0} for k, r in s["rows"].items()}} for u, s in res["flag6"].items()}
        v = {k: x[0] for k, x in verdicts(flat, res["main_intervals"], f1, f1, g1, big).items()}
        check(v == {"A1": "not tested", "A2": "does not hold", "A3": "not tested", "F1": "does not hold", "F2": "does not hold", "G1": "does not hold", "G2": "does not hold", "G3": "does not hold", "H1": "does not hold", "H2": "does not hold", "H3": "does not hold"}, "untested and failed predictions are told apart")
        try:
            cmd_stepc(argparse.Namespace(data_dir=tmp, boot=2, workers=1, json=None))
            check(adj.registered(STEP_B_HEADING), "step C gate")
        except SystemExit as x:
            check("STOP" in str(x), "step C refuses before Step B is registered")
    print(f"selftest: {n_ok} checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stepa", "stepc", "selftest"):
        s = sub.add_parser(name)
        if name != "selftest":
            s.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
        else:
            s.add_argument("--show", action="store_true", help="print the step C text of the synthetic data")
        if name == "stepc":
            s.add_argument("--json")
            s.add_argument("--boot", type=int, default=400)
        s.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()
    {"stepa": cmd_stepa, "stepc": cmd_stepc, "selftest": selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
