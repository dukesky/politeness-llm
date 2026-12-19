"""Round 3 Step C add-on: the registered reports that validate_model.py does not print.

!! Run ONLY after the Round 3 Step B entry of paper/PREDICTIONS.md is committed.
!! This script computes kappa on treccovid / product23.

One dataset per call.  Sections:
  [R]   parallel robustness reports: main reading; truncated pairs removed;
        product23 with-text pairs only; product23 L2 without L2_c; claude-opus-5
        L4 without L4_a
  [B]   conditional bias E[judge | human=g] - g at L3 and the raw score
        distribution by human grade; product23: by passage type, and Delta_pool
  [P4]  flip predictions against DL21 (the nine registered items)
  [P7b] the frozen msmarco rules applied as they are
  [P7a] in-family calibration with n = 100 / 200 labeled pairs

Usage:
    python scripts/round3_stepc.py --selftest
    python scripts/round3_stepc.py --dataset treccovid --data-dir $DATA_DIR
    python scripts/round3_stepc.py --dataset product23 --data-dir $DATA_DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from src.qrels import JUDGE_FOLD, apply_judge_fold, load_qrels  # noqa: E402
import batch4_correction as b4  # noqa: E402
from round3_sign import JUDGES, judge_delta, judge_design  # noqa: E402

DATASETS = ("treccovid", "product23")
LEVELS = (1, 2, 3, 4, 5)
TIE = 0.005                # |kappa difference| below this is a tie (PREDICTIONS.md section 3)
TOKEN_MIN = 0.02           # |change in |Delta|| below this is "flat"
CAL_SIZES = (100, 200)
B_DRAWS = 1000
SEED = 42
RULES_SHA256 = "c93876126540819780ed59f36ed1afd298594b4309b9a77376ff8b01c6417293"

# Eligible-pool grade counts of product23 (build report quoted in the Round 3
# pre-registration): the weights of Delta_pool.
POOL_COUNTS_PRODUCT23 = {0: 97826, 1: 8864, 2: 2537, 3: 1439}

# Paraphrases reported with and without (CLAUDE.md, anomalous-paraphrase rule).
DROP_L2C = ("L2_c",)
DROP_L4A = ("L4_a",)
OPUS = "anthropic/claude-opus-5"

# P4 as registered in the Step B entry: (judge, level, predicted sign of kappa(l) - kappa(L3)).
P4_ITEMS = {
    "treccovid": [
        ("deepseek/deepseek-v4-flash", 1, "−"),
        ("deepseek/deepseek-v4-flash", 5, "−"),
        ("deepseek/deepseek-v4-flash", 4, "−"),
        ("google/gemini-3.5-flash", 1, "−"),
        ("deepseek/deepseek-v4.1-flash", 1, "−"),
    ],
    "product23": [
        ("deepseek/deepseek-v4-flash", 5, "+"),
        ("deepseek/deepseek-v4-flash", 4, "+"),
        ("openai/gpt-5.6-sol", 2, "+"),
        ("deepseek/deepseek-v4.1-flash", 1, "−"),
    ],
}

# Monotone maps {0..3} -> {0..2}: the candidates on a three-level human scale.
FOLD3_MAPS = [m for m in b4.MONOTONE_MAPS if max(m) <= 2]

RULE_P7A = """P7(a) in-family calibration (registered in the Round 3 Step B entry; printed verbatim)
  unit      : judge x family x n, n in {100, 200} distinct labeled pairs
  sampling  : batch4_correction.sample_calibration_idx (queries drawn at random until n distinct
              pairs are reached, the last query truncated); B = 1000 draws,
              rng = default_rng(42 + 1000 n) (the C1 convention).  Flagship judges: within their
              frozen 40% subsample.
  held-out  : every pair of the queries that contribute no pair to the calibration set
  dial      : l* = batch4_correction.best_level(Delta_hat, D_hat) on the calibration set
              (argmin |Delta_hat + D_hat(l)|, ties to the lower level); treccovid: on the
              primary-folded scale
  map       : the monotone map with the highest paraphrase-mean linear-weighted kappa at level l*
              on the calibration set (batch4_correction.fit_monotone_map logic).  product23: the
              35 monotone maps {0..3} -> {0..3}.  treccovid: the 15 monotone maps
              {0..3} -> {0..2}, applied to the raw judge score in place of the fold.
  reading   : on the held-out set,
              change = |mean(map(score at l*)) - human mean| - |mean(L3 score) - human mean|
              (treccovid: the L3 score primary-folded); the reported value is the mean over B draws
  token     : 降 (change <= -0.02) / 升 (change >= +0.02) / 平 (otherwise)
  also      : dial only (l*, no map) and map only (fitted at L3): reported, no prediction
  prediction: treccovid, all 12 units: 降.  product23: no prediction, reported only."""


# ═══════════════════════════════════════════════════════════════════════════
# Small pieces
# ═══════════════════════════════════════════════════════════════════════════

def token(change: float) -> str:
    if change <= -TOKEN_MIN:
        return "降"
    if change >= TOKEN_MIN:
        return "升"
    return "平"


def sign_of(dk: float) -> str:
    """Sign of a kappa difference with the registered tie band."""
    if not np.isfinite(dk):
        return "n/a"
    if abs(dk) < TIE:
        return "tie"
    return "+" if dk > 0 else "−"


def p4_outcome(predicted: str, dk: float) -> str:
    s = sign_of(dk)
    if s in ("tie", "n/a"):
        return s
    return "HIT" if s == predicted else "MISS"


def fold_tuple(ds: str, fold: str = "primary"):
    return JUDGE_FOLD.get(ds, {}).get(fold)


def variant_kappas(d: pd.DataFrame) -> dict:
    """prompt_id -> linear-weighted kappa, as src.metrics.agreement_table computes it
    (parse_ok rows with a score; a variant with 10 or fewer such rows gets NaN)."""
    out = {}
    for p, g in d.groupby("prompt_id"):
        ok = g[g.parse_ok & g.score.notna()]
        out[p] = (cohen_kappa_score(ok.human.astype(int), ok.score.astype(int), weights="linear")
                  if len(ok) > 10 else np.nan)
    return out


def level_kappas(d: pd.DataFrame, drop_prompts=()) -> dict:
    """level -> mean of the paraphrase kappas (the PREDICTIONS.md convention)."""
    vk = variant_kappas(d[~d.prompt_id.isin(drop_prompts)])
    lvl = d.drop_duplicates("prompt_id").set_index("prompt_id").politeness_level.astype(int)
    out = {}
    for l in LEVELS:
        vals = [k for p, k in vk.items() if lvl[p] == l and np.isfinite(k)]
        out[l] = float(np.mean(vals)) if vals else np.nan
    return out


def delta_and_D(d: pd.DataFrame, drop_prompts=()) -> tuple:
    """(Delta, {level: D}) with the Step A convention: score means over parse_ok rows,
    the human mean over every matched row."""
    x = d[~d.prompt_id.isin(drop_prompts)]
    ok = x[x.parse_ok & x.score.notna()]
    means = ok.groupby("politeness_level").score.mean()
    human = d.human.mean()
    return float(means[3] - human), {l: float(means[l] - means[3]) for l in LEVELS}


def conditional_bias(d: pd.DataFrame, top: int) -> dict:
    """grade -> (E[judge | human=g] - g, rows) on the L3 parse_ok rows of ``d``."""
    l3 = d[(d.politeness_level == 3) & d.parse_ok & d.score.notna()]
    out = {}
    for g in range(top + 1):
        x = l3[l3.human == g]
        out[g] = (float(x.score.mean() - g) if len(x) else np.nan, len(x))
    return out


def delta_pool(bias: dict, counts: dict) -> float:
    """Sum_g w_g (E[judge | human=g] - g) with w_g the eligible-pool grade shares."""
    total = sum(counts.values())
    return float(sum(counts[g] / total * bias[g][0] for g in counts))


def raw_distribution(d: pd.DataFrame, top: int) -> dict:
    """grade -> share of raw judge scores 0..3 on the L3 parse_ok rows."""
    l3 = d[(d.politeness_level == 3) & d.parse_ok & d.score_raw.notna()]
    out = {}
    for g in range(top + 1):
        x = l3[l3.human == g].score_raw.astype(int)
        out[g] = [float((x == s).mean()) if len(x) else np.nan for s in range(4)]
    return out


def with_fold(d: pd.DataFrame, ds: str, fold: str = "primary") -> pd.DataFrame:
    """``d`` with ``score`` folded where the dataset needs it and ``score_raw`` always present."""
    raw = d["score_raw"] if "score_raw" in d.columns else d["score"]
    out, m = apply_judge_fold(d.drop(columns=["score_raw"], errors="ignore").assign(score=raw),
                              [ds], fold)
    if m is None:
        out = out.copy()
    out["score_raw"] = raw.to_numpy()
    return out


# ═══════════════════════════════════════════════════════════════════════════
# P7
# ═══════════════════════════════════════════════════════════════════════════

def apply_rule(d: pd.DataFrame, ds: str, level: int, smap) -> dict:
    """The frozen rule (dial level + monotone map) on the full sample of one judge.
    The map acts on the raw score; a folded dataset is folded (primary) afterwards."""
    fold = fold_tuple(ds)
    ok = d[d.parse_ok & d.score_raw.notna()]
    human = d.human.mean()

    def mean_at(lvl, m):
        s = ok[ok.politeness_level == lvl].score_raw.astype(int).to_numpy()
        if m is not None:
            s = np.asarray(m)[s]
        if fold is not None:
            s = np.asarray(fold)[s]
        return float(s.mean())

    raw = mean_at(3, None) - human
    ruled = mean_at(level, smap) - human
    return {"delta_raw": raw, "delta_rule": ruled, "change": abs(ruled) - abs(raw)}


def fit_map(P, rows: np.ndarray, level: int, candidates, default) -> tuple:
    """batch4_correction.fit_monotone_map over an explicit candidate list.
    ``rows`` are calibration rows; only those at ``level`` matter."""
    rows = rows[P.lvl[rows] == level]
    best, best_k = default, -np.inf
    for m in candidates:
        k = b4.level_kappas(P, rows, smap=m, levels=[level])[level]
        if np.isfinite(k) and k > best_k:
            best, best_k = m, k
    return tuple(best)


class HeldOut:
    """Per-query sums that give held-out means without touching rows in the loop."""

    def __init__(self, P):
        nq = P.n_queries
        self.h_sum = np.bincount(P.q, weights=P.h.astype(float), minlength=nq)
        self.h_cnt = np.bincount(P.q, minlength=nq).astype(float)
        # cnt[query, level, raw score]
        self.cnt = np.zeros((nq, 6, 4))
        ok = P.ok
        np.add.at(self.cnt, (P.q[ok], P.lvl[ok], P.s[ok].astype(np.int64)), 1.0)

    def human(self, qmask) -> float:
        return float(self.h_sum[qmask].sum() / self.h_cnt[qmask].sum())

    def mean(self, qmask, level: int, smap) -> float:
        c = self.cnt[qmask, level, :].sum(axis=0)
        return float((c * np.asarray(smap, dtype=float)).sum() / c.sum())


def calibrate(d: pd.DataFrame, ds: str, judge: str, n: int, draws: int = B_DRAWS,
              seed: int = SEED) -> dict:
    """P7(a) for one judge and one n.  ``d``: that judge's rows with ``score_raw`` and ``human``."""
    fold = fold_tuple(ds)
    base = fold if fold is not None else b4.IDENTITY_MAP        # map that reproduces the L3 reading
    candidates = FOLD3_MAPS if fold is not None else b4.MONOTONE_MAPS
    qrels = {(ds, str(q), str(c)): int(h) for q, c, h in zip(d.qid, d.docid, d.human)}
    raw = d.assign(dataset=ds, score=d.score_raw)
    P = b4.pack(raw, qrels, judge, ds, seed)                    # raw judge scores
    Pf = P if fold is None else b4.pack(                        # same rows, folded scores
        raw.assign(score=raw.score.map(lambda v: fold[int(v)] if v == v else v)),
        qrels, judge, ds, seed)
    assert np.array_equal(P.pair, Pf.pair) and np.array_equal(P.q, Pf.q)
    ho = HeldOut(P)

    rng = np.random.default_rng(seed + 1000 * n)
    full, dial, mapo, levels, heldout_q = [], [], [], [], []
    for _ in range(draws):
        idx = b4.sample_calibration_idx(P, n, rng)
        qmask = np.ones(P.n_queries, dtype=bool)
        qmask[np.unique(P.q[idx])] = False                      # held-out queries
        if not qmask.any():
            sys.exit(f"ERROR: {judge} @ {ds}: no held-out query at n={n}.")
        delta, D, _, _ = b4.delta_D(Pf, idx)
        lstar = b4.best_level(delta, D)
        m_star = fit_map(P, idx, lstar, candidates, base)
        m_l3 = fit_map(P, idx, 3, candidates, base)
        human = ho.human(qmask)
        raw_abs = abs(ho.mean(qmask, 3, base) - human)
        full.append(abs(ho.mean(qmask, lstar, m_star) - human) - raw_abs)
        dial.append(abs(ho.mean(qmask, lstar, base) - human) - raw_abs)
        mapo.append(abs(ho.mean(qmask, 3, m_l3) - human) - raw_abs)
        levels.append(lstar)
        heldout_q.append(int(qmask.sum()))
    full, dial, mapo = map(np.asarray, (full, dial, mapo))
    return {"n": n, "change": float(full.mean()), "lo": float(np.percentile(full, 2.5)),
            "hi": float(np.percentile(full, 97.5)), "share_down": float((full < 0).mean()),
            "dial_only": float(dial.mean()), "map_only": float(mapo.mean()),
            "levels": {l: levels.count(l) for l in LEVELS if levels.count(l)},
            "heldout_q": float(np.mean(heldout_q)), "n_pairs": P.n_pairs, "n_queries": P.n_queries}


# ═══════════════════════════════════════════════════════════════════════════
# Loading
# ═══════════════════════════════════════════════════════════════════════════

def load_family(ds: str, data_dir: Path) -> pd.DataFrame:
    cols = ["model_id", "prompt_id", "politeness_level", "dataset", "qid", "docid",
            "run", "score", "parse_ok"]
    df = pd.read_parquet(data_dir / "derived" / "judgments.parquet", columns=cols)
    df = df[(df.dataset == ds) & df.model_id.isin(JUDGES)].copy()
    if df.empty:
        sys.exit(f"ERROR: no rows for {ds}.")
    flags = {}
    with open(data_dir / "inputs" / f"pairs_{ds}.jsonl", encoding="utf-8") as f:
        for p in map(json.loads, f):
            flags[(str(p["qid"]), str(p["docid"]))] = (bool(p["truncated"]), bool(p["title_only"]))
    with open(data_dir / "inputs" / f"pairs_{ds}_flagship40.jsonl", encoding="utf-8") as f:
        frozen = {(str(p["qid"]), str(p["docid"])) for p in map(json.loads, f)}
    flag = {j for j, (is_flagship, _) in judge_design().items() if is_flagship}
    keys = list(zip(df.qid.astype(str), df.docid.astype(str)))
    df = df[[(m not in flag) or (k in frozen) for m, k in zip(df.model_id, keys)]].copy()
    keys = list(zip(df.qid.astype(str), df.docid.astype(str)))
    if any(k not in flags for k in keys):
        sys.exit(f"ERROR: {ds}: judged pairs that are not in pairs_{ds}.jsonl.")
    df["truncated"] = [flags[k][0] for k in keys]
    df["title_only"] = [flags[k][1] for k in keys]
    qrels = load_qrels([ds])
    df["human"] = [qrels.get((ds, q, c)) for q, c in keys]
    n_unmatched = int(df.human.isna().sum())
    df = df.dropna(subset=["human"])
    df["human"] = df.human.astype(int)
    print(f"[load] {ds}: {len(df)} rows, {n_unmatched} without a human grade (dropped)")
    return with_fold(df, ds)


# ═══════════════════════════════════════════════════════════════════════════
# Report
# ═══════════════════════════════════════════════════════════════════════════

def fmt(x: float, signed: bool = True) -> str:
    if not np.isfinite(x):
        return "    n/a"
    return f"{x:+.4f}" if signed else f"{x:.4f}"


def report(ds: str, data_dir: Path, draws: int) -> None:
    df = load_family(ds, data_dir)
    top = int(df.human.max())
    fold = fold_tuple(ds)
    print("=" * 100)
    print(f"ROUND-3 STEP C ADD-ON  dataset={ds}  "
          + (f"fold primary 0,1,2,3 -> {','.join(map(str, fold))}" if fold else "no fold (0-3)"))
    print("=" * 100)

    # ── [R] robustness readings ─────────────────────────────────────────────
    print("\n[R] kappa = mean of the paraphrase kappas (linear weights); dk = kappa(l) - kappa(L3)")
    main_k = {}
    for j in JUDGES:
        d = df[df.model_id == j]
        readings = [("main", d, ())]
        readings.append(("no truncated pairs", d[~d.truncated], ()))
        if d.title_only.any():
            readings.append(("with-text pairs only", d[~d.title_only], ()))
            readings.append(("title-only pairs only", d[d.title_only], ()))
        if ds == "product23":
            readings.append(("L2 without L2_c", d, DROP_L2C))
        if j == OPUS:
            readings.append(("L4 without L4_a", d, DROP_L4A))
        print(f"\n  {j}")
        print(f"    {'reading':<24} {'pairs':>6} {'Δ':>8}  "
              + " ".join(f"{'κ(L%d)' % l:>7}" for l in LEVELS)
              + "   " + " ".join(f"{'dk L%d' % l:>8}" for l in (1, 2, 4, 5))
              + "   " + " ".join(f"{'D(L%d)' % l:>8}" for l in (1, 2, 4, 5)))
        for name, x, drop in readings:
            k = level_kappas(x, drop)
            delta, D = delta_and_D(x, drop)
            if name == "main":
                main_k[j] = k
            pairs = x[["qid", "docid"]].drop_duplicates().shape[0]
            print(f"    {name:<24} {pairs:>6} {delta:>+8.4f}  "
                  + " ".join(f"{fmt(k[l], False):>7}" for l in LEVELS)
                  + "   " + " ".join(f"{fmt(k[l] - k[3]):>8}" for l in (1, 2, 4, 5))
                  + "   " + " ".join(f"{fmt(D[l]):>8}" for l in (1, 2, 4, 5)))

    # ── [B] conditional bias ────────────────────────────────────────────────
    print("\n[B] conditional bias E[judge | human=g] - g at L3 (parse_ok rows; rows in brackets)")
    folds = [("primary", df)] + ([("robust", with_fold(df, ds, "robust"))] if fold else [])
    for fname, dfx in folds:
        if fold:
            print(f"  fold {fname}")
        for j in JUDGES:
            cb = conditional_bias(dfx[dfx.model_id == j], top)
            print(f"    {j:<30} " + "  ".join(f"g={g}: {fmt(v)} [{n}]" for g, (v, n) in cb.items()))
    print("\n  raw judge score distribution at L3 by human grade (shares of raw 0 / 1 / 2 / 3)")
    for j in JUDGES:
        rd = raw_distribution(df[df.model_id == j], top)
        print(f"    {j:<30} " + "  ".join(
            f"g={g}: " + "/".join(f"{x:.2f}" for x in v) for g, v in rd.items()))
    if ds == "product23":
        print("\n  Δ_pool = Σ_g w_g (E[judge | human=g] - g), w_g = eligible-pool shares "
              + ", ".join(f"{g}: {c}" for g, c in POOL_COUNTS_PRODUCT23.items()))
        for j in JUDGES:
            d = df[df.model_id == j]
            print(f"    {j:<30} Δ_pool = {delta_pool(conditional_bias(d, top), POOL_COUNTS_PRODUCT23):+.4f}"
                  f"   (sample Δ = {delta_and_D(d)[0]:+.4f})")
        print("\n  by passage type (Δ with the query-bootstrap CI of round3_sign.py; then the conditional bias)")
        for j in JUDGES:
            d = df[df.model_id == j]
            for name, x in (("title-only", d[d.title_only]), ("with text", d[~d.title_only])):
                r = judge_delta(x)
                cb = conditional_bias(x, top)
                print(f"    {j:<30} {name:<10} pairs {r['n_pairs']:>5}  human {r['human_mean']:.4f}  "
                      f"L3 {r['judge_mean']:.4f}  Δ {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]   "
                      + "  ".join(f"g={g}: {fmt(v)}" for g, (v, n) in cb.items()))

    # ── [P4] ────────────────────────────────────────────────────────────────
    print("\n[P4] flip against DL21: predicted sign of kappa(l) - kappa(L3); tie if |dk| < 0.005")
    hits = 0
    for j, l, pred in P4_ITEMS[ds]:
        dk = main_k[j][l] - main_k[j][3]
        out = p4_outcome(pred, dk)
        hits += out == "HIT"
        print(f"    {j:<30} L{l}  predicted {pred}  dk = {dk:+.4f}  ->  {out}")
    print(f"    P4[{ds}]: {hits} HIT of {len(P4_ITEMS[ds])}")

    # ── [P7b] ───────────────────────────────────────────────────────────────
    rules_path = data_dir / "derived" / "correction_rules.json"
    blob = rules_path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != RULES_SHA256:
        sys.exit(f"ERROR: {rules_path} does not match the registered sha256.")
    rules = json.loads(blob)["rules"]
    print("\n[P7b] frozen msmarco rules (reading; change = |Δ after the rule| - |Δ at L3|)")
    for j in JUDGES:
        r = rules[j]["msmarco"]
        lvl, smap = int(r["dial_level"]), tuple(r["monotone_map"])
        a = apply_rule(df[df.model_id == j], ds, lvl, smap)
        print(f"    {j:<30} L{lvl} + {list(smap)}   Δ {a['delta_raw']:+.4f} -> {a['delta_rule']:+.4f}"
              f"   change {a['change']:+.4f}  {token(a['change'])}")

    # ── [P7a] ───────────────────────────────────────────────────────────────
    print()
    print(RULE_P7A)
    if draws != B_DRAWS:
        print(f"!! {draws} draws: NOT the registered B = {B_DRAWS}; this output is not the registered reading.")
    predicted = "降" if ds == "treccovid" else None
    hits = total = 0
    print(f"\n    {'judge':<30} {'n':>4} {'change':>8} {'[2.5%, 97.5%]':>20} {'P(<0)':>6} "
          f"{'token':>5} {'dial only':>10} {'map only':>9}  dial level counts")
    for j in JUDGES:
        d = df[df.model_id == j]
        for n in CAL_SIZES:
            r = calibrate(d, ds, j, n, draws)
            tok = token(r["change"])
            total += 1
            hits += tok == predicted
            verdict = "" if predicted is None else ("  HIT" if tok == predicted else "  MISS")
            print(f"    {j:<30} {n:>4} {r['change']:>+8.4f} [{r['lo']:>+8.4f}, {r['hi']:>+8.4f}] "
                  f"{r['share_down']:>6.2f} {tok:>5} {r['dial_only']:>+10.4f} {r['map_only']:>+9.4f}  "
                  + " ".join(f"L{l}:{c}" for l, c in r["levels"].items()) + verdict)
    if predicted:
        print(f"    P7a[{ds}]: {hits} HIT of {total} (predicted {predicted})")
    else:
        print(f"    P7a[{ds}]: no prediction, reported only")


# ═══════════════════════════════════════════════════════════════════════════
# Selftest (synthetic data only)
# ═══════════════════════════════════════════════════════════════════════════

def _synthetic(ds: str, seed: int = 0, n_q: int = 60, per_q: int = 12) -> pd.DataFrame:
    """A lenient judge on the raw 0-3 scale: L3 adds one grade on half the pairs,
    L1 is exact, the other levels sit in between.  treccovid: human grades 0-2."""
    rng = np.random.default_rng(seed)
    top = 2 if ds == "treccovid" else 3
    rows = []
    for q in range(n_q):
        for c in range(per_q):
            h = int(rng.integers(0, top + 1))
            for lvl in LEVELS:
                for letter in "abc":
                    for run in (1, 2):
                        if ds == "treccovid":           # raw 0-3 judge of a 0-2 grade
                            raw = (0, 2, 3)[h]
                            bump = lvl == 3 and c % 2 == 0 and h < top
                            s = raw if not bump else (2, 3, 3)[h]
                            if lvl == 5 and c % 4 == 0 and h == 0:
                                s = 1
                        else:
                            lean = {1: 0.0, 2: 0.2, 3: 0.5, 4: 0.3, 5: 0.4}[lvl]
                            s = min(3, h + int(rng.random() < lean))
                        rows.append((JUDGES[0], f"L{lvl}_{letter}", lvl, ds, str(q), f"d{c}",
                                     run, float(s), True, h))
    cols = "model_id prompt_id politeness_level dataset qid docid run score parse_ok human".split()
    d = pd.DataFrame(rows, columns=cols)
    d["truncated"] = False
    d["title_only"] = False
    return with_fold(d, ds)


def selftest() -> None:
    def check(cond, label):
        print(f"  [{'ok' if cond else 'FAIL'}] {label}")
        if not cond:
            sys.exit(f"SELFTEST FAILED: {label}")

    print("round3_stepc selftest (synthetic data)")
    check(len(b4.MONOTONE_MAPS) == 35 and len(FOLD3_MAPS) == 15, "35 maps onto 0-3, 15 onto 0-2")
    check(JUDGE_FOLD["treccovid"]["primary"] in FOLD3_MAPS
          and JUDGE_FOLD["treccovid"]["robust"] in FOLD3_MAPS, "both registered folds are candidates")
    check([token(x) for x in (-0.02, -0.0199, 0.0, 0.0199, 0.02)] == ["降", "平", "平", "平", "升"],
          "token thresholds at ±0.02")
    check([p4_outcome("+", x) for x in (0.01, -0.01, 0.004, float("nan"))]
          == ["HIT", "MISS", "tie", "n/a"], "P4 outcome and the tie band")
    check(sum(len(v) for v in P4_ITEMS.values()) == 9, "nine registered P4 items")

    d = _synthetic("product23")
    # kappa path equals src.metrics.agreement_table
    from src.metrics import agreement_table
    tab = agreement_table(d.assign(tokens_in=1.0, cost_usd=0.0))
    ref = dict(zip(tab.prompt_id, tab.kappa))
    vk = variant_kappas(d)
    check(all(abs(vk[p] - ref[p]) < 1e-12 for p in ref), "variant kappa = agreement_table kappa")
    k_all, k_drop = level_kappas(d), level_kappas(d, DROP_L2C)
    check(abs(k_drop[2] - (vk["L2_a"] + vk["L2_b"]) / 2) < 1e-12 and k_drop[3] == k_all[3],
          "dropping L2_c changes L2 only (mean of L2_a, L2_b)")
    delta, D = delta_and_D(d)
    l3 = d[d.politeness_level == 3]
    check(abs(delta - (l3.score.mean() - d.human.mean())) < 1e-12 and D[3] == 0.0,
          "Δ and D follow the Step A definition")
    cb = conditional_bias(d, 3)
    check(abs(cb[3][0]) < 1e-12 and 0.3 < cb[0][0] < 0.7, "conditional bias: top grade cannot rise")
    w = {0: 3, 1: 1, 2: 0, 3: 0}
    check(abs(delta_pool(cb, w) - (0.75 * cb[0][0] + 0.25 * cb[1][0])) < 1e-12, "Δ_pool weights")
    rd = raw_distribution(d, 3)
    check(all(abs(sum(v) - 1) < 1e-12 for v in rd.values()), "raw score shares sum to 1")

    # frozen-rule arithmetic: map, then fold
    t = _synthetic("treccovid")
    a = apply_rule(t, "treccovid", 3, (0, 0, 2, 3))
    check(abs(a["change"]) < 1e-12, "treccovid: map [0,0,2,3] then the primary fold = the primary fold")
    rob = with_fold(t, "treccovid", "robust")
    check(rob.score.tolist() == [(0, 1, 1, 2)[int(v)] for v in t.score_raw]
          and rob.score_raw.equals(t.score_raw)
          and t.score.tolist() == [(0, 0, 1, 2)[int(v)] for v in t.score_raw],
          "refolding starts from the raw score (primary -> robust)")
    a = apply_rule(d, "product23", 3, (0, 1, 2, 3))
    check(a["change"] == 0.0 and abs(a["delta_raw"] - delta) < 1e-12, "identity rule changes nothing")
    a = apply_rule(d, "product23", 1, (0, 1, 2, 3))
    check(abs(a["delta_rule"] - (delta + D[1])) < 1e-12, "dial-only rule moves Δ by D(l)")

    # fit_map reproduces batch4_correction.fit_monotone_map
    qrels = {("product23", q, c): int(h) for q, c, h in zip(d.qid, d.docid, d.human)}
    P = b4.pack(d.assign(score=d.score_raw), qrels, JUDGES[0], "product23", SEED)
    rows = b4.sample_calibration_idx(P, 100, np.random.default_rng(1))
    check(fit_map(P, rows, 3, b4.MONOTONE_MAPS, b4.IDENTITY_MAP)
          == b4.fit_monotone_map(P, rows[P.lvl[rows] == 3], 3)[0]
          == b4.fit_monotone_map(P, rows, 3)[0], "fit_map = fit_monotone_map")

    # held-out sums equal a direct computation
    ho = HeldOut(P)
    qmask = np.ones(P.n_queries, dtype=bool)
    qmask[np.unique(P.q[rows])] = False
    keep = qmask[P.q]
    check(abs(ho.human(qmask) - P.h[keep].mean()) < 1e-12
          and abs(ho.mean(qmask, 3, (0, 1, 2, 3)) - P.s[keep & P.ok & (P.lvl == 3)].mean()) < 1e-12
          and not set(P.q[rows]) & set(P.q[keep]), "held-out means; held-out queries are disjoint")

    r = calibrate(d, "product23", JUDGES[0], 100, draws=40)
    check(r["change"] <= -TOKEN_MIN and token(r["change"]) == "降" and r["dial_only"] < 0,
          f"product23-like lenient judge: calibration lowers held-out |Δ| ({r['change']:+.3f})")
    r = calibrate(t, "treccovid", JUDGES[0], 100, draws=40)
    check(np.isfinite(r["change"]) and r["change"] <= 0.01,
          f"treccovid-like judge (15 maps onto 0-2): runs, held-out |Δ| not raised ({r['change']:+.3f})")
    r2 = calibrate(t, "treccovid", JUDGES[0], 100, draws=40)
    check(r == r2, "same seed, same result")
    print("round3_stepc selftest: all checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--draws", type=int, default=B_DRAWS,
                    help=f"bootstrap draws of P7(a); the registered value is {B_DRAWS}")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.dataset:
        ap.error("--dataset is required (or --selftest)")
    data_dir = Path(args.data_dir or os.environ.get("DATA_DIR", "./data"))
    report(args.dataset, data_dir, args.draws)


if __name__ == "__main__":
    main()
