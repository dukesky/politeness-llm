"""Round 3 follow-up readings, written after the Step C unboxing.  Nothing here is registered.

Sections (each prints what it needs to be traced back to the data):
  [S]  mechanism rank correlation: Spearman between the alignment change
       A(l) = |Delta + D(l)| - |Delta| and dk(l) = kappa(l) - kappa(L3) over the
       judge x level cells of one collection (the test of the paper's mechanism
       section, per collection)
  [K1] held-out kappa of the in-family correction, two-fold query-disjoint
       cross-fit: the convention of batch4_correction.crossfit (the paper's
       correction table, part A).  Round 3 collections only.
  [K2] held-out kappa in the registered P7(a) design (n = 100 / 200 labeled
       pairs, B = 1000, the same draws as scripts/round3_stepc.py).  P7(a)
       registered the change in held-out |Delta|; the kappa columns are extra.
  [G]  grade mix and grade-conditional bias E[judge | human = g] - g at L3, with
       Delta = sum_g p_g b_g and the equal-mix value mean_g b_g

Human grades: src.qrels.load_qrels when it can run; otherwise, in this order,
a TREC qrels file given with --qrels-file DATASET=PATH, or the ``rel`` field of
inputs/pairs_<dataset>.jsonl (written from the same qrels by src/build_pairs.py).
The source is printed.

Usage:
    python scripts/round3_followup.py --selftest
    python scripts/round3_followup.py --data-dir $DATA_DIR --sections S K1 K2 --dataset treccovid product23
    python scripts/round3_followup.py --data-dir $DATA_DIR --sections S G --dataset dl21 dl22 antique treccovid product23
    python scripts/round3_followup.py --data-dir $DATA_DIR --sections G --dataset dl19 dl20 \
        --qrels-file dl19=2019qrels-pass.txt --qrels-file dl20=2020qrels-pass.txt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from src.qrels import DATASETS, DROP_NEGATIVE, GRADE_OFFSET, HUMAN_MAX, ROUND3, load_qrels  # noqa: E402
import batch4_correction as b4  # noqa: E402
import round3_stepc as r3  # noqa: E402
from batch1r_stats import kappa_from_cm  # noqa: E402
from round3_sign import JUDGES  # noqa: E402

LEVELS = (1, 2, 3, 4, 5)
SEED = 42
REASONING_NATIVE = ("google/gemini-3.8-flash",)     # reported apart in the pre-registration
FOLDS = {"treccovid": ("primary", "robust")}


# ═══════════════════════════════════════════════════════════════════════════
# Loading
# ═══════════════════════════════════════════════════════════════════════════

def read_trec_qrels(path: Path, ds: str) -> dict:
    """TREC qrels file (qid iteration docid grade) -> {(ds, qid, docid): grade on the common scale}.
    Same handling as src.qrels.load_qrels: negative rows dropped where the dataset says so, the
    grade offset applied, an out-of-range grade aborts, a repeated key keeps the last row
    (round 3 collections: the largest grade)."""
    offset, top = GRADE_OFFSET.get(ds, 0), HUMAN_MAX.get(ds, 3)
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                continue
            qid, docid, raw = parts[0], parts[2], int(parts[3])
            if raw < 0 and ds in DROP_NEGATIVE:
                continue
            if not (-offset <= raw <= top - offset):
                sys.exit(f"ERROR: {path}: grade {raw} outside the documented range of {ds}.")
            key = (ds, qid, docid)
            out[key] = max(out[key], raw + offset) if (ds in ROUND3 and key in out) else raw + offset
    return out


def human_grades(ds: str, data_dir: Path, qrels_files: dict) -> tuple:
    """({(ds, qid, docid): grade}, source) or (None, reason)."""
    if ds in qrels_files:
        return read_trec_qrels(Path(qrels_files[ds]), ds), f"qrels file {qrels_files[ds]}"
    have_ir = True
    try:
        import ir_datasets  # noqa: F401
    except ImportError:
        have_ir = False
    if have_ir or DATASETS.get(ds) is None:
        return load_qrels([ds], quiet=True), "src.qrels.load_qrels"
    pairs = data_dir / "inputs" / f"pairs_{ds}.jsonl"
    out, offset = {}, GRADE_OFFSET.get(ds, 0)
    with open(pairs, encoding="utf-8") as f:
        for p in map(json.loads, f):
            if "rel" not in p:
                return None, (f"no ir_datasets here and {pairs.name} carries no rel field; "
                              f"pass --qrels-file {ds}=PATH")
            out[(ds, str(p["qid"]), str(p["docid"]))] = int(p["rel"]) + offset
    return out, f"rel field of {pairs.name}" + (f" (shifted by {offset:+d})" if offset else "")


def load_rows(ds: str, data_dir: Path, qrels_files: dict, models=None):
    """Judgments of ``ds`` on its main sample (inputs/pairs_<ds>.jsonl; later top-up pairs are
    left out, so the rows do not depend on where the human grades come from), with a human
    grade; flagship judges restricted to the frozen pairs.  Returns None when no human grades
    can be read here."""
    qrels, source = human_grades(ds, data_dir, qrels_files)
    if qrels is None:
        print(f"[load] {ds}: SKIPPED — {source}")
        return None
    cols = ["model_id", "prompt_id", "politeness_level", "dataset", "qid", "docid",
            "run", "score", "parse_ok"]
    df = pd.read_parquet(data_dir / "derived" / "judgments.parquet", columns=cols,
                         filters=[("dataset", "==", ds)])
    df = df[df.politeness_level.astype(int).between(1, 5)]      # the fifteen tone variants only
    if models is not None:
        df = df[df.model_id.isin(models)]
    if df.empty:
        sys.exit(f"ERROR: no rows for {ds}.")
    with open(data_dir / "inputs" / f"pairs_{ds}.jsonl", encoding="utf-8") as f:
        main = {(str(p["qid"]), str(p["docid"])) for p in map(json.loads, f)}
    keys = list(zip(df.qid.astype(str), df.docid.astype(str)))
    in_main = np.fromiter((k in main for k in keys), dtype=bool, count=len(keys))
    n_outside = int((~in_main).sum())
    df = df[in_main].copy()
    frozen_path = data_dir / "inputs" / f"pairs_{ds}_flagship40.jsonl"
    keys = list(zip(df.qid.astype(str), df.docid.astype(str)))
    if frozen_path.exists():
        with open(frozen_path, encoding="utf-8") as f:
            frozen = {(str(p["qid"]), str(p["docid"])) for p in map(json.loads, f)}
        flag = b4.flagship_model_ids(REPO / "config" / "models.yaml")
        df = df[[(m not in flag) or (k in frozen) for m, k in zip(df.model_id, keys)]].copy()
        keys = list(zip(df.qid.astype(str), df.docid.astype(str)))
    df["human"] = [qrels.get((ds, q, c)) for q, c in keys]
    n_unmatched = int(df.human.isna().sum())
    df = df.dropna(subset=["human"])
    df["human"] = df.human.astype(int)
    print(f"[load] {ds}: {len(df)} rows on the pairs of pairs_{ds}.jsonl "
          f"({n_outside} rows on other pairs left out, {n_unmatched} without a human grade dropped); "
          f"human grades from {source}")
    return r3.with_fold(df, ds)


def folds_of(ds: str) -> tuple:
    return FOLDS.get(ds, (None,))


def tag(ds: str, fold) -> str:
    return ds if fold is None else f"{ds}/{fold}"


def refold(df: pd.DataFrame, ds: str, fold) -> pd.DataFrame:
    return df if fold in (None, "primary") else r3.with_fold(df, ds, fold)


# ═══════════════════════════════════════════════════════════════════════════
# [S] mechanism rank correlation
# ═══════════════════════════════════════════════════════════════════════════

def gross_offset(d: pd.DataFrame) -> dict:
    """level -> sum_g p_g |E[judge | human = g, level] - g|: the offset grade by grade, weighted by
    the grade mix of the judged pairs (parse_ok rows for the judge means)."""
    pairs = d.drop_duplicates(["qid", "docid"])
    ok = d[d.parse_ok & d.score.notna()]
    means = ok.groupby(["politeness_level", "human"]).score.mean()
    out = {}
    for l in LEVELS:
        out[l] = float(sum((pairs.human == g).mean() * abs(means[(l, g)] - g)
                           for g in sorted(pairs.human.unique())))
    return out


def mechanism_cells(df: pd.DataFrame, judges) -> list:
    """One cell per judge and non-neutral level.  A: change of the mean offset; AG: change of the
    grade-by-grade offset; dk: kappa(l) - kappa(L3)."""
    cells = []
    for j in judges:
        d = df[df.model_id == j]
        if d.empty:
            continue
        k = r3.level_kappas(d)
        delta, D = r3.delta_and_D(d)
        gross = gross_offset(d)
        for l in (1, 2, 4, 5):
            cells.append({"judge": j, "level": l, "delta": delta, "D": D[l],
                          "A": abs(delta + D[l]) - abs(delta), "gross3": gross[3],
                          "AG": gross[l] - gross[3], "k3": k[3], "k": k[l], "dk": k[l] - k[3]})
    return cells


def rho(cells: list, x: str = "A") -> tuple:
    if len(cells) < 3:
        return float("nan"), float("nan")
    r = spearmanr([c[x] for c in cells], [c["dk"] for c in cells])
    return float(r[0]), float(r[1])


def print_rho(label: str, cells: list, x: str = "A") -> None:
    judges = list(dict.fromkeys(c["judge"] for c in cells))
    r, p = rho(cells, x)
    line = f"    {label:<34} cells {len(cells):>3}  rho = {r:+.3f}  p = {p:.2g}"
    nr = [c for c in cells if c["judge"] not in REASONING_NATIVE]
    if 3 <= len(nr) < len(cells):
        r2, p2 = rho(nr, x)
        line += f"   | without the reasoning-native judge: cells {len(nr)}  rho = {r2:+.3f}  p = {p2:.2g}"
    if len(judges) > 2:
        loo = [rho([c for c in cells if c["judge"] != j], x)[0] for j in judges]
        line += f"   | leave one judge out: {min(loo):+.3f} .. {max(loo):+.3f}"
    print(line)


def section_S(frames: dict) -> None:
    print("\n" + "=" * 100)
    print("[S] mechanism rank correlation.  A(l) = |Δ + D(l)| - |Δ| (negative: level l moves the judge")
    print("    toward the assessors' mean);  dk(l) = κ(l) - κ(L3);  Spearman over judge x level cells.")
    print("    κ = mean of the paraphrase kappas; Δ, D with the Step A convention.")
    print("    Post hoc, grade by grade: G(l) = Σ_g p_g |E[judge | human = g, l] - g| (p_g: grade mix of the")
    print("    judged pairs), AG(l) = G(l) - G(L3).  |Δ| / G(L3) says how one-sided the offset is (1: the")
    print("    judge errs in one direction at every grade; 0: the grade-wise offsets cancel in the mean).")
    print("=" * 100)
    summary, pooled = [], {}
    for ds, df in frames.items():
        for fold in folds_of(ds):
            x = refold(df, ds, fold)
            cells = mechanism_cells(x, JUDGES)
            if not cells:
                continue
            print(f"\n  {tag(ds, fold)}")
            print(f"    {'judge':<30} {'lvl':>3} {'Δ':>8} {'D(l)':>8} {'A(l)':>8} {'κ(L3)':>7} {'κ(l)':>7} {'dk':>8}"
                  f"   {'G(L3)':>7} {'|Δ|/G':>6} {'AG(l)':>8}")
            for c in cells:
                print(f"    {c['judge']:<30} L{c['level']:<2} {c['delta']:>+8.4f} {c['D']:>+8.4f} "
                      f"{c['A']:>+8.4f} {c['k3']:>7.4f} {c['k']:>7.4f} {c['dk']:>+8.4f}"
                      f"   {c['gross3']:>7.4f} {abs(c['delta']) / c['gross3']:>6.2f} {c['AG']:>+8.4f}")
            summary.append((tag(ds, fold), cells))
            if fold in (None, "primary"):
                pooled[ds] = cells
    r3_cells = [c for ds in ROUND3 if ds in pooled for c in pooled[ds]]
    for x, title in (("A", "Spearman(A, dk): the mean offset"),
                     ("AG", "Spearman(AG, dk): the grade-by-grade offset (post hoc)")):
        print(f"\n  {title}")
        for label, cells in summary:
            print_rho(label, cells, x)
        if all(ds in pooled for ds in ROUND3):
            print_rho("treccovid/primary + product23", r3_cells, x)
        if len(pooled) > len([ds for ds in ROUND3 if ds in pooled]):
            print_rho("all collections above (primary)", [c for cells in pooled.values() for c in cells], x)
    print("\n  one-sidedness |Δ| / G(L3), range over the judges")
    for label, cells in summary:
        v = [abs(c["delta"]) / c["gross3"] for c in cells]
        print(f"    {label:<34} {min(v):.2f} .. {max(v):.2f}")


# ═══════════════════════════════════════════════════════════════════════════
# [K] held-out kappa of the in-family correction
# ═══════════════════════════════════════════════════════════════════════════

def packs_for(d: pd.DataFrame, ds: str, judge: str):
    """(P raw scores, Pf analysis-scale scores, candidate maps, base map) as in round3_stepc.calibrate.
    Maps act on the raw 0-3 score; ``base`` reproduces the unmapped reading."""
    fold = r3.fold_tuple(ds)
    base = fold if fold is not None else b4.IDENTITY_MAP
    candidates = r3.FOLD3_MAPS if fold is not None else b4.MONOTONE_MAPS
    qrels = {(ds, str(q), str(c)): int(h) for q, c, h in zip(d.qid, d.docid, d.human)}
    raw = d.assign(dataset=ds, score=d.score_raw)
    P = b4.pack(raw, qrels, judge, ds, SEED)
    Pf = P if fold is None else b4.pack(
        raw.assign(score=raw.score.map(lambda v: fold[int(v)] if v == v else v)),
        qrels, judge, ds, SEED)
    assert np.array_equal(P.pair, Pf.pair) and np.array_equal(P.q, Pf.q)
    return P, Pf, candidates, base


def crossfit_family(P, Pf, candidates, base) -> dict:
    """batch4_correction.crossfit with an explicit candidate list and base map (the two coincide
    when base is the identity and the candidates are the 35 maps)."""
    fa, fb = b4.fold_indices(P)
    if fa.size == 0 or fb.size == 0:
        sys.exit(f"ERROR: {P.model} @ {P.scope}: one cross-fit fold is empty.")
    halves = []
    for fit, ev in ((fa, fb), (fb, fa)):
        d_fit, D_fit, _, _ = b4.delta_D(Pf, fit, strict=False)
        d_ev, _, _, qm = b4.delta_D(Pf, ev, strict=False)
        k_ev = b4.level_kappas(P, ev, smap=base)
        k3 = k_ev[3]
        l_dial = b4.best_level(d_fit, D_fit)
        m3 = r3.fit_map(P, fit, 3, candidates, base)
        mc = r3.fit_map(P, fit, l_dial, candidates, base)
        halves.append({
            "kappa_L3": k3, "dial_level": l_dial, "map_L3": m3, "map_combined": mc,
            "dkappa_dial": k_ev[l_dial] - k3,
            "dkappa_remap": b4.level_kappas(P, ev, smap=m3, levels=[3])[3] - k3,
            "dkappa_combined": b4.level_kappas(P, ev, smap=mc, levels=[l_dial])[l_dial] - k3,
            "delta_ev_L3": d_ev,
            "delta_ev_dial": b4.mean_score_mapped(P, ev, l_dial, base) - qm,
            "delta_ev_remap": b4.mean_score_mapped(P, ev, 3, m3) - qm,
            "delta_ev_combined": b4.mean_score_mapped(P, ev, l_dial, mc) - qm,
        })
    out = {"halves": halves, "kappa_L3": float(np.mean([h["kappa_L3"] for h in halves])),
           "abs_delta_L3": float(np.mean([abs(h["delta_ev_L3"]) for h in halves]))}
    for k in ("dkappa_dial", "dkappa_remap", "dkappa_combined"):
        out[k] = float(np.mean([h[k] for h in halves]))
    for k in ("delta_ev_dial", "delta_ev_remap", "delta_ev_combined"):
        out["abs_" + k] = float(np.mean([abs(h[k]) for h in halves]))
    return out


def section_K1(frames: dict) -> list:
    rows_out = []
    print("\n" + "=" * 100)
    print("[K1] in-family correction, two-fold query-disjoint cross-fit (fit on one half of the queries,")
    print("     evaluate on the other, swap, average): the convention of batch4_correction.crossfit.")
    print("     dial = level minimising |Δ + D(l)| on the fit half; map = κ-maximising monotone map on the")
    print("     fit half (at L3: 'map'; at the dial level: 'both').  treccovid: dial on the primary-folded")
    print("     scale, maps {0..3} -> {0..2} on the raw score.  All numbers on the held-out half.")
    print("=" * 100)
    for ds, df in frames.items():
        print(f"\n  {ds}")
        print(f"    {'judge':<30} {'κ(L3)':>7} {'dκ dial':>8} {'dκ map':>8} {'dκ both':>8}   "
              f"{'|Δ| L3':>7} {'dial':>7} {'map':>7} {'both':>7}   dial level / map(L3) / map(both) per half")
        for j in JUDGES:
            d = df[df.model_id == j]
            if d.empty:
                continue
            P, Pf, candidates, base = packs_for(d, ds, j)
            c = crossfit_family(P, Pf, candidates, base)
            if r3.fold_tuple(ds) is None:
                ref = b4.crossfit(P, True, True)
                for k in ("kappa_L3", "dkappa_dial", "dkappa_remap", "dkappa_combined",
                          "abs_delta_L3", "abs_delta_ev_combined"):
                    assert abs(ref[k] - c[k]) < 1e-12, (j, k)
            rows_out.append({"collection": ds, "judge": j, **{k: v for k, v in c.items() if k != "halves"},
                             "dial_levels": [int(h["dial_level"]) for h in c["halves"]],
                             "maps_L3": ["".join(map(str, h["map_L3"])) for h in c["halves"]]})
            desc = "; ".join(f"L{h['dial_level']} {''.join(map(str, h['map_L3']))} "
                             f"{''.join(map(str, h['map_combined']))}" for h in c["halves"])
            print(f"    {j:<30} {c['kappa_L3']:>7.4f} {c['dkappa_dial']:>+8.4f} {c['dkappa_remap']:>+8.4f} "
                  f"{c['dkappa_combined']:>+8.4f}   {c['abs_delta_L3']:>7.4f} {c['abs_delta_ev_dial']:>7.4f} "
                  f"{c['abs_delta_ev_remap']:>7.4f} {c['abs_delta_ev_combined']:>7.4f}   {desc}")
        if r3.fold_tuple(ds) is None:
            print("    [check] equal to batch4_correction.crossfit for every judge")
    return rows_out


class HeldOutKappa:
    """Per-query confusion counts: held-out kappa for any level and map without touching rows."""

    def __init__(self, P):
        self.P = P
        self.cm = np.zeros((P.n_queries, P.n_variants, 4, 4))
        ok = P.ok
        np.add.at(self.cm, (P.q[ok], P.v[ok], P.h[ok], P.s[ok].astype(np.int64)), 1.0)
        self.by_level = {l: [v for v in range(P.n_variants) if P.vlevel[v] == l] for l in LEVELS}

    def total(self, qmask) -> np.ndarray:
        return self.cm[qmask].sum(axis=0)

    def kappa(self, total: np.ndarray, level: int, smap) -> float:
        """Paraphrase-mean linear-weighted kappa at ``level`` after ``smap`` (batch4 level_kappas)."""
        m = np.asarray(smap, dtype=np.int64)
        vals = []
        for v in self.by_level[level]:
            if total[v].sum() <= b4.MIN_N_KAPPA:
                continue
            cm = np.zeros((4, 4))
            for s in range(4):
                cm[:, m[s]] += total[v][:, s]
            k = kappa_from_cm(cm)
            if np.isfinite(k):
                vals.append(k)
        return float(np.mean(vals)) if vals else float("nan")


def calibrate_kappa(d: pd.DataFrame, ds: str, judge: str, n: int, draws: int) -> dict:
    """The P7(a) loop of round3_stepc.calibrate (same generator, same draws) with held-out kappa."""
    P, Pf, candidates, base = packs_for(d, ds, judge)
    ho, hk = r3.HeldOut(P), HeldOutKappa(P)
    rng = np.random.default_rng(SEED + 1000 * n)
    k3s, dial, mapo, full, dabs = [], [], [], [], []
    for _ in range(draws):
        idx = b4.sample_calibration_idx(P, n, rng)
        qmask = np.ones(P.n_queries, dtype=bool)
        qmask[np.unique(P.q[idx])] = False
        if not qmask.any():
            sys.exit(f"ERROR: {judge} @ {ds}: no held-out query at n={n}.")
        delta, D, _, _ = b4.delta_D(Pf, idx)
        lstar = b4.best_level(delta, D)
        m_star = r3.fit_map(P, idx, lstar, candidates, base)
        m_l3 = r3.fit_map(P, idx, 3, candidates, base)
        tot = hk.total(qmask)
        k3 = hk.kappa(tot, 3, base)
        k3s.append(k3)
        dial.append(hk.kappa(tot, lstar, base) - k3)
        mapo.append(hk.kappa(tot, 3, m_l3) - k3)
        full.append(hk.kappa(tot, lstar, m_star) - k3)
        human = ho.human(qmask)
        dabs.append(abs(ho.mean(qmask, lstar, m_star) - human) - abs(ho.mean(qmask, 3, base) - human))
    k3s, dial, mapo, full, dabs = map(np.asarray, (k3s, dial, mapo, full, dabs))
    return {"n": n, "kappa_L3": float(k3s.mean()), "dial": float(dial.mean()), "map": float(mapo.mean()),
            "full": float(full.mean()), "lo": float(np.percentile(full, 2.5)),
            "hi": float(np.percentile(full, 97.5)), "share_up": float((full > 0).mean()),
            "abs_delta_change": float(dabs.mean())}


def section_K2(frames: dict, draws: int) -> None:
    print("\n" + "=" * 100)
    print("[K2] held-out κ in the P7(a) design: n labeled pairs drawn query by query, dial and map fitted")
    print("     on them, evaluated on the queries not drawn; mean over the draws (generator and draws of")
    print("     scripts/round3_stepc.py, so 'Δ|Δ| full' repeats its 'change' column).  dκ against the")
    print("     held-out κ(L3).  'full' = dial + map at the dial level; 'map' = map fitted at L3.")
    print("=" * 100)
    if draws != r3.B_DRAWS:
        print(f"!! {draws} draws, not the registered B = {r3.B_DRAWS}.")
    for ds, df in frames.items():
        print(f"\n  {ds}")
        print(f"    {'judge':<30} {'n':>4} {'κ(L3)':>7} {'dκ dial':>8} {'dκ map':>8} {'dκ full':>8} "
              f"{'[2.5%, 97.5%]':>20} {'P(>0)':>6} {'Δ|Δ| full':>10}")
        for j in JUDGES:
            d = df[df.model_id == j]
            if d.empty:
                continue
            for n in r3.CAL_SIZES:
                r = calibrate_kappa(d, ds, j, n, draws)
                print(f"    {j:<30} {n:>4} {r['kappa_L3']:>7.4f} {r['dial']:>+8.4f} {r['map']:>+8.4f} "
                      f"{r['full']:>+8.4f} [{r['lo']:>+8.4f}, {r['hi']:>+8.4f}] {r['share_up']:>6.2f} "
                      f"{r['abs_delta_change']:>+10.4f}")


# ═══════════════════════════════════════════════════════════════════════════
# [G] grade mix and grade-conditional bias
# ═══════════════════════════════════════════════════════════════════════════

def grade_profile(d: pd.DataFrame) -> dict:
    """Grade mix of the judge's pairs and the conditional bias at L3 (parse_ok rows)."""
    top = int(d.human.max())
    pairs = d.drop_duplicates(["qid", "docid"])
    mix = [float((pairs.human == g).mean()) for g in range(top + 1)]
    cb = r3.conditional_bias(d, top)
    bias = [cb[g][0] for g in range(top + 1)]
    delta, _ = r3.delta_and_D(d)
    return {"pairs": len(pairs), "top": top, "mix": mix, "bias": bias, "delta": delta,
            "weighted": float(np.nansum(np.asarray(mix) * np.asarray(bias))),
            "uniform": float(np.nanmean(bias))}


def section_G(frames: dict) -> None:
    print("\n" + "=" * 100)
    print("[G] grade mix p_g of the judged pairs, conditional bias b_g = E[judge | human = g] - g at L3,")
    print("    Δ (Step A convention), Σ p_g b_g (equals Δ up to parse failures), and the equal-mix value")
    print("    mean_g b_g.  * marks the six Round 3 judges.  Flagship judges: frozen 40% pairs.")
    print("=" * 100)
    for ds, df in frames.items():
        for fold in folds_of(ds):
            x = refold(df, ds, fold)
            print(f"\n  {tag(ds, fold)}")
            print(f"    {'judge':<32} {'pairs':>6}  {'mix p_g':<20} {'bias b_g':<32} {'Δ':>8} {'Σp·b':>8} {'equal mix':>9}")
            models = [j for j in JUDGES if (x.model_id == j).any()]
            models += sorted(m for m in x.model_id.unique() if m not in JUDGES)
            for j in models:
                g = grade_profile(x[x.model_id == j])
                print(f"    {('*' if j in JUDGES else ' ') + j:<32} {g['pairs']:>6}  "
                      f"{'/'.join(f'{p:.2f}' for p in g['mix']):<20} "
                      f"{' '.join(f'{b:+.3f}' for b in g['bias']):<32} "
                      f"{g['delta']:>+8.4f} {g['weighted']:>+8.4f} {g['uniform']:>+9.4f}")


# ═══════════════════════════════════════════════════════════════════════════
# Selftest (synthetic data only)
# ═══════════════════════════════════════════════════════════════════════════

def selftest() -> None:
    import tempfile
    n_ok = 0

    def check(cond, label):
        nonlocal n_ok
        if not cond:
            sys.exit(f"SELFTEST FAILED: {label}")
        n_ok += 1
        print(f"  ok  {label}")

    j = JUDGES[0]
    # [S]
    cells = [{"judge": "a", "A": a, "dk": -a} for a in (0.1, -0.2, 0.3, -0.4)]
    check(abs(rho(cells)[0] + 1.0) < 1e-12, "rho of an exactly opposite ordering is -1")
    syn = r3._synthetic("product23", seed=1)
    mc = mechanism_cells(syn, JUDGES)
    k = r3.level_kappas(syn)
    delta, D = r3.delta_and_D(syn)
    check(len(mc) == 4 and all(abs(c["dk"] - (k[c["level"]] - k[3])) < 1e-12 for c in mc),
          "one cell per non-neutral level, dk = kappa(l) - kappa(L3)")
    check(all(abs(c["A"] - (abs(delta + D[c["level"]]) - abs(delta))) < 1e-12 for c in mc),
          "A(l) = |Delta + D(l)| - |Delta|")
    check(rho(mc)[0] < -0.9, "a lenient synthetic judge: drifts toward the assessors raise kappa (rho < -0.9)")
    go = gross_offset(syn)
    check(all(abs(c["AG"] - (go[c["level"]] - go[3])) < 1e-12 for c in mc) and abs(go[1]) < 1e-12,
          "AG(l) = G(l) - G(L3); G is 0 at the level where the synthetic judge is exact")
    check(all(go[l] >= abs(delta + D[l]) - 1e-9 for l in LEVELS),
          "the grade-by-grade offset is never below the absolute mean offset")

    # [K1]
    P, Pf, cand, base = packs_for(syn, "product23", j)
    ref, mine = b4.crossfit(P, True, True), crossfit_family(P, Pf, cand, base)
    check(all(abs(ref[x] - mine[x]) < 1e-12 for x in
              ("kappa_L3", "dkappa_dial", "dkappa_remap", "dkappa_combined", "abs_delta_L3",
               "abs_delta_ev_dial", "abs_delta_ev_remap", "abs_delta_ev_combined")),
          "unfolded: crossfit_family equals batch4_correction.crossfit")
    check(all(h["map_L3"] == r["map_L3"] and h["dial_level"] == r["dial_level"]
              for h, r in zip(mine["halves"], ref["halves"])), "unfolded: same dial levels and maps")
    tc = r3._synthetic("treccovid", seed=2)
    Pt, Ptf, candt, baset = packs_for(tc, "treccovid", j)
    ct = crossfit_family(Pt, Ptf, candt, baset)
    check(baset == (0, 0, 1, 2) and all(max(m) <= 2 for m in candt) and len(candt) == 15,
          "treccovid: base is the primary fold, 15 candidate maps onto 0-2")
    fa, fb = b4.fold_indices(Pt)
    check(abs(ct["kappa_L3"] - np.mean([b4.level_kappas(Ptf, i, levels=[3])[3] for i in (fb, fa)])) < 1e-12,
          "treccovid: held-out kappa(L3) through the base map equals kappa of the folded scores")
    check(abs(ct["abs_delta_L3"] - np.mean([abs(b4.delta_D(Ptf, i)[0]) for i in (fb, fa)])) < 1e-12,
          "treccovid: held-out |Delta| at L3 is the folded reading")

    # [K2]
    hk = HeldOutKappa(Pt)
    rng = np.random.default_rng(0)
    idx = b4.sample_calibration_idx(Pt, 100, rng)
    qmask = np.ones(Pt.n_queries, dtype=bool)
    qmask[np.unique(Pt.q[idx])] = False
    rows = np.where(qmask[Pt.q])[0]
    tot = hk.total(qmask)
    for lvl, m in ((3, baset), (5, (0, 1, 1, 2)), (1, (0, 0, 0, 2))):
        check(abs(hk.kappa(tot, lvl, m) - b4.level_kappas(Pt, rows, smap=m, levels=[lvl])[lvl]) < 1e-12,
              f"per-query counts give the row-level kappa (L{lvl}, map {m})")
    for ds, frame in (("product23", syn), ("treccovid", tc)):
        a = calibrate_kappa(frame, ds, j, 100, 25)
        b = r3.calibrate(frame, ds, j, 100, 25)
        check(abs(a["abs_delta_change"] - b["change"]) < 1e-12,
              f"{ds}: same draws as round3_stepc.calibrate (identical change in held-out |Delta|)")
    a = calibrate_kappa(syn, "product23", j, 100, 25)
    check(abs(a["dial"] - (1 - a["kappa_L3"])) < 1e-12 and abs(a["full"] - a["dial"]) < 1e-12,
          "synthetic judge exact at L1: the dial picks L1, held-out kappa becomes 1, the map adds nothing")

    # [G]
    g = grade_profile(syn)
    check(abs(g["weighted"] - g["delta"]) < 1e-9, "no parse failures: sum_g p_g b_g equals Delta")
    check(abs(sum(g["mix"]) - 1) < 1e-12 and len(g["bias"]) == 4, "grade mix sums to 1, one bias per grade")
    g2 = grade_profile(r3.with_fold(tc, "treccovid", "robust"))
    g1 = grade_profile(tc)
    check(all(b2 >= b1 - 1e-12 for b1, b2 in zip(g1["bias"], g2["bias"])),
          "treccovid: the robust fold is never below the primary one, grade by grade")

    # qrels file
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "q.txt"
        p.write_text("1 0 d1 2\n1 0 d2 0\n1 0 d1 3\n2 Q0 d9 1\n")
        q = read_trec_qrels(p, "dl19")
        check(q == {("dl19", "1", "d1"): 3, ("dl19", "1", "d2"): 0, ("dl19", "2", "d9"): 1},
              "TREC qrels file: four columns, a repeated key keeps the last row")
        p.write_text("1 0 d1 4\n1 0 d2 1\n")
        check(read_trec_qrels(p, "antique") == {("antique", "1", "d1"): 3, ("antique", "1", "d2"): 0},
              "TREC qrels file: the ANTIQUE offset is applied")
        p.write_text("1 0 d1 -1\n1 0 d2 2\n1 0 d2 1\n")
        check(read_trec_qrels(p, "treccovid") == {("treccovid", "1", "d2"): 2},
              "TREC qrels file: treccovid drops -1 rows and keeps the largest grade of a repeated key")
    print(f"selftest: {n_ok} checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dataset", nargs="+", default=list(ROUND3), choices=sorted(DATASETS))
    ap.add_argument("--sections", nargs="+", default=["S", "K1", "K2", "G"], choices=["S", "K1", "K2", "G"])
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    ap.add_argument("--qrels-file", action="append", default=[], metavar="DATASET=PATH")
    ap.add_argument("--draws", type=int, default=r3.B_DRAWS)
    ap.add_argument("--k1-all", action="store_true", help="[K1] on every collection given, not only the Round 3 ones")
    ap.add_argument("--all-judges", action="store_true", help="every judge with rows (default: the six Round 3 judges)")
    ap.add_argument("--json", default=None, help="write the [K1] rows to this JSON file")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.data_dir:
        sys.exit("ERROR: --data-dir (or $DATA_DIR) is required.")
    os.chdir(REPO)
    data_dir = Path(args.data_dir)
    os.environ["DATA_DIR"] = str(data_dir)          # src.qrels reads the product23 qrels from here
    qrels_files = dict(x.split("=", 1) for x in args.qrels_file)
    print(f"ROUND-3 FOLLOW-UP  git {b4.git_hash()}  datasets {args.dataset}  sections {args.sections}")
    frames = {}
    for ds in args.dataset:
        df = load_rows(ds, data_dir, qrels_files)
        if df is not None:
            frames[ds] = df
    global JUDGES
    if args.all_judges:
        present = set().union(*(set(df.model_id.unique()) for df in frames.values()))
        JUDGES = tuple([j for j in JUDGES if j in present] + sorted(present - set(JUDGES)))
        print("judges:", ", ".join(JUDGES))
    six = {ds: df[df.model_id.isin(JUDGES)] for ds, df in frames.items()}
    new = {ds: df for ds, df in six.items() if ds in ROUND3}
    if "S" in args.sections:
        section_S(six)
    if "K1" in args.sections:
        k1 = section_K1(six if args.k1_all else new)
        if args.json:
            with open(args.json, "w", encoding="utf-8") as f:
                json.dump({"git": b4.git_hash(), "K1": k1}, f, indent=1, default=float)
            print(f"[json] {args.json}")
    if "K2" in args.sections:
        section_K2(new, args.draws)
    if "G" in args.sections:
        section_G(frames)


if __name__ == "__main__":
    main()
