#!/usr/bin/env python3
"""Three readings of the records of rounds 5 and 7, computed after both rounds were opened (post hoc).

The ten units with token probabilities (seven of round 5; three judges on TREC-COVID, round 7,
primary fold), the protocol of round5_adjust.py: a setting is chosen on 200 labelled pairs of one
half of the queries and scored on the other half, 500 splits, the same splits and seed, so the
rows at recall 0.90 and precision 0.80 are the registered ones.

    targets      [T] recall targets .80 .85 .90 .95 (then the best precision) and precision targets
                 .70 .80 .90 (then the best recall): the neutral prompt, the best tone wrapper, the
                 cut on the expected grade of one call.  Held-out medians with 5th and 95th
                 percentiles, the share of splits within 0.02 of the target, the share of splits in
                 which some setting reaches the target on the labelled pairs (else the rule takes the
                 setting that comes closest), and the target aimed at against the target reached.
                 [K] the two-parameter calibration of round5_posthoc.py, P(relevant) = logistic(a s + b)
                 fitted on the labelled pairs, used in two ways: cut at one half, and the cut picked on
                 the pairs to be scored from their calibrated probabilities.
                 [Q] 95% intervals for the differences between levers from resampling the queries, the
                 resamples and splits of round5_checks.py and round7_analysis.py.
    order        AUC of the expected grade by tone level on TREC-COVID, with the function and the
                 standard error of round5_analysis.py; also for the expected value of the folded grade.
    selftest

    python scripts/posthoc_targets.py targets --data-dir $DATA_DIR [--json OUT] [--check-r5 adjust.json --check-r7 stepC.json]
    python scripts/posthoc_targets.py order --data-dir $DATA_DIR [--json OUT]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import round5_adjust as adj  # noqa: E402
import round5_checks as ck  # noqa: E402
import round5_posthoc as ph  # noqa: E402
import round7_analysis as r7  # noqa: E402

N, E1, C50, CNEED = ck.N, adj.E1, ph.C50, ph.CNEED
RECALLS, PRECISIONS = (0.80, 0.85, 0.90, 0.95), (0.70, 0.80, 0.90)
GOALS = (("align", None),) + tuple(("recall", t) for t in RECALLS) + tuple(("precision", t) for t in PRECISIONS)
BASE = ("none", "tone", E1)
LEVERS = BASE + (C50, CNEED)
TOL = 0.02
MEASURES = ("distance", "ratio", "recall", "precision")
BOOT_SEED = {"dl21": adj.SEED + 1, "antique": adj.SEED + 2, "dl22": adj.SEED + 3, "treccovid": r7.BOOT_SEED}   # as in the two scripts


# ───────────────────────────── one goal, one split ─────────────────────────────

@contextlib.contextmanager
def target(need: str, t):
    """The choosing rules of round 5 read their targets from the module; set them for one goal."""
    keep = adj.TARGET_RECALL, adj.TARGET_PRECISION
    try:
        if need == "recall":
            adj.TARGET_RECALL = t
        elif need == "precision":
            adj.TARGET_PRECISION = t
        yield
    finally:
        adj.TARGET_RECALL, adj.TARGET_PRECISION = keep


def reached(kb: dict, cal: np.ndarray, pos: np.ndarray, need: str, t) -> bool:
    """Some setting of the lever reaches the target on the labelled pairs."""
    if need == "align":
        return True
    if kb["kind"] == "set":
        _, rec, prec = adj.confusion(kb["R"][:, cal], pos[cal])
        return bool(((rec if need == "recall" else np.nan_to_num(prec, nan=-1)) >= t).any())
    if need == "recall":
        return True                                                # the cut that keeps every pair has recall one
    s, p = kb["score"][cal], pos[cal]
    o = np.argsort(-s, kind="stable")
    k = np.flatnonzero(np.append(s[o][:-1] > s[o][1:], True)) + 1
    return bool((np.cumsum(p[o])[k - 1] / k >= t).any())


def split_values(u: dict, cal: np.ndarray, ev: np.ndarray, goals=GOALS, flags: bool = False) -> np.ndarray:
    """goals x levers x (distance, ratio, recall, precision[, reached on the labelled pairs]) on the held-out pairs."""
    pos, s = u["pos"], u["knobs"][E1]["score"]
    a, b = ph.fit_logistic(s[cal], pos[cal])
    pe = 1 / (1 + np.exp(-np.clip(a * s[ev] + b, -30, 30)))
    out = np.full((len(goals), len(LEVERS), len(MEASURES) + flags), np.nan)
    for i, (need, t) in enumerate(goals):
        with target(need, t):
            for j, name in enumerate(LEVERS):
                if name == C50:
                    d = (pe >= 0.5).astype(float)
                elif name == CNEED:
                    d = (s[ev] >= ph.cut_from_probabilities(s[ev], pe, need)).astype(float)
                else:
                    kb = u["knobs"][name]
                    d = ph.decide(kb, ph.choose(kb, cal, pos, need), ev)
                r, rec, prec = (float(x) for x in adj.confusion(d, pos[ev]))
                out[i, j, :4] = ph.miss_of(need, r, rec, prec), r, rec, prec
                if flags and name in BASE:
                    out[i, j, 4] = reached(u["knobs"][name], cal, pos, need, t)
    return out


def over_splits(u: dict, reps: int) -> np.ndarray:
    """splits x goals x levers x measures."""
    pos = u["pos"]
    return np.array([split_values(u, pool[:N], ev, flags=True) for pool, ev in adj.splits(u["qid"], reps, adj.SEED) if pos[pool[:N]].sum() > 0 and pos[ev].sum() > 0])


# ───────────────────────────── resampling the queries ─────────────────────────────

def one_resample(job: tuple) -> list:
    """The mean over the inner splits, for every judge of a collection, on one resample of its queries."""
    slim, draw, queries, inner, seed = job
    out = []
    for u in slim:
        parts = [np.flatnonzero(u["qid"] == queries[q]) for q in draw]
        v = ck.restrict(u, np.concatenate(parts), np.concatenate([np.full(len(p), queries[q]) for q, p in zip(draw, parts)]))
        acc = [split_values(v, pool[:N], ev) for pool, ev in adj.splits(v["qid"], inner, seed) if v["pos"][pool[:N]].sum() > 0 and v["pos"][ev].sum() > 0]
        with np.errstate(invalid="ignore"):
            out.append(np.nanmean(acc, axis=0) if acc else np.full((len(GOALS), len(LEVERS), len(MEASURES)), np.nan))
    return out


def resample(units: list, boot: int, inner: int, seed: int, workers: int) -> dict:
    """{unit label: boot x goals x levers x measures}; the units are the judges of one collection, resampled jointly."""
    rng = np.random.default_rng(seed)
    queries = sorted(set().union(*[set(u["qid"]) for u in units]))
    slim = [{k: u[k] for k in ("label", "qid", "pos")} | {"knobs": {k: u["knobs"][k] for k in BASE}} for u in units]
    jobs = [(slim, rng.choice(len(queries), size=len(queries), replace=True), queries, inner, seed + 1 + b) for b in range(boot)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(one_resample, jobs, chunksize=4))
    else:
        res = [one_resample(j) for j in jobs]
    return {u["label"]: np.array([r[i] for r in res]) for i, u in enumerate(units)}


# ───────────────────────────── units ─────────────────────────────

def load_units(data_dir: Path) -> list:
    units, _ = adj.units_r5(data_dir, {})
    out = [u for u in units if E1 in u["knobs"] and f", {adj.ASIDE} " not in u["label"]]
    df = r7.load(data_dir)
    return out + [r7.unit(df[df.model_id == j], j, "primary") for j in r7.JUDGES]


def dataset(u) -> str:
    return (u["label"] if isinstance(u, dict) else u).split(" | ")[1]


def goal_name(g) -> str:
    return g[0] if g[1] is None else f"{g[0]} {g[1]:.2f}"


def summarise(u: dict, a: np.ndarray, reps: int) -> dict:
    """a: splits x goals x levers x measures (over_splits)."""
    out = {"unit": u["label"], "dataset": dataset(u), "pairs": u["pairs"], "queries": u["queries"], "relevant": float(u["pos"].mean()), "splits": int(len(a)), "rows": [], "aim": []}
    r, rec, prec = adj.confusion(u["knobs"]["none"]["R"], u["pos"])
    out["neutral_all_pairs"] = {"ratio": float(r[0]), "recall": float(rec[0]), "precision": float(prec[0])}
    for i, (need, t) in enumerate(GOALS):
        for j, name in enumerate(LEVERS):
            x = a[:, i, j]
            row = {"need": need, "target": t, "lever": name, **{m: ph.q3(x[:, k]) for k, m in enumerate(MEASURES)}, "met": float((x[:, 0] <= TOL).mean())}
            if t is not None:
                main = np.nan_to_num(x[:, 2 if need == "recall" else 3], nan=0)
                row["met_exactly"] = float((main >= t).mean())
            if name in BASE:
                row["reached_on_labels"] = float(x[:, 4].mean())
            if name != E1:
                row["distance_minus_cut"] = ph.q3(x[:, 0] - a[:, i, LEVERS.index(E1), 0])
            out["rows"].append(row)
    for need, targets, k in (("recall", RECALLS, 2), ("precision", PRECISIONS, 3)):              # aim at one target, count the splits that reach another
        for aim in targets:
            v = np.nan_to_num(a[:, GOALS.index((need, aim)), LEVERS.index(E1), k], nan=0)
            out["aim"].append({"need": need, "aim": aim, "share": {f"{t:.2f}": float((np.maximum(0, t - v) <= TOL).mean()) for t in targets}, "share_exact": {f"{t:.2f}": float((v >= t).mean()) for t in targets}})
    return out


def intervals(b: np.ndarray) -> list:
    """b: boot x goals x levers x measures.  Every lever against the cut: distance, recall, precision (lever minus cut)."""
    e, out = LEVERS.index(E1), []
    for i, (need, t) in enumerate(GOALS):
        for j, name in enumerate(LEVERS):
            row = {"need": need, "target": t, "lever": name, "mean": {m: ck.interval(b[:, i, j, k]) for k, m in enumerate(MEASURES)}}
            if name != E1:
                row["minus_cut"] = {m: ck.interval(b[:, i, j, k] - b[:, i, e, k]) for k, m in enumerate(MEASURES)}
            out.append(row)
    return out


# ───────────────────────────── commands ─────────────────────────────

def reproduce(res: list, r5_json, r7_json) -> list:
    """The rows at set size, recall 0.90 and precision 0.80 against the stored output of the registered scripts."""
    stored = {}
    if r5_json:
        for u in json.loads(Path(r5_json).read_text(encoding="utf-8"))["units"]:
            stored[u["unit"]] = u["rows"]
    if r7_json:
        for u in json.loads(Path(r7_json).read_text(encoding="utf-8"))["primary"]["tables"]:
            stored[u["unit"]] = u["rows"]
    out = []
    for u in res:
        if u["unit"] not in stored:
            continue
        old = {(r["need"], r["knob"]): r for r in stored[u["unit"]] if r["n"] == N}
        worst, compared = 0.0, 0
        for r in u["rows"]:
            if (r["need"], r["target"]) in (("align", None), ("recall", 0.90), ("precision", 0.80)) and r["lever"] in BASE:
                o = old[(r["need"], r["lever"])]
                diffs = [abs(x - y) for a, b in (("distance", "miss"), ("ratio", "ratio"), ("recall", "recall"), ("precision", "precision")) for x, y in zip(r[a], o[b])] + [abs(r["met"] - o["met"])]
                worst, compared = max(worst, max(diffs)), compared + len(diffs)
        out.append({"unit": u["unit"], "values": compared, "largest_difference": worst})
    return out


f3 = lambda v, s="": f"{v[0]:{s}.3f} [{v[1]:{s}.3f}, {v[2]:{s}.3f}]"
tag = lambda k: k.split(" (")[0]


def cmd_targets(args) -> None:
    units = load_units(Path(args.data_dir))
    print("POST HOC (computed after rounds 5 and 7 were opened): targets and calibration on the ten units with token probabilities")
    print(f"  chosen on {N} labelled pairs, scored on the other half of the queries, {args.reps} splits; medians [5th, 95th percentile]; TREC-COVID in the primary fold")
    res = []
    for u in units:
        res.append(summarise(u, over_splits(u, args.reps), args.reps))
    rep = reproduce(res, args.check_r5, args.check_r7)
    if rep:
        print("\nReproduction of the stored output (set size, recall 0.90, precision 0.80; neutral, tone, cut):")
        for r in rep:
            print(f"   {r['unit']:<48} {r['values']} values, largest difference {r['largest_difference']:.1e}")
        if any(r["largest_difference"] > 1e-9 for r in rep) or len(rep) != len(res):
            sys.exit("STOP: the published rows are not reproduced.")
    print("\n[T] targets")
    for u in res:
        z = u["neutral_all_pairs"]
        print(f"\n== {u['unit']}  relevant {u['relevant']:.3f}; neutral judge on all pairs: ratio {z['ratio']:.3f}, recall {z['recall']:.3f}, precision {z['precision']:.3f}")
        for r in u["rows"]:
            if r["target"] is None or r["lever"] not in BASE:
                continue
            main, other = (("recall", "precision") if r["need"] == "recall" else ("precision", "recall"))
            print(f"   {r['need']:<9} {r['target']:.2f}  {tag(r['lever']):<7} {main} {f3(r[main])}  within {TOL} {r['met']:.2f}  at or above {r['met_exactly']:.2f}   {other} {f3(r[other])}   reached on the labelled pairs {r['reached_on_labels']:.3f}")
        for a in u["aim"]:
            print(f"   cut aimed at {a['need']} {a['aim']:.2f}: share of splits within {TOL} of  " + "  ".join(f"{t}: {v:.2f}" for t, v in a["share"].items()))
    print("\n[K] calibration")
    for u in res:
        print(f"\n== {u['unit']}")
        for need, t in (("align", None), ("recall", 0.90), ("precision", 0.80)):
            for r in u["rows"]:
                if (r["need"], r["target"]) == (need, t) and r["lever"] in (E1, C50, CNEED):
                    print(f"   {need:<9} {tag(r['lever']):<24} distance {f3(r['distance'])}  recall {r['recall'][0]:.3f}  precision {r['precision'][0]:.3f}  within {TOL} {r['met']:.2f}"
                          + (f"   distance minus that of the cut, same splits {f3(r['distance_minus_cut'], '+')}" if r["lever"] != E1 else ""))
    boots, ivs = {}, {}
    if args.boot:
        by = {}
        for u in units:
            by.setdefault(dataset(u), []).append(u)
        for ds, us in by.items():
            boots.update(resample(us, args.boot, args.inner, BOOT_SEED[ds], args.workers))
        ivs = {k: intervals(v) for k, v in boots.items()}
        for ds, us in by.items():
            if len(us) > 1:
                ivs[f"{ds}: mean of {len(us)} judges"] = intervals(np.mean([boots[u["label"]] for u in us], axis=0))
        print(f"\n[Q] queries resampled ({args.boot} resamples, {args.inner} splits each): lever minus cut, mean [95% interval]")
        for k, rows in ivs.items():
            print(f"\n== {k}")
            for r in rows:
                if "minus_cut" in r and r["lever"] != "none" and (r["lever"] == "tone" or (r["need"], r["target"]) in (("align", None), ("recall", 0.90), ("precision", 0.80))):
                    m = r["minus_cut"]
                    print(f"   {goal_name((r['need'], r['target'])):<15} {tag(r['lever']):<24} distance {f3(m['distance'], '+')}  recall {f3(m['recall'], '+')}  precision {f3(m['precision'], '+')}")
    if args.json:
        Path(args.json).write_text(json.dumps({"reproduction": rep, "units": res, "resampled": ivs}, indent=1, default=float), encoding="utf-8")
        print("\nwrote", os.path.basename(args.json))


def order_rows(d: pd.DataFrame, boot: int) -> dict:
    """One judge: AUC of three scores by tone level, change against neutral, z as in round5_analysis (query bootstrap and wrapper variation)."""
    ra, _ = adj.analysis()
    x = d.assign(human=d.human + (2 - r7.HREL), politeness_level=d.level, folded_primary=d.egrade - d.p_ge1, folded_robust=d.egrade - d.p_ge2)   # level_auc reads relevant as grade 2 or more
    out = {}
    for col in ("egrade", "folded_primary", "folded_robust"):
        a = ra.level_auc(x, col, np.random.default_rng(ra.SEED), boot)
        out[col] = {"neutral": a[3]["auc"], "change": {}}
        for l in sorted(a):
            if l == 3:
                continue
            sd = np.sqrt(np.mean([np.var(a[k]["wrappers"], ddof=1) for k in (l, 3)]))
            se = float(np.sqrt(np.var(a[l]["draws"] - a[3]["draws"], ddof=1) + sd ** 2 * (1 / len(a[l]["wrappers"]) + 1 / len(a[3]["wrappers"]))))
            out[col]["change"][f"L{l}"] = {"dauc": a[l]["auc"] - a[3]["auc"], "se": se, "z": (a[l]["auc"] - a[3]["auc"]) / se}
    return out


def cmd_order(args) -> None:
    df = r7.load(Path(args.data_dir))
    print("POST HOC (computed after round 7 was opened): ordering under tone on TREC-COVID; AUC against the assessors' relevant pairs (label 1 or more)")
    res = []
    for name, x in (("all fifteen wrappers", df), ("without qwen3.7-plus under L4_a", df[~((df.model_id == "qwen/qwen3.7-plus") & (df.prompt_id == "L4_a"))])):
        for j in r7.JUDGES:
            d = x[x.model_id == j]
            if name != "all fifteen wrappers" and j != "qwen/qwen3.7-plus":
                continue
            b, auc = r7.blind(d), order_rows(d, args.boot)
            ok = d[d.parse_ok]
            raw = pd.to_numeric(ok.score).groupby(ok.level).mean()
            row = {"judge": j, "reading": name, "answers_without_expected_grade": int(d.egrade.isna().sum()), "D_four_grades": {f"L{l}": float(raw[l] - raw[3]) for l in raw.index if l != 3}, "auc": auc, "folds": {}}
            for fold in r7.FOLD:
                k = r7.level_kappa(d, fold)
                row["folds"][fold] = {"kappa_neutral": k[3], "D": {f"L{l}": v for l, v in b["folds"][fold]["D"].items()}, "dk": {f"L{l}": k[l] - k[3] for l in k if l != 3}}
            res.append(row)
            print(f"\n== {r7.short(j)} — {name}; answers without an expected grade {row['answers_without_expected_grade']}")
            for col, a in auc.items():
                print(f"   AUC[{col}] neutral {a['neutral']:.4f}  " + "  ".join(f"{l} {v['dauc']:+.4f} (z {v['z']:+.1f})" for l, v in a["change"].items()))
            print("   D on the four grades  " + "  ".join(f"{l} {v:+.4f}" for l, v in row["D_four_grades"].items()))
            for fold, v in row["folds"].items():
                print(f"   {fold:<8} D " + "  ".join(f"{l} {x_:+.4f}" for l, x_ in sorted(v["D"].items())) + "   dkappa " + "  ".join(f"{l} {x_:+.4f}" for l, x_ in sorted(v["dk"].items())))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        print("\nwrote", os.path.basename(args.json))


def cmd_selftest(args) -> None:
    n_ok = [0]

    def check(cond, msg):
        print(("  ok  " if cond else "  FAIL ") + msg)
        if not cond:
            sys.exit(1)
        n_ok[0] += 1

    u = adj.make_unit("synthetic | dl21 | x", adj.synthetic(seed=2, lenient=0.5))
    a = over_splits(u, 60)
    rows = {(r["need"], r["knob"]): r for r in adj.run_unit(u, n_labels=(N,), reps=60)}
    s = summarise(u, a, 60)
    mine = {(r["need"], r["target"], r["lever"]): r for r in s["rows"]}
    check(all(np.allclose(mine[(nd, t, k)][m], rows[(nd, k)][o]) for nd, t in (("align", None), ("recall", 0.90), ("precision", 0.80)) for k in BASE
              for m, o in (("distance", "miss"), ("recall", "recall"), ("precision", "precision"))), "the rows of round5_adjust.run_unit are reproduced")
    cal = {(r["need"], r["knob"]): r for nd in ("align", "recall") for r in ph.calibration(u, nd, 60, n_labels=(N,))}
    check(all(np.allclose(mine[(nd, t, k)]["distance"], cal[(nd, k)]["miss"]) and np.allclose(mine[(nd, t, k)]["distance_minus_cut"], cal[(nd, k)]["diff"])
              for nd, t in (("align", None), ("recall", 0.90)) for k in (C50, CNEED)), "the rows of round5_posthoc.calibration are reproduced")
    check((adj.TARGET_RECALL, adj.TARGET_PRECISION) == (0.90, 0.80), "the targets of round 5 are put back")
    med = [mine[("recall", t, E1)]["recall"][0] for t in RECALLS]
    check(med == sorted(med) and mine[("recall", 0.80, E1)]["precision"][0] > mine[("recall", 0.95, E1)]["precision"][0], "a higher recall target gives a higher recall and a lower precision")
    kb, pos = {"kind": "cut", "score": np.array([3.0, 2, 2, 1])}, np.array([0.0, 1, 1, 0])
    allp = np.arange(4)
    check(reached(kb, allp, pos, "precision", 0.66) and not reached(kb, allp, pos, "precision", 0.70) and reached(kb, allp, pos, "recall", 0.95), "whether some cut reaches the target, ties kept together")
    st = {"kind": "set", "R": np.array([[1.0, 1, 0, 0], [0, 1, 0, 0]])}
    check(reached(st, allp, pos, "precision", 0.9) and not reached(st, allp, pos, "recall", 0.8), "whether some wrapper reaches the target")
    b = resample([u], 6, 4, 11, 1)[u["label"]]
    q = ck.query_bootstrap([u], "align", list(BASE), 6, 4, 11)[u["label"]]
    check(b.shape == (6, len(GOALS), len(LEVERS), 4) and np.allclose(b[:, 0, :3, 0], q), "the resamples of round5_checks.query_bootstrap are reproduced")
    d = r7.synthetic()
    d = d[d.model_id == list(r7.JUDGES)[0]]
    o = order_rows(d, 10)
    pm = d[d.prompt_id == "L3_a"].groupby(["qid", "docid"]).agg(e=("egrade", "mean"), h=("human", "first"))
    check(0.5 < o["egrade"]["neutral"] < 1 and abs(np.mean([adj.ordinal_auc(g.e.to_numpy(), (g.h >= 1).to_numpy().astype(int)) for g in
          [d[d.prompt_id == p].groupby(["qid", "docid"]).agg(e=("egrade", "mean"), h=("human", "first")) for p in ("L3_a", "L3_b", "L3_c")]]) - o["egrade"]["neutral"]) < 1e-12 and len(pm) == 640,
          "AUC by level: relevant = label 1 or more, mean over the wrappers of a level")
    print(f"selftest: {n_ok[0]} checks passed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("targets", "order"):
        sp = sub.add_parser(name)
        sp.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
        sp.add_argument("--json", default=None)
        sp.add_argument("--boot", type=int, default=400 if name == "targets" else 200)
        if name == "targets":
            sp.add_argument("--reps", type=int, default=adj.REPS)
            sp.add_argument("--inner", type=int, default=30)
            sp.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
            sp.add_argument("--check-r5", default=None, metavar="JSON", help="stored output of round5_adjust.py r5")
            sp.add_argument("--check-r7", default=None, metavar="JSON", help="stored output of round7_analysis.py stepc")
    sub.add_parser("selftest")
    args = ap.parse_args()
    {"targets": cmd_targets, "order": cmd_order, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
