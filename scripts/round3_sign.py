"""Round-3 prediction P1: within a new corpus family, do all judges share the
sign of the operating-point offset?

P1 is registered BEFORE the round-3 collection, one call per family
(treccovid, product23).  This script adjudicates it.  It reads score
distributions and human grade MEANS only — the same quantities as
scripts/preflight_distributions.py — and computes no kappa and no
judge-vs-human agreement, so it belongs to Step A (blind).

    python scripts/round3_sign.py --dataset treccovid --data-dir $DATA_DIR
    python scripts/round3_sign.py --dataset product23 --data-dir $DATA_DIR
    python scripts/round3_sign.py --dataset product23 --data-dir $DATA_DIR --subset with_text
    python scripts/round3_sign.py --selftest

Flagship judges are restricted to inputs/pairs_<dataset>_flagship40.jsonl.
For treccovid the judge score is folded to the three-level human scale
(src/qrels.py JUDGE_FOLD): the ``primary`` fold is adjudicated, the
``robust`` fold is printed as a sensitivity reading.

``--subset`` (default ``all``): ``all`` adjudicates P1 on every pair and, when
the pairs file has title-only passages (product23), also prints the same rule
on the with-text subset (``title_only`` = false in inputs/pairs_<dataset>.jsonl)
as a sensitivity reading.  ``with_text`` prints only that reading.

Missing judges: before any reading, the L3 coverage of every judge is printed
(records collected / records in its design: its pairs x L3_a/b/c x its runs).
A judge below 95% is recorded as missing for the family: it is not counted in
N and its partial data enter no reading.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.qrels import JUDGE_FOLD, ROUND3, apply_judge_fold, load_qrels  # noqa: E402

JUDGES = (
    "deepseek/deepseek-v4-flash",
    "google/gemini-3.5-flash",
    "deepseek/deepseek-v4.1-flash",
    "google/gemini-3.8-flash",
    "anthropic/claude-opus-5",
    "openai/gpt-5.6-sol",
)
B = 10000
SEED = 20261129
LEGACY_MIN = 0.01          # |Δ| < 0.01 -> no sign (PREDICTIONS.md §2 note)
MIN_JUDGES = 4             # fewer judges with data -> P1 not adjudicated
L3_PROMPTS = ("L3_a", "L3_b", "L3_c")
MIN_COVERAGE = 0.95        # L3 coverage below this -> the judge is missing

RULE = """P1 adjudication rule (registered before collection; printed verbatim)
  Δ_j   = mean score of judge j at L3 (L3_a/b/c, all runs, parse_ok records)
          − mean human grade of the pairs judge j scored; flagships on the
          frozen 40% subsample; treccovid on the folded scale (primary fold).
          This is the Δ of PREDICTIONS.md §1 and of preflight_distributions.py.
  CI_j  = 95% percentile interval of Δ_j, bootstrap over queries,
          B = 10000, seed = 20261129.
  sign  : '+' if CI_j lies above 0, '−' if it lies below 0, else '0'
          (undetermined).
  HIT     : no '+' together with '−', and at most one judge is '0'
            (with N judges: at least N−1 share one sign, none has the other).
  MISS    : at least one '+' and at least one '−'.
  NO CALL : anything else (no opposite signs, two or more judges '0').
  Missing judge: a judge whose L3 coverage in the family is below 95%
  (records collected / records in its design: its pairs x L3_a/b/c x its
  runs; a parse failure is a collected record) is recorded as missing for
  that family and disclosed.  It is not counted in N and its partial data
  enter no reading.
  N < 4 judges with data: P1 is not adjudicated for that family.
  Sensitivity readings (reported, not adjudicated): the legacy point rule
  (sign of Δ_j, '0' when |Δ_j| < 0.01); for treccovid, the robust fold; for
  a family with title-only passages (product23), the same rule on the
  with-text subset (pairs with title_only = false).
  If a sensitivity reading gives a different verdict, the record is marked
  判定敏感.  If the readings agree on the verdict but the judges' shared sign
  differs between them, the record is marked 方向随读数而变; P1 registers no
  direction, so the verdict is unchanged."""

SUBSETS = ("all", "with_text")


def judge_delta(df: pd.DataFrame, b: int = B, seed: int = SEED) -> dict:
    """Δ and its query-bootstrap CI for one judge.

    ``df``: that judge's rows on one dataset with columns qid,
    politeness_level, score, parse_ok, human (rows without a human grade
    already dropped).  Mirrors preflight: the judge mean uses parse_ok L3
    rows, the human mean uses every matched row of the judge.
    """
    l3 = df[(df.politeness_level == 3) & df.parse_ok & df.score.notna()]
    codes, uniq = pd.factorize(df.qid)
    nq = len(uniq)
    code_of = dict(zip(uniq, range(nq)))
    l3_codes = l3.qid.map(code_of).to_numpy()
    s_sum = np.bincount(l3_codes, weights=l3.score.to_numpy(dtype=float), minlength=nq)
    s_cnt = np.bincount(l3_codes, minlength=nq).astype(float)
    h_sum = np.bincount(codes, weights=df.human.to_numpy(dtype=float), minlength=nq)
    h_cnt = np.bincount(codes, minlength=nq).astype(float)

    judge_mean = s_sum.sum() / s_cnt.sum()
    human_mean = h_sum.sum() / h_cnt.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nq, size=(b, nq))
    boot = (s_sum[idx].sum(axis=1) / s_cnt[idx].sum(axis=1)
            - h_sum[idx].sum(axis=1) / h_cnt[idx].sum(axis=1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"judge_mean": float(judge_mean), "human_mean": float(human_mean),
            "delta": float(judge_mean - human_mean), "lo": float(lo), "hi": float(hi),
            "n_queries": int(nq), "n_l3": int(s_cnt.sum()),
            "n_pairs": int(df[["qid", "docid"]].drop_duplicates().shape[0])}


def ci_sign(r: dict) -> str:
    return "+" if r["lo"] > 0 else "−" if r["hi"] < 0 else "0"


def legacy_sign(r: dict) -> str:
    if abs(r["delta"]) < LEGACY_MIN:
        return "0"
    return "+" if r["delta"] > 0 else "−"


def verdict(signs: list) -> str:
    if len(signs) < MIN_JUDGES:
        return "NOT ADJUDICATED"
    if "+" in signs and "−" in signs:
        return "MISS"
    if signs.count("0") <= 1:
        return "HIT"
    return "NO CALL"


def load_title_only(path) -> dict:
    """(qid, docid) -> title_only flag of a round-3 pairs file."""
    with open(path, encoding="utf-8") as f:
        return {(str(p["qid"]), str(p["docid"])): bool(p["title_only"])
                for p in map(json.loads, f)}


def keep_subset(df: pd.DataFrame, title_only: dict, subset: str) -> pd.DataFrame:
    """Rows of ``df`` in the named subset.  ``with_text`` keeps the pairs whose
    title_only flag is false; a pair that is not in the pairs file is dropped."""
    if subset == "all":
        return df
    if subset != "with_text":
        raise ValueError(f"unknown subset {subset!r}")
    keep = [title_only.get((str(q), str(d))) is False for q, d in zip(df.qid, df.docid)]
    return df[keep]


def shared_sign(signs: list):
    """'+' or '−' when that is the only determined sign among the judges, else None."""
    determined = {x for x in signs if x != "0"}
    return determined.pop() if len(determined) == 1 else None


def l3_coverage(df: pd.DataFrame, design_pairs: set, n_runs: int) -> dict:
    """L3 coverage of one judge on one family.

    ``df``: that judge's rows (any level) with columns prompt_id, qid, docid,
    run.  ``design_pairs``: the (qid, docid) string pairs the judge is meant
    to score.  A record counts once per (prompt_id, qid, docid, run), only
    for L3_a/b/c, a design pair and run <= n_runs; parse_ok is not looked at
    (a parse failure was collected).
    """
    expected = len(design_pairs) * len(L3_PROMPTS) * n_runs
    d = df[df.prompt_id.isin(L3_PROMPTS) & (df.run.astype(int) <= n_runs)]
    keys = {(p, str(q), str(c), int(r))
            for p, q, c, r in zip(d.prompt_id, d.qid, d.docid, d.run)
            if (str(q), str(c)) in design_pairs}
    cov = len(keys) / expected if expected else float("nan")
    # integer comparison: exactly 95% is not missing, whatever the rounding
    return {"collected": len(keys), "expected": expected, "coverage": cov,
            "missing": len(keys) * 100 < round(MIN_COVERAGE * 100) * expected or expected == 0}


def judge_design() -> dict:
    """model_id -> (is_flagship, n_runs) for the registered judges."""
    import yaml
    cfg = yaml.safe_load(open("config/models.yaml"))
    default = cfg["defaults"]["n_runs"]
    return {m["model_id"]: (m.get("tier") == "flagship", int(m.get("n_runs", default)))
            for m in cfg["models"] if m["model_id"] in JUDGES}


def run(args) -> None:
    ds = args.dataset
    data_dir = Path(args.data_dir or os.environ.get("DATA_DIR", "./data"))
    cols = ["model_id", "prompt_id", "politeness_level", "dataset", "qid",
            "docid", "run", "score", "parse_ok"]
    df = pd.read_parquet(data_dir / "derived" / "judgments.parquet", columns=cols)
    df = df[(df.dataset == ds) & df.model_id.isin(JUDGES)].copy()
    if df.empty:
        sys.exit(f"ERROR: no rows for {ds}.")

    with open(data_dir / "inputs" / f"pairs_{ds}_flagship40.jsonl") as f:
        frozen = {(str(p["qid"]), str(p["docid"])) for p in map(json.loads, f)}
    title_only = load_title_only(data_dir / "inputs" / f"pairs_{ds}.jsonl")
    n_title_only = sum(title_only.values())
    design = judge_design()
    flag = {j for j, (is_flagship, _) in design.items() if is_flagship}
    keep = [(m not in flag) or ((str(q), str(d)) in frozen)
            for m, q, d in zip(df.model_id, df.qid, df.docid)]
    df = df[keep]

    coverage = {j: l3_coverage(df[df.model_id == j], frozen if j in flag else set(title_only),
                               design[j][1]) for j in JUDGES}
    missing = [j for j in JUDGES if coverage[j]["missing"]]
    df = df[~df.model_id.isin(missing)]

    qrels = load_qrels([ds])
    df["human"] = [qrels.get((ds, str(q), str(d))) for q, d in zip(df.qid, df.docid)]
    n_unmatched = int(df.human.isna().sum())
    df = df.dropna(subset=["human"])

    if args.subset == "all":
        subsets = ["all"] + (["with_text"] if n_title_only else [])
    else:
        subsets = [args.subset]

    folds = list(JUDGE_FOLD[ds]) if ds in JUDGE_FOLD else [None]
    print("=" * 78)
    print(f"ROUND-3 P1  dataset={ds}  parquet={data_dir / 'derived' / 'judgments.parquet'}")
    print(RULE)
    print(f"rows without a human grade (dropped): {n_unmatched}")
    print(f"pairs file: {len(title_only)} pairs, {n_title_only} title-only, "
          f"{len(title_only) - n_title_only} with text")
    print(f"L3 coverage (records collected / records in the design; below "
          f"{MIN_COVERAGE:.0%} -> missing):")
    for j in JUDGES:
        c = coverage[j]
        print(f"  {j:<30} {c['collected']:>6} / {c['expected']:<6} {c['coverage']:>7.1%}  "
              + ("MISSING" if c["missing"] else "ok"))
    for j in missing:
        c = coverage[j]
        print(f"DISCLOSURE: {j} is MISSING for {ds} (L3 coverage {c['coverage']:.1%} < "
              f"{MIN_COVERAGE:.0%}; {c['collected']} of {c['expected']} records). "
              f"It is not counted in N and its partial data enter no reading.")
    print(f"judges counted (N): {len(JUDGES) - len(missing)} of {len(JUDGES)}")
    print("=" * 78)
    verdicts, shared = {}, {}
    for subset in subsets:
        dsub = keep_subset(df, title_only, subset)
        for fold in folds:
            d, m = apply_judge_fold(dsub, [ds], fold or "primary")
            label = "no fold (0-3)" if m is None else f"fold {fold} 0,1,2,3 -> {','.join(map(str, m))}"
            main = subset == "all" and fold in (None, "primary")
            role = "ADJUDICATED" if main else "sensitivity"
            where = "all pairs" if subset == "all" else "with-text subset (title_only = false)"
            print(f"\n[{role}] {where}; {label}")
            print(f"{'judge':<30} {'pairs':>6} {'q':>4} {'L3 mean':>8} {'human':>7} "
                  f"{'Δ':>8} {'95% CI':>20} {'sign':>5} {'legacy':>7}")
            signs, legacy = [], []
            for j in JUDGES:
                dj = d[d.model_id == j]
                if j in missing:
                    print(f"{j:<30} (missing: L3 coverage {coverage[j]['coverage']:.1%})")
                    continue
                if dj.empty:
                    print(f"{j:<30} (no data in this reading)")
                    continue
                r = judge_delta(dj)
                signs.append(ci_sign(r))
                legacy.append(legacy_sign(r))
                print(f"{j:<30} {r['n_pairs']:>6} {r['n_queries']:>4} {r['judge_mean']:>8.4f} "
                      f"{r['human_mean']:>7.4f} {r['delta']:>+8.4f} "
                      f"[{r['lo']:>+8.4f}, {r['hi']:>+8.4f}] {signs[-1]:>5} {legacy[-1]:>7}")
            v, vl = verdict(signs), verdict(legacy)
            verdicts[(subset, fold)] = (v, vl)
            shared[(subset, fold)] = shared_sign(signs)
            print(f"  signs (CI rule): {' '.join(signs)}  ->  {v}")
            print(f"  signs (legacy point rule, sensitivity): {' '.join(legacy)}  ->  {vl}")
    if args.subset == "all":
        main_v = verdicts[("all", folds[0])][0]
        others = {x for pair in verdicts.values() for x in pair} - {main_v}
        print(f"\nP1[{ds}] = {main_v}" + ("   判定敏感 (a sensitivity reading differs)" if others else "")
              + (f"   [missing: {', '.join(missing)}]" if missing else ""))
        if len({x for x in shared.values() if x}) > 1:
            print("方向随读数而变: shared sign (CI rule) by reading: "
                  + "; ".join(f"{sub}/{fold or 'no fold'} {x or 'none'}" for (sub, fold), x in shared.items()))
    else:
        v = verdicts[(args.subset, folds[0])][0]
        print(f"\nP1[{ds} | {args.subset}] = {v}   (sensitivity reading, not adjudicated; "
              f"run without --subset for the adjudicated verdict)")


def selftest() -> None:
    def check(cond, label):
        print(f"  [{'ok' if cond else 'FAIL'}] {label}")
        if not cond:
            sys.exit(f"SELFTEST FAILED: {label}")

    print("round3_sign selftest")
    check(verdict(["+"] * 6) == "HIT", "six '+' -> HIT")
    check(verdict(["−"] * 5 + ["0"]) == "HIT", "five '−' and one '0' -> HIT")
    check(verdict(["+"] * 4 + ["0", "0"]) == "NO CALL", "two undetermined -> NO CALL")
    check(verdict(["+"] * 5 + ["−"]) == "MISS", "one opposite sign -> MISS")
    check(verdict(["0"] * 6) == "NO CALL", "all undetermined -> NO CALL")
    check(verdict(["+", "+", "+"]) == "NOT ADJUDICATED", "three judges -> not adjudicated")
    check(verdict(["+", "+", "+", "0"]) == "HIT", "N=4: three share a sign, one '0' -> HIT")

    rng = np.random.default_rng(0)
    rows = []
    for q in range(40):
        for d_ in range(20):
            h = int(rng.integers(0, 4))
            for lvl in (1, 3, 5):
                for run_ in (1, 2):
                    s = min(3, h + (1 if lvl == 3 and d_ % 2 == 0 else 0))
                    rows.append((str(q), f"d{d_}", lvl, float(s), True, h))
    df = pd.DataFrame(rows, columns="qid docid politeness_level score parse_ok human".split())
    r = judge_delta(df, b=2000)
    l3 = df[df.politeness_level == 3]
    check(abs(r["delta"] - (l3.score.mean() - df.human.mean())) < 1e-12,
          "Δ = L3 judge mean − human mean over all matched rows (preflight definition)")
    check(r["lo"] < r["delta"] < r["hi"] and r["lo"] > 0 and ci_sign(r) == "+",
          "a lenient judge gets a CI above 0 and sign '+'")
    check(r["n_pairs"] == 800 and r["n_queries"] == 40 and r["n_l3"] == 1600, "counts")
    df2 = df.copy()
    df2.loc[df2.politeness_level == 3, "score"] = df2.human.astype(float)
    r2 = judge_delta(df2, b=2000)
    check(r2["delta"] == 0 and ci_sign(r2) == "0" and legacy_sign(r2) == "0",
          "an aligned judge is undetermined under both rules")
    df3 = df.copy()
    df3.loc[df3.index[:5], ["score", "parse_ok"]] = [np.nan, False]
    check(judge_delta(df3, b=200)["n_l3"] <= 1600, "parse failures leave the judge mean, not the human mean")
    check(judge_delta(df, b=500) == judge_delta(df, b=500), "bootstrap is seeded")
    check(shared_sign(["+", "+", "0"]) == "+" and shared_sign(["−"] * 6) == "−"
          and shared_sign(["+", "−", "+"]) is None and shared_sign(["0", "0"]) is None,
          "shared_sign: the single determined sign, or None")
    flags = {("0", "d0"): True, ("0", "d1"): False, ("1", "d0"): False}
    sub = keep_subset(df, flags, "with_text")
    check(set(zip(sub.qid, sub.docid)) == {("0", "d1"), ("1", "d0")},
          "with_text keeps only pairs flagged title_only = false (unlisted pairs dropped)")
    check(keep_subset(df, flags, "all") is df, "subset 'all' leaves the rows untouched")
    all_text = {(q, d): False for q, d in zip(df.qid, df.docid)}
    check(judge_delta(keep_subset(df, all_text, "with_text"), b=500) == judge_delta(df, b=500),
          "with no title-only pair the with-text reading equals the main reading")
    half = {(q, d): (int(d[1:]) % 2 == 1) for q, d in zip(df.qid, df.docid)}
    r_half = judge_delta(keep_subset(df, half, "with_text"), b=500)
    check(r_half["n_pairs"] == 400 and r_half["n_queries"] == 40 and r_half["delta"] > r["delta"],
          "the subset Δ is recomputed on the subset's own pairs and human mean")
    check(set(ROUND3) == {"treccovid", "product23"} and set(JUDGE_FOLD) == {"treccovid"},
          "round-3 datasets and folds are the registered ones")

    # L3 coverage and the missing-judge threshold
    pairs = {(str(q), f"d{d_}") for q in range(10) for d_ in range(10)}      # 100 pairs
    full = pd.DataFrame([(p, q, c, r) for p in ("L1_a",) + L3_PROMPTS for q, c in sorted(pairs)
                         for r in (1, 2)], columns="prompt_id qid docid run".split())
    c = l3_coverage(full, pairs, 2)
    check(c["expected"] == 600 and c["collected"] == 600 and c["coverage"] == 1.0 and not c["missing"],
          "coverage: 100 pairs x L3_a/b/c x 2 runs = 600 expected; other levels are not counted")
    l3_rows = full[full.prompt_id.isin(L3_PROMPTS)]
    other = full[~full.prompt_id.isin(L3_PROMPTS)]
    c95 = l3_coverage(pd.concat([other, l3_rows.iloc[:570]]), pairs, 2)
    check(c95["collected"] == 570 and c95["coverage"] == 0.95 and not c95["missing"],
          "coverage of exactly 95% is not missing (the rule is 'below 95%')")
    c94 = l3_coverage(pd.concat([other, l3_rows.iloc[:569]]), pairs, 2)
    check(c94["collected"] == 569 and c94["missing"], "569 of 600 (94.8%) -> missing")
    check(l3_coverage(pd.concat([l3_rows, l3_rows]), pairs, 2)["collected"] == 600,
          "a duplicated key is counted once")
    stray = pd.DataFrame([("L3_a", "99", "zz", 1), ("L3_a", "0", "d0", 3)],
                         columns="prompt_id qid docid run".split())
    check(l3_coverage(pd.concat([l3_rows.iloc[:300], stray]), pairs, 2)["collected"] == 300,
          "records outside the design (another pair, a run above n_runs) are not counted")
    check(l3_coverage(l3_rows[l3_rows.run == 1], pairs, 1)["coverage"] == 1.0
          and l3_coverage(l3_rows[l3_rows.run == 1], pairs, 2)["coverage"] == 0.5,
          "the design uses the judge's own number of runs (flagship 1, cheap 2)")
    check(l3_coverage(full.iloc[0:0], pairs, 2)["missing"]
          and l3_coverage(full.iloc[0:0], pairs, 2)["collected"] == 0,
          "a judge with no record is missing")
    six = ["+", "+", "+", "+", "+", "−"]
    check(verdict(six) == "MISS" and verdict(six[:5]) == "HIT",
          "a missing judge is not counted: N=6 with one opposite sign is MISS, the other five alone are HIT")
    check(verdict(["+", "+", "+", "+", "0"]) == "HIT" and verdict(["+", "+", "+", "0", "0"]) == "NO CALL",
          "N=5: at least four share a sign and none has the other -> HIT; two undetermined -> NO CALL")
    check(verdict(["+", "+", "+"]) == "NOT ADJUDICATED",
          "three missing judges leave N=3: not adjudicated")
    print("SELFTEST OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=ROUND3)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--subset", choices=SUBSETS, default="all",
                    help="all (default): adjudicated reading plus the with-text "
                         "sensitivity reading when the pairs file has title-only "
                         "passages; with_text: only the with-text reading")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.dataset:
        ap.error("--dataset is required")
    run(args)


if __name__ == "__main__":
    main()
