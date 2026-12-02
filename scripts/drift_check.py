"""Judge drift check before a later collection round (round 3).

Question: is each judge, called today with the same pinned provider and
parameters, still the judge that produced the September 2026 data?  The new
corpus families are compared with the old ones through the operating-point
offset Δ, so what must not have moved is the judge's score LEVEL at the
neutral tone (L3) on pairs it has already scored.

Design (fixed before any call)
------------------------------
  pairs     the frozen file inputs/pairs_dl21_flagship40.jsonl (622 DL21
            pairs; all six round-2 judges have September scores on it)
  variants  L3_a, L3_b, L3_c
  judges    the six round-2 judges (cheap: 2 runs, flagship: 1 run)
  calls     622 x 3 x (4 x 2 + 2 x 1) = 18,660

The re-collection MUST go to a separate data directory: the experiment key
(model_id, prompt_id, qid, docid, run) of every re-scored record already
exists in raw/, so resume would skip it, and a second copy inside raw/ would
be dropped by parse's dedupe or, worse, counted as a replicate.

    python -m src.collect --pairs $DATA_DIR/inputs/pairs_dl21_flagship40.jsonl \\
        --data-dir $DATA_DIR/drift_round3 --prompts L3 \\
        --models deepseek-v4-flash,gemini-3.5-flash,deepseek-v4.1-flash,gemini-3.8-flash,claude-opus-5,gpt-5.6-sol
    python scripts/drift_check.py compare --data-dir $DATA_DIR \\
        --drift-dir $DATA_DIR/drift_round3

No human label is read: this script compares a judge with its earlier self.
It computes no kappa and no agreement with qrels, so it is blind-safe.

Decision rule (printed verbatim with the result)
------------------------------------------------
  delta3 = mean(new L3 score) - mean(old L3 score), over the experiment keys
           scored (parse_ok) in both collections.
  CI     = 95% percentile interval, bootstrap over queries (B = 10000,
           seed 20261129).
  DRIFT       |delta3| >= 0.05 and the CI excludes 0
  LARGE DRIFT DRIFT and |delta3| >= 0.15   -> stop, do not collect, ask
  otherwise   no drift detected at this resolution (the CI is the resolution)
  Also stop and ask when a judge returns fewer than 95% of the expected
  records, when new parse_ok < 0.99, or when the provider string differs
  from September's.

A judge marked DRIFT stays in the round: its new-family rows are flagged and
every statement comparing its new offset with its September offset quotes
delta3.  Within-family statements (all judges scored in the same weeks) are
unaffected.

    python scripts/drift_check.py selftest
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATASET = "dl21"
PAIRS_FILE = "pairs_dl21_flagship40.jsonl"
PROMPTS = ("L3_a", "L3_b", "L3_c")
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
DRIFT_MIN = 0.05
LARGE_MIN = 0.15
MIN_COVERAGE = 0.95
MIN_PARSE_OK = 0.99
KEY = ["model_id", "prompt_id", "qid", "docid", "run"]

RULE = """Decision rule (fixed before any call):
  delta3 = mean(new L3) - mean(old L3) over keys parse_ok in both collections
  CI: 95%% percentile, bootstrap over queries, B=%d, seed=%d
  DRIFT       : |delta3| >= %.2f and CI excludes 0
  LARGE DRIFT : DRIFT and |delta3| >= %.2f  -> stop and ask before collecting
  STOP also if coverage < %.0f%%, new parse_ok < %.0f%%, or provider changed""" % (
    B, SEED, DRIFT_MIN, LARGE_MIN, MIN_COVERAGE * 100, MIN_PARSE_OK * 100)


def cluster_ci(diff: np.ndarray, qid: np.ndarray, b: int = B, seed: int = SEED):
    """Percentile 95% CI of mean(diff), resampling whole queries."""
    codes, _ = pd.factorize(qid)
    nq = codes.max() + 1
    sums = np.bincount(codes, weights=diff, minlength=nq)
    cnts = np.bincount(codes, minlength=nq).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nq, size=(b, nq))
    means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def run_agreement(df: pd.DataFrame) -> float:
    """Exact agreement between run 1 and run 2 of the same collection."""
    k = ["prompt_id", "qid", "docid"]
    a = df[(df.run == 1) & df.parse_ok].set_index(k).score
    b = df[(df.run == 2) & df.parse_ok].set_index(k).score
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    return float((j.a == j.b).mean()) if len(j) else float("nan")


def compare_one(old: pd.DataFrame, new: pd.DataFrame, n_expected: int) -> dict:
    """Drift statistics for one judge (old/new already filtered to the slice)."""
    m = old.merge(new, on=KEY, suffixes=("_old", "_new"))
    both = m[m.parse_ok_old & m.parse_ok_new]
    diff = (both.score_new - both.score_old).to_numpy(dtype=float)
    out = {
        "n_expected": n_expected,
        "n_new": len(new),
        "coverage": len(new) / n_expected if n_expected else float("nan"),
        "parse_ok_new": float(new.parse_ok.mean()) if len(new) else float("nan"),
        "parse_ok_old": float(old.parse_ok.mean()) if len(old) else float("nan"),
        "n_paired": len(both),
        "providers_old": sorted(set(old.provider.dropna())),
        "providers_new": sorted(set(new.provider.dropna())),
        "rep_old": run_agreement(old),
        "rep_new": run_agreement(new),
    }
    if len(both) == 0:
        out.update(mean_old=float("nan"), mean_new=float("nan"),
                   delta3=float("nan"), lo=float("nan"), hi=float("nan"),
                   exact=float("nan"), verdict="STOP (no paired records)")
        return out
    lo, hi = cluster_ci(diff, both.qid.to_numpy())
    delta3 = float(diff.mean())
    out.update(mean_old=float(both.score_old.mean()),
               mean_new=float(both.score_new.mean()),
               delta3=delta3, lo=lo, hi=hi,
               exact=float((diff == 0).mean()))
    stops = []
    if out["coverage"] < MIN_COVERAGE:
        stops.append("coverage")
    if out["parse_ok_new"] < MIN_PARSE_OK:
        stops.append("parse_ok")
    if out["providers_new"] != out["providers_old"]:
        stops.append("provider changed")
    drift = abs(delta3) >= DRIFT_MIN and (lo > 0 or hi < 0)
    if drift and abs(delta3) >= LARGE_MIN:
        stops.append("LARGE DRIFT")
    if stops:
        out["verdict"] = "STOP (" + ", ".join(stops) + ")"
    elif drift:
        out["verdict"] = "DRIFT"
    else:
        out["verdict"] = "no drift detected"
    return out


def expected_records(models_yaml: dict, n_pairs: int) -> dict:
    cfg = models_yaml["defaults"]
    return {m["model_id"]: n_pairs * len(PROMPTS) * m.get("n_runs", cfg["n_runs"])
            for m in models_yaml["models"] if m["model_id"] in JUDGES}


def compare(args) -> None:
    import json

    import yaml

    from src.parse import load_raw

    data_dir, drift_dir = Path(args.data_dir), Path(args.drift_dir)
    if drift_dir.resolve() == data_dir.resolve():
        sys.exit("ERROR: --drift-dir must not be the main data directory.")
    pairs = [json.loads(l) for l in open(data_dir / "inputs" / PAIRS_FILE)]
    slice_keys = {(str(p["qid"]), str(p["docid"])) for p in pairs}

    cols = KEY + ["dataset", "score", "parse_ok", "provider"]
    old = pd.read_parquet(data_dir / "derived" / "judgments.parquet", columns=cols)
    old = old[(old.dataset == DATASET) & old.model_id.isin(JUDGES)
              & old.prompt_id.isin(PROMPTS)]
    old = old[[k in slice_keys for k in zip(old.qid, old.docid)]]

    new = load_raw(drift_dir / "raw")
    if new.empty:
        sys.exit(f"ERROR: no records under {drift_dir / 'raw'}.")
    in_slice = np.array([k in slice_keys for k in zip(new.qid, new.docid)], dtype=bool)
    stray = new[(new.dataset != DATASET) | ~new.prompt_id.isin(PROMPTS)
                | ~new.model_id.isin(JUDGES) | ~in_slice]
    if len(stray):
        sys.exit(f"ERROR: {len(stray)} records in {drift_dir} are outside the "
                 f"registered drift design (dataset/prompt/judge/pair).")

    exp = expected_records(yaml.safe_load(open("config/models.yaml")), len(pairs))

    print("=" * 78)
    print(f"DRIFT CHECK  {DATASET}  {PAIRS_FILE} ({len(pairs)} pairs)  "
          f"variants {','.join(PROMPTS)}")
    print(RULE)
    print("=" * 78)
    rows = []
    for j in JUDGES:
        r = compare_one(old[old.model_id == j], new[new.model_id == j], exp[j])
        rows.append((j, r))
        print(f"\n{j}")
        print(f"  records new/expected: {r['n_new']}/{r['n_expected']} "
              f"({r['coverage']:.1%})   paired: {r['n_paired']}   "
              f"parse_ok old {r['parse_ok_old']:.4f} new {r['parse_ok_new']:.4f}")
        print(f"  provider old {r['providers_old']} new {r['providers_new']}")
        print(f"  L3 mean old {r['mean_old']:.4f} new {r['mean_new']:.4f}   "
              f"delta3 {r['delta3']:+.4f}  95% CI [{r['lo']:+.4f}, {r['hi']:+.4f}]")
        print(f"  exact agreement new vs old {r['exact']:.4f}   "
              f"run1-vs-run2 within old {r['rep_old']:.4f}, within new {r['rep_new']:.4f}")
        print(f"  VERDICT: {r['verdict']}")
    print("\nSummary: " + "; ".join(f"{j.split('/')[-1]} {r['verdict']}" for j, r in rows))
    if any(r["verdict"].startswith("STOP") for _, r in rows):
        print("At least one STOP: do not start the round-3 collection; report first.")


def selftest() -> None:
    def check(cond, label):
        print(f"  [{'ok' if cond else 'FAIL'}] {label}")
        if not cond:
            sys.exit(f"SELFTEST FAILED: {label}")

    print("drift_check selftest")
    rng = np.random.default_rng(1)
    qids = np.repeat(np.arange(50), 12).astype(str)

    def frames(shift_p, provider_new="P", drop=0):
        rows_old, rows_new = [], []
        for run in (1, 2):
            for p in PROMPTS:
                base = rng.integers(0, 4, size=len(qids))
                bump = (rng.random(len(qids)) < shift_p).astype(int)
                for i, q in enumerate(qids):
                    rows_old.append(("m", p, q, f"d{i}", run, float(base[i]), True, "P"))
                    rows_new.append(("m", p, q, f"d{i}", run,
                                     float(min(3, base[i] + bump[i])), True, provider_new))
        cols = KEY + ["score", "parse_ok", "provider"]
        old, new = pd.DataFrame(rows_old, columns=cols), pd.DataFrame(rows_new, columns=cols)
        if drop:
            new = new.iloc[:-drop]
        return old, new

    n_exp = len(qids) * len(PROMPTS) * 2
    r = compare_one(*frames(0.0), n_exp)
    check(r["delta3"] == 0 and r["exact"] == 1 and r["verdict"] == "no drift detected",
          "identical collections -> no drift, exact agreement 1")
    r = compare_one(*frames(0.12), n_exp)
    check(0.05 < r["delta3"] < 0.12 and r["lo"] > 0 and r["verdict"] == "DRIFT",
          "a 12% upward bump (delta3 about +0.09) -> DRIFT, CI above 0")
    r = compare_one(*frames(0.30), n_exp)
    check(r["delta3"] > 0.15 and r["verdict"] == "STOP (LARGE DRIFT)", "a 30% bump -> STOP (LARGE DRIFT)")
    r = compare_one(*frames(0.0, provider_new="Other"), n_exp)
    check(r["verdict"] == "STOP (provider changed)", "provider change -> STOP")
    r = compare_one(*frames(0.0, drop=400), n_exp)
    check(r["verdict"] == "STOP (coverage)", "missing records -> STOP")
    d = np.array([1.0] * 10 + [0.0] * 10)
    lo, hi = cluster_ci(d, np.array(["a"] * 10 + ["b"] * 10), b=2000)
    check(lo == 0.0 and hi == 1.0, "cluster bootstrap resamples whole queries")
    lo2, hi2 = cluster_ci(d, np.array(["a"] * 10 + ["b"] * 10), b=2000)
    check((lo, hi) == (lo2, hi2), "bootstrap is seeded")
    print("SELFTEST OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--data-dir", required=True)
    c.add_argument("--drift-dir", required=True)
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "selftest":
        selftest()
    else:
        compare(args)


if __name__ == "__main__":
    main()
