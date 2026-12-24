#!/usr/bin/env python3
"""Round 7, the side-by-side reading without one wrapper of one judge.

Registered in paper/PREDICTIONS.md under "# Round 7 Step B 登记".  Under the wrapper L4_a,
qwen3.7-plus wrote an explanation before its grade in 219 of 4,000 answers and stopped at the
limit of 200 tokens, so those answers carry no grade.  The main reading keeps the wrapper
(round7_analysis.py, as it is: an answer without a grade is missing, and a pair with no graded
answer under some wrapper leaves the unit of that judge).  This file repeats the same commands
with the records of that judge under that wrapper left out, and changes nothing else.

    stepa     round7_analysis.py stepa without those records (blind)
    stepc     round7_analysis.py stepc without those records; it refuses until the same heading
    selftest

    python scripts/round7_robust.py stepa --data-dir $DATA_DIR
    python scripts/round7_robust.py stepc --data-dir $DATA_DIR [--json OUT] [--boot 400] [--inner 30]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import round5_adjust as adj  # noqa: E402
import round7_analysis as r7  # noqa: E402

JUDGE, WRAPPER = "qwen/qwen3.7-plus", "L4_a"


def without(df: pd.DataFrame) -> pd.DataFrame:
    return df[~((df.model_id == JUDGE) & (df.prompt_id == WRAPPER))].copy()


def run(cmd, args) -> None:
    """A command of round7_analysis on the records without that wrapper of that judge."""
    load = r7.load
    r7.load = lambda data_dir: without(load(data_dir))
    try:
        print(f"WITHOUT the records of {JUDGE} under {WRAPPER}; everything else as round7_analysis.py")
        cmd(args)
    finally:
        r7.load = load


def cmd_selftest(args) -> None:
    n_ok = [0]

    def check(cond, msg):
        print(("  ok  " if cond else "  FAIL ") + msg)
        if not cond:
            sys.exit(1)
        n_ok[0] += 1

    df = r7.synthetic()
    check(JUDGE in r7.JUDGES and WRAPPER in set(df.prompt_id), "the judge and the wrapper are among those of round 7")
    m = (df.model_id == JUDGE) & (df.prompt_id == WRAPPER)
    pairs = df[m].drop_duplicates(["qid", "docid"])[["qid", "docid"]].head(9)
    both = m & df.set_index(["qid", "docid"]).index.isin(pairs.head(5).set_index(["qid", "docid"]).index)
    one = m & (df.run == 1) & df.set_index(["qid", "docid"]).index.isin(pairs.tail(4).set_index(["qid", "docid"]).index)
    bad = df.copy()
    bad.loc[both | one, ["parse_ok", "score"]] = [False, None]
    bad.loc[both | one, ["egrade", "pmax", "p_ge1", "p_ge2"]] = np.nan
    w = without(bad)
    check(len(bad) - len(w) == int(m.sum()) and not ((w.model_id == JUDGE) & (w.prompt_id == WRAPPER)).any()
          and all(len(w[w.model_id == j]) == len(bad[bad.model_id == j]) for j in r7.JUDGES if j != JUDGE)
          and w[w.model_id == JUDGE].prompt_id.nunique() == 14 and bool(w.parse_ok.all()),
          "only the records of that judge under that wrapper leave; the other judges keep every record")
    u_main, u_side = r7.unit(bad[bad.model_id == JUDGE], JUDGE, "primary"), r7.unit(w[w.model_id == JUDGE], JUDGE, "primary")
    check(u_main["pairs"] == 640 - 5 and u_side["pairs"] == 640 and len(u_main["knobs"]["tone"]["ids"]) == 15 and len(u_side["knobs"]["tone"]["ids"]) == 14,
          "main reading: a pair with no graded answer under the wrapper leaves the unit; side reading: every pair, fourteen wrappers")
    other = next(j for j in r7.JUDGES if j != JUDGE)
    a, b = r7.unit(bad[bad.model_id == other], other, "robust"), r7.unit(w[w.model_id == other], other, "robust")
    check(a["pairs"] == b["pairs"] and np.array_equal(a["knobs"]["tone"]["R"], b["knobs"]["tone"]["R"]) and np.array_equal(a["knobs"][r7.E1]["score"], b["knobs"][r7.E1]["score"]),
          "the units of the other judges are the same in both readings")
    from sklearn.metrics import cohen_kappa_score
    k = r7.level_kappa(w[w.model_id == JUDGE], "primary")
    two = [cohen_kappa_score(x.human.astype(int), x.score.astype(int).map(lambda v: r7.FOLD["primary"][v]), weights="linear", labels=[0, 1, 2])
           for p, x in w[(w.model_id == JUDGE) & (w.level == 4)].groupby("prompt_id")]
    k_main = r7.level_kappa(bad[bad.model_id == JUDGE], "primary")
    check(len(two) == 2 and abs(k[4] - float(np.mean(two))) < 1e-12 and all(abs(k[l] - k_main[l]) < 1e-12 for l in (1, 2, 3, 5)),
          "kappa of level 4 is the mean over the two remaining wrappers; the other levels do not move")
    b_main, b_side = r7.blind(bad[bad.model_id == JUDGE]), r7.blind(w[w.model_id == JUDGE])
    check(all(abs(b_main["folds"][f]["mean"][l] - b_side["folds"][f]["mean"][l]) < 1e-12 for f in r7.FOLD for l in (1, 2, 3, 5))
          and b_main["folds"]["primary"]["ratio"] == b_side["folds"]["primary"]["ratio"], "blind readings: only the mean of level 4 can move")
    quoted = f'The command waits for "{r7.STEP_B_HEADING}".\n'
    check(not adj.registered(r7.STEP_B_HEADING, quoted) and adj.registered(r7.STEP_B_HEADING, quoted + r7.STEP_B_HEADING + " — x\n"), "stepc waits for the Step B heading of round 7 as a line of its own")
    print(f"selftest: {n_ok[0]} checks passed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stepa", "stepc"):
        sp = sub.add_parser(name)
        sp.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
        if name == "stepc":
            sp.add_argument("--reps", type=int, default=adj.REPS)
            sp.add_argument("--boot", type=int, default=400)
            sp.add_argument("--inner", type=int, default=30)
            sp.add_argument("--json", default=None)
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "selftest":
        cmd_selftest(args)
    else:
        run({"stepa": r7.cmd_stepa, "stepc": r7.cmd_stepc}[args.cmd], args)


if __name__ == "__main__":
    main()
