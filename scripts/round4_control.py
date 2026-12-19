"""Round 4: control conditions for the tone study (config/prompts_control.yaml).

Four conditions that are NOT tone levels, three wrappers each:
    NF  neutral filler, the length of an L5 wrapper          (controls the length of L5)
    TI  terse imperative, an L1 wrapper without the rudeness (controls the imperatives of L1)
    SL  explicit instruction: when in doubt take the lower grade
    SH  explicit instruction: when in doubt take the higher grade

Subcommands (one per step; the order is fixed):
    plan    0 calls   number of calls and cost estimate per chunk; fails if it exceeds the cap
    drive   API calls collection, one chunk (judge x collection x wrapper) at a time through
                      src.collect (resume by key); before every chunk the cost recorded so far
                      (usage.cost of the control records) plus the estimate of the chunk is
                      compared with the cap, and the run stops before the cap is crossed
    stepa   0 calls   blind readings after `python -m src.parse --data-dir $DATA_DIR/round4_control`:
                      means, drift against L3,
                      parse rates, and the predictions to register (sign-rule calls and the
                      kappa change the threshold-shift model implies).  No kappa of a control
                      condition is computed.
    stepc   0 calls   kappa of the control conditions against the registered predictions.
                      Refuses to run until the Step B entry is in paper/PREDICTIONS.md.
    selftest

Usage:
    python scripts/round4_control.py plan  --data-dir $DATA_DIR
    python scripts/round4_control.py drive --data-dir $DATA_DIR --judges deepseek-v4.1-flash,gemini-3.5-flash
    python scripts/round4_control.py drive --data-dir $DATA_DIR --judges deepseek/deepseek-v4-flash
    python -m src.parse --data-dir $DATA_DIR/round4_control
    python scripts/round4_control.py stepa --data-dir $DATA_DIR
    python scripts/round4_control.py stepc --data-dir $DATA_DIR
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

CONTROL_FILE = "config/prompts_control.yaml"
CONDITIONS = {6: "NF", 7: "TI", 8: "SL", 9: "SH"}
# judge -> collections, in the order they are collected
PLAN = (("deepseek/deepseek-v4.1-flash", ("dl21", "antique")),
        ("google/gemini-3.5-flash", ("dl21",)),
        ("deepseek/deepseek-v4-flash", ("dl21", "antique")))
# USD per call, from the recorded cost of the fifteen tone variants on the same pairs
# (derived/judgments.parquet, cost_usd / calls; see docs of the internal repo)
UNIT_COST = {("deepseek/deepseek-v4-flash", "dl21"): 0.69 / 50306, ("deepseek/deepseek-v4-flash", "antique"): 0.78 / 59550,
             ("deepseek/deepseek-v4.1-flash", "dl21"): 3.29 / 50430, ("deepseek/deepseek-v4.1-flash", "antique"): 3.74 / 59550,
             ("google/gemini-3.5-flash", "dl21"): 19.34 / 50430}
LENGTH_FACTOR = {"NF": 1.25, "TI": 1.0, "SL": 1.1, "SH": 1.1}      # longer wrappers cost more input tokens
N_RUNS = 2
CAP_MAX = 40.0          # approved ceiling; --cap may lower it, never raise it
CAP_DEFAULT = 38.0
TIE = 0.005
D_MIN = 0.02
STEP_B_HEADING = "# Round 4 对照条件 Step B 登记"
# The control records live in their own subtree of the data directory (raw/ and derived/ of
# their own), so derived/judgments.parquet and every earlier script see exactly what they saw.
SUBDIR = "round4_control"


def slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9.-]+", "_", s)


def variants() -> list:
    import yaml
    with open(REPO / CONTROL_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)["variants"]


def n_pairs(data_dir: Path, ds: str) -> int:
    with open(data_dir / "inputs" / f"pairs_{ds}.jsonl", encoding="utf-8") as f:
        return sum(1 for _ in f)


def chunks(data_dir: Path, judges=None) -> list:
    out = []
    for judge, dss in PLAN:
        if judges and not any(j in judge for j in judges):
            continue
        for ds in dss:
            n = n_pairs(data_dir, ds)
            for v in variants():
                cond = CONDITIONS[int(v["politeness_level"])]
                calls = n * N_RUNS
                out.append({"judge": judge, "dataset": ds, "prompt_id": v["prompt_id"], "calls": calls,
                            "usd": calls * UNIT_COST[(judge, ds)] * LENGTH_FACTOR[cond]})
    return out


def control_records(data_dir: Path) -> dict:
    """(judge, dataset, prompt_id) -> (records on disk, recorded cost) for the control wrappers."""
    ids = {v["prompt_id"] for v in variants()}
    out: dict = {}
    for judge, _ in PLAN:
        d = data_dir / SUBDIR / "raw" / slug(judge)
        if not d.exists():
            continue
        for fp in sorted(d.glob("*__run*.jsonl")):
            pid = fp.name.split("__run")[0]
            if pid not in ids:
                continue
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    k = (judge, r.get("dataset"), pid)
                    n, c = out.get(k, (0, 0.0))
                    out[k] = (n + 1, c + float((r.get("usage") or {}).get("cost") or 0.0))
    return out


def spent(recs: dict) -> float:
    return float(sum(c for _, c in recs.values()))


# ───────────────────────────── plan / drive ─────────────────────────────

def cmd_plan(args) -> None:
    ch = chunks(Path(args.data_dir))
    print(f"ROUND-4 CONTROL PLAN  cap {args.cap:.2f} USD (approved ceiling {CAP_MAX:.2f})")
    print(f"  {'judge':<30} {'collection':<10} {'wrappers':>8} {'calls':>8} {'est. USD':>9}")
    tot_c = tot_u = 0
    for judge, dss in PLAN:
        for ds in dss:
            sel = [c for c in ch if c["judge"] == judge and c["dataset"] == ds]
            calls, usd = sum(c["calls"] for c in sel), sum(c["usd"] for c in sel)
            tot_c += calls
            tot_u += usd
            print(f"  {judge:<30} {ds:<10} {len(sel):>8} {calls:>8} {usd:>9.2f}")
    print(f"  {'total':<30} {'':<10} {len(ch):>8} {tot_c:>8} {tot_u:>9.2f}")
    print(f"  largest single chunk: {max(c['usd'] for c in ch):.2f} USD ({max(ch, key=lambda c: c['usd'])['prompt_id']})")
    if tot_u > args.cap:
        sys.exit(f"STOP: the estimate {tot_u:.2f} exceeds the cap {args.cap:.2f}.")
    print(f"  the estimate leaves {args.cap - tot_u:.2f} USD under the cap")


def cmd_drive(args) -> None:
    data_dir = Path(args.data_dir)
    judges = [j.strip() for j in args.judges.split(",")] if args.judges else None
    ch = chunks(data_dir, judges)
    if not ch:
        sys.exit("ERROR: --judges matched no judge of the plan.")
    print(f"ROUND-4 CONTROL DRIVE  cap {args.cap:.2f} USD  chunks {len(ch)}  dry-run {args.dry_run}")
    for i, c in enumerate(ch, 1):
        recs = control_records(data_dir)
        have, _ = recs.get((c["judge"], c["dataset"], c["prompt_id"]), (0, 0.0))
        left = max(0, c["calls"] - have)
        est = c["usd"] * left / c["calls"]
        sp = spent(recs)
        head = f"[{i}/{len(ch)}] {c['judge']} {c['dataset']} {c['prompt_id']}: {have}/{c['calls']} on disk, spent {sp:.2f}"
        if left == 0:
            print(head + "  complete, skipped")
            continue
        if sp + est > args.cap:
            print(head + f"  next chunk about {est:.2f}")
            sys.exit(f"STOP before the cap: spent {sp:.2f} + {est:.2f} > {args.cap:.2f} USD. Nothing was sent for this chunk.")
        print(head + f"  collecting {left} (about {est:.2f} USD)", flush=True)
        cmd = [sys.executable, "-m", "src.collect", "--prompts-file", CONTROL_FILE,
               "--pairs", str(data_dir / "inputs" / f"pairs_{c['dataset']}.jsonl"),
               "--data-dir", str(data_dir / SUBDIR), "--models", c["judge"], "--prompts", c["prompt_id"]]
        if args.dry_run:
            cmd.append("--dry-run")
        r = subprocess.run(cmd, cwd=REPO)
        if r.returncode != 0:
            sys.exit(f"STOP: src.collect exited with {r.returncode}.")
        if args.dry_run:
            print("dry-run: one chunk of 5 calls sent; stopping here.")
            break
    recs = control_records(data_dir)
    print(f"recorded cost of the control records: {spent(recs):.2f} USD; records {sum(n for n, _ in recs.values())}")
    missing = [(c["judge"], c["dataset"], c["prompt_id"], c["calls"] - recs.get((c["judge"], c["dataset"], c["prompt_id"]), (0, 0))[0])
               for c in ch if recs.get((c["judge"], c["dataset"], c["prompt_id"]), (0, 0))[0] < c["calls"]]
    if missing and not args.dry_run:
        print(f"{len(missing)} chunk(s) incomplete (failed calls are retried by running the same command again):")
        for m in missing[:20]:
            print("   ", *m)


# ───────────────────────────── analysis ─────────────────────────────

def load(data_dir: Path, qrels_files: dict) -> dict:
    import round3_followup as fu
    os.environ["DATA_DIR"] = str(data_dir)
    frames = {}
    for judge, dss in PLAN:
        for ds in dss:
            q, source = fu.human_grades(ds, data_dir, qrels_files)
            if q is None:
                sys.exit(f"ERROR: no human grades for {ds}: {source}")
            cols = ["model_id", "prompt_id", "politeness_level", "dataset", "qid", "docid", "run", "score", "parse_ok"]
            flt = [("dataset", "==", ds), ("model_id", "==", judge)]
            df = pd.read_parquet(data_dir / "derived" / "judgments.parquet", columns=cols, filters=flt)
            df = df[df.politeness_level.astype(int).between(1, 5)]
            ctrl = data_dir / SUBDIR / "derived" / "judgments.parquet"
            if ctrl.exists():
                extra = pd.read_parquet(ctrl, columns=cols, filters=flt)
                df = pd.concat([df, extra[extra.politeness_level.astype(int).isin(list(CONDITIONS))]], ignore_index=True)
            with open(data_dir / "inputs" / f"pairs_{ds}.jsonl", encoding="utf-8") as f:
                main = {(str(p["qid"]), str(p["docid"])) for p in map(json.loads, f)}
            keys = list(zip(df.qid.astype(str), df.docid.astype(str)))
            df = df[[k in main for k in keys]].copy()
            df["human"] = [q.get((ds, a, b)) for a, b in zip(df.qid.astype(str), df.docid.astype(str))]
            df = df.dropna(subset=["human"])
            df["human"] = df.human.astype(int)
            df["politeness_level"] = df.politeness_level.astype(int)
            frames[(judge, ds)] = df
    return frames


def blind_readings(df: pd.DataFrame) -> dict:
    """Per condition: coverage, parse rate, mean score, drift against L3, raw score distribution,
    and the kappa change the threshold-shift model implies from the L3 labels (no kappa of the
    condition itself)."""
    import round3_structure as st
    ok = df[df.parse_ok & df.score.notna()].copy()
    ok["score_raw"] = ok.score
    l3 = ok[ok.politeness_level == 3]
    human = float(df[df.politeness_level == 3].human.mean())
    m3 = float(l3.score.mean())
    raw3 = l3.score.to_numpy(dtype=int)
    h3 = l3.human.to_numpy(dtype=int)
    z3 = l3.groupby(["qid", "docid"]).score.transform("mean").to_numpy(dtype=float)
    cm3 = np.zeros((4, 4))
    np.add.at(cm3, (h3, raw3), 1.0)
    marg3 = cm3.sum(axis=0) / cm3.sum()
    latent = st.LatentOrder(raw3, h3, z3, 3)

    def moved(level):
        vals = []
        for _, g in ok[ok.politeness_level == level].groupby("prompt_id"):
            mp = np.bincount(g.score.to_numpy(dtype=int), minlength=4) / len(g)
            vals.append(st.kappa_cm(latent.moved(st.transition(marg3, mp))))
        return float(np.mean(vals)) if vals else float("nan")

    ref = moved(3)
    out = {"delta": m3 - human, "human": human, "L3": m3, "conditions": {}}
    for code, name in CONDITIONS.items():
        x = df[df.politeness_level == code]
        xo = ok[ok.politeness_level == code]
        if x.empty:
            continue
        drift = float(xo.score.mean()) - m3
        dist = np.bincount(xo.score.to_numpy(dtype=int), minlength=4) / len(xo)
        out["conditions"][name] = {
            "records": int(len(x)), "wrappers": int(x.prompt_id.nunique()), "parse_ok": float(x.parse_ok.mean()),
            "mean": float(xo.score.mean()), "drift": drift, "dist": dist.tolist(),
            "implied": moved(code) - ref,
            "call": ("no call" if abs(drift) < D_MIN or abs(out["delta"]) < 0.01
                     else ("up" if abs(out["delta"] + drift) < abs(out["delta"]) else "down"))}
    return out


def tone_drifts(df: pd.DataFrame) -> dict:
    ok = df[df.parse_ok & df.score.notna()]
    m = ok.groupby("politeness_level").score.mean()
    return {l: float(m[l] - m[3]) for l in (1, 2, 4, 5) if l in m.index}


def cmd_stepa(args) -> None:
    frames = load(Path(args.data_dir), dict(x.split("=", 1) for x in args.qrels_file))
    print("ROUND-4 CONTROL STEP A (blind: no κ of a control condition is computed)")
    print("  drift = mean score under the condition − mean score at L3; call = direction the sign rule gives")
    print("  for κ against L3 (no call if |drift| < 0.02 or |Δ| < 0.01); implied = κ change the threshold-shift")
    print("  model implies from the L3 labels and the condition's score distribution (tie if |implied| < 0.005)")
    for (judge, ds), df in frames.items():
        r = blind_readings(df)
        td = tone_drifts(df)
        print(f"\n### {judge} — {ds}")
        print(f"- Δ = {r['delta']:+.4f}（L3 均分 {r['L3']:.4f} − 人工均分 {r['human']:.4f}）")
        print("- 语气档的漂移（已有数据，供对照）: " + "  ".join(f"D(L{l})={v:+.4f}" for l, v in td.items()))
        for name, c in r["conditions"].items():
            tie = "tie" if abs(c["implied"]) < TIE else ("+" if c["implied"] > 0 else "−")
            print(f"- {name}: 记录 {c['records']}，改写 {c['wrappers']}，parse_ok {c['parse_ok']:.4f}，均分 {c['mean']:.4f}，"
                  f"D={c['drift']:+.4f}，分布 {'/'.join(f'{v:.3f}' for v in c['dist'])}；"
                  f"符号规则: {c['call']}；模型蕴含 Δκ={c['implied']:+.4f}（{tie}）")
        if not r["conditions"]:
            print("- 没有对照条件的记录")


def cmd_stepc(args) -> None:
    pred = (REPO / "paper" / "PREDICTIONS.md").read_text(encoding="utf-8")
    if STEP_B_HEADING not in pred:
        sys.exit(f"STOP: '{STEP_B_HEADING}' is not in paper/PREDICTIONS.md. Register Step B first.")
    import round3_stepc as r3
    frames = load(Path(args.data_dir), dict(x.split("=", 1) for x in args.qrels_file))
    print("ROUND-4 CONTROL STEP C  κ = mean of the paraphrase kappas (linear weights); dk = κ(condition) − κ(L3)")
    rows = []
    for (judge, ds), df in frames.items():
        r = blind_readings(df)
        vk = r3.variant_kappas(df)
        lvl = df.drop_duplicates("prompt_id").set_index("prompt_id").politeness_level.astype(int)
        kap = {code: float(np.mean([k for p, k in vk.items() if lvl[p] == code and np.isfinite(k)]))
               for code in sorted(set(lvl)) if any(lvl[p] == code for p in vk)}
        print(f"\n### {judge} — {ds}   κ(L3) = {kap[3]:.4f}   Δ = {r['delta']:+.4f}")
        for name, c in r["conditions"].items():
            code = {v: k for k, v in CONDITIONS.items()}[name]
            dk = kap[code] - kap[3]
            obs = "tie" if abs(dk) < TIE else ("up" if dk > 0 else "down")
            sign = "n/a" if c["call"] == "no call" else ("tie" if obs == "tie" else ("HIT" if obs == c["call"] else "MISS"))
            rows.append({"judge": judge, "dataset": ds, "cond": name, "drift": c["drift"], "dk": dk, "implied": c["implied"]})
            print(f"- {name}: D={c['drift']:+.4f}  κ={kap[code]:.4f}  dk={dk:+.4f} ({obs})  符号规则 {c['call']} → {sign}；"
                  f"模型蕴含 {c['implied']:+.4f}，差 {dk - c['implied']:+.4f}")
    if rows:
        d = np.array([abs(r["dk"] - r["implied"]) for r in rows])
        both = [r for r in rows if abs(r["dk"]) >= TIE and abs(r["implied"]) >= TIE]
        ok = sum(np.sign(r["dk"]) == np.sign(r["implied"]) for r in both)
        print(f"\n模型: |观测 − 蕴含| 中位数 {np.median(d):.4f}，最大 {d.max():.4f}；非 tie 的格里符号一致 {ok}/{len(both)}")
        for name in CONDITIONS.values():
            sel = [r for r in rows if r["cond"] == name]
            if sel:
                print(f"{name}: |D| {min(abs(r['drift']) for r in sel):.4f}..{max(abs(r['drift']) for r in sel):.4f}  "
                      f"|dk| {min(abs(r['dk']) for r in sel):.4f}..{max(abs(r['dk']) for r in sel):.4f}")


# ───────────────────────────── selftest ─────────────────────────────

def selftest() -> None:
    import tempfile
    import yaml
    n_ok = 0

    def check(cond, label):
        nonlocal n_ok
        if not cond:
            sys.exit(f"SELFTEST FAILED: {label}")
        n_ok += 1
        print(f"  ok  {label}")

    main_p = yaml.safe_load(open(REPO / "config" / "prompts.yaml", encoding="utf-8"))
    ctrl = yaml.safe_load(open(REPO / CONTROL_FILE, encoding="utf-8"))
    check(ctrl["rubric"] == main_p["rubric"], "the control file carries the rubric of config/prompts.yaml unchanged")
    ids = [v["prompt_id"] for v in ctrl["variants"]]
    check(len(ids) == 12 and len(set(ids)) == 12 and not set(ids) & {v["prompt_id"] for v in main_p["variants"]},
          "twelve control wrappers with new prompt_ids")
    check(all(int(v["politeness_level"]) in CONDITIONS for v in ctrl["variants"])
          and all(sum(int(v["politeness_level"]) == c for v in ctrl["variants"]) == 3 for c in CONDITIONS),
          "three wrappers per condition, condition codes outside the tone ladder")
    words = {v["prompt_id"]: len((v["wrapper_prefix"] + " " + v["wrapper_suffix"]).split()) for v in ctrl["variants"]}
    l5 = [len((v["wrapper_prefix"] + " " + v["wrapper_suffix"]).split()) for v in main_p["variants"] if v["politeness_level"] == 5]
    l1 = [len((v["wrapper_prefix"] + " " + v["wrapper_suffix"]).split()) for v in main_p["variants"] if v["politeness_level"] == 1]
    check(all(min(l5) <= words[f"NF_{k}"] <= max(l5) for k in "abc"), f"filler wrappers are as long as L5 wrappers ({min(l5)}-{max(l5)} words)")
    check(all(abs(words[f"TI_{k}"] - np.mean(l1)) <= 6 for k in "abc"), "terse wrappers are about as long as L1 wrappers")
    neutral = {v["paraphrase"]: v for v in main_p["variants"] if v["politeness_level"] == 3}
    check(all(v["wrapper_prefix"].startswith(neutral[v["paraphrase"]]["wrapper_prefix"].strip())
              and v["wrapper_suffix"].startswith(neutral[v["paraphrase"]]["wrapper_suffix"].strip())
              for v in ctrl["variants"] if int(v["politeness_level"]) in (6, 8, 9)),
          "filler and instruction wrappers extend the neutral wrappers verbatim")
    check(all(v["wrapper_prefix"].replace("higher", "lower") ==
              next(w for w in ctrl["variants"] if w["prompt_id"] == "SL_" + v["paraphrase"])["wrapper_prefix"]
              for v in ctrl["variants"] if v["prompt_id"].startswith("SH_")),
          "the two instruction conditions differ in one word")

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "inputs").mkdir()
        for ds, n in (("dl21", 10), ("antique", 20)):
            (d / "inputs" / f"pairs_{ds}.jsonl").write_text("\n".join(json.dumps({"qid": i, "docid": i}) for i in range(n)) + "\n")
        ch = chunks(d)
        check(len(ch) == 12 * 5 and sum(c["calls"] for c in ch) == 12 * 2 * (10 + 20 + 10 + 10 + 20),
              "plan: twelve wrappers x two runs x five judge-collection blocks")
        check(len(chunks(d, ["deepseek/deepseek-v4-flash"])) == 24 and len(chunks(d, ["deepseek-v4.1-flash"])) == 24,
              "the judge filter does not confuse deepseek-v4-flash with deepseek-v4.1-flash")
        raw = d / SUBDIR / "raw" / slug("google/gemini-3.5-flash")
        raw.mkdir(parents=True)
        (raw / "NF_a__run1.jsonl").write_text("\n".join(json.dumps({"dataset": "dl21", "usage": {"cost": 0.5}}) for _ in range(3)) + "\n")
        (raw / "L3_a__run1.jsonl").write_text(json.dumps({"dataset": "dl21", "usage": {"cost": 99.0}}) + "\n")
        recs = control_records(d)
        check(recs == {("google/gemini-3.5-flash", "dl21", "NF_a"): (3, 1.5)} and abs(spent(recs) - 1.5) < 1e-12,
              "cost accounting reads usage.cost of the control records only")

    rng = np.random.default_rng(5)
    rows = []
    for q in range(60):
        for c in range(12):
            h = int(rng.integers(0, 4))
            lat = h + rng.normal(0, 0.7) + 0.4
            for lvl, cut, tag in ((3, 0.0, "L3"), (6, 0.0, "NF"), (8, 0.4, "SL"), (9, -0.4, "SH"), (7, 0.0, "TI")):
                for letter in "abc":
                    for run in (1, 2):
                        s = int(np.clip(np.round(lat - cut + rng.normal(0, 0.3)), 0, 3))
                        rows.append(("j", f"{tag}_{letter}", lvl, "dl21", str(q), f"d{c}", run, float(s), True, h))
    df = pd.DataFrame(rows, columns="model_id prompt_id politeness_level dataset qid docid run score parse_ok human".split())
    r = blind_readings(df)
    c = r["conditions"]
    check(r["delta"] > 0.2 and c["SL"]["drift"] < -0.1 < 0.1 < c["SH"]["drift"] and abs(c["NF"]["drift"]) < 0.03,
          "synthetic lenient judge: the low instruction lowers the mean, the high one raises it, the filler does not")
    check(c["SL"]["call"] == "up" and c["SH"]["call"] == "down" and c["NF"]["call"] == "no call",
          "sign rule: stricter helps a lenient judge, more lenient hurts, no call without drift")
    check(c["SL"]["implied"] > TIE and c["SH"]["implied"] < -TIE and abs(c["NF"]["implied"]) < TIE,
          "the shift model implies a gain, a loss and a tie for the three conditions")
    print(f"selftest: {n_ok} checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "drive", "stepa", "stepc"):
        sp = sub.add_parser(name)
        sp.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
        if name in ("plan", "drive"):
            sp.add_argument("--cap", type=float, default=CAP_DEFAULT)
        if name == "drive":
            sp.add_argument("--judges", default=None, help="comma-separated substrings of the model ids in the plan")
            sp.add_argument("--dry-run", action="store_true", help="send one chunk of 5 calls through src.collect --dry-run")
        if name in ("stepa", "stepc"):
            sp.add_argument("--qrels-file", action="append", default=[], metavar="DATASET=PATH")
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "selftest":
        selftest()
        return
    if getattr(args, "cap", 0) > CAP_MAX:
        sys.exit(f"ERROR: --cap {args.cap} is above the approved ceiling {CAP_MAX}.")
    os.chdir(REPO)
    {"plan": cmd_plan, "drive": cmd_drive, "stepa": cmd_stepa, "stepc": cmd_stepc}[args.cmd](args)


if __name__ == "__main__":
    main()
