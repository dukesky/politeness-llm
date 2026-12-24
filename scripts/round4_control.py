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

One judge of the plan is served by another provider than in config/models.yaml (PROVIDER
below; registered in paper/PREDICTIONS.md before any call of that judge on the control
conditions).  For that judge the tone levels 1, 3 and 5 are collected again from the same
provider, into the same subtree, and every drift, every implied value and every kappa of that
judge is computed inside that provider; its earlier records are printed for comparison only.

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
# judge -> provider used in this round instead of the provider_order of config/models.yaml
# (passed to src.collect --provider; allow_fallbacks stays False; models.yaml is not changed)
PROVIDER = {"deepseek/deepseek-v4-flash": "SiliconFlow"}
# tone levels collected again from that provider, as the baseline of the same judge
BASELINE_LEVELS = (1, 3, 5)
MAIN_FILE = "config/prompts.yaml"
# USD per call.  Two judges: the recorded cost of the fifteen tone variants on the same pairs
# (derived/judgments.parquet, cost_usd / calls).  deepseek-v4-flash: the list price of the
# SiliconFlow endpoint (0.13 / 0.28 USD per million tokens in / out) on the recorded token
# counts of the L3 wrappers (190.5 and 182.6 tokens in, 7 out); a cache discount would lower it.
UNIT_COST = {("deepseek/deepseek-v4-flash", "dl21"): (190.5 * 0.13 + 7 * 0.28) / 1e6,
             ("deepseek/deepseek-v4-flash", "antique"): (182.6 * 0.13 + 7 * 0.28) / 1e6,
             ("deepseek/deepseek-v4.1-flash", "dl21"): 3.29 / 50430, ("deepseek/deepseek-v4.1-flash", "antique"): 3.74 / 59550,
             ("google/gemini-3.5-flash", "dl21"): 19.34 / 50430}
# longer wrappers cost more input tokens
LENGTH_FACTOR = {"NF": 1.25, "TI": 1.0, "SL": 1.1, "SH": 1.1, "L1": 1.0, "L3": 1.0, "L5": 1.2}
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


def baseline_variants() -> list:
    """The tone wrappers of the levels in BASELINE_LEVELS, as they stand in config/prompts.yaml."""
    import yaml
    with open(REPO / MAIN_FILE, encoding="utf-8") as f:
        return [v for v in yaml.safe_load(f)["variants"] if int(v["politeness_level"]) in BASELINE_LEVELS]


def n_pairs(data_dir: Path, ds: str) -> int:
    with open(data_dir / "inputs" / f"pairs_{ds}.jsonl", encoding="utf-8") as f:
        return sum(1 for _ in f)


def chunks(data_dir: Path, judges=None) -> list:
    out = []
    for judge, dss in PLAN:
        if judges and not any(j in judge for j in judges):
            continue
        for ds in dss:
            calls = n_pairs(data_dir, ds) * N_RUNS
            # the baseline of a judge on another provider comes first, then its control wrappers
            todo = [(v, MAIN_FILE, f"L{int(v['politeness_level'])}") for v in (baseline_variants() if judge in PROVIDER else [])]
            todo += [(v, CONTROL_FILE, CONDITIONS[int(v["politeness_level"])]) for v in variants()]
            for v, file, cond in todo:
                out.append({"judge": judge, "dataset": ds, "prompt_id": v["prompt_id"], "calls": calls, "file": file,
                            "provider": PROVIDER.get(judge), "usd": calls * UNIT_COST[(judge, ds)] * LENGTH_FACTOR[cond]})
    return out


def collect_cmd(c: dict, data_dir: Path, dry_run: bool = False) -> list:
    """The src.collect call of one chunk.  Everything goes to the round-4 subtree."""
    cmd = [sys.executable, "-m", "src.collect"]
    if c["file"] != MAIN_FILE:
        cmd += ["--prompts-file", c["file"]]
    cmd += ["--pairs", str(data_dir / "inputs" / f"pairs_{c['dataset']}.jsonl"),
            "--data-dir", str(data_dir / SUBDIR), "--models", c["judge"], "--prompts", c["prompt_id"]]
    if c["provider"]:
        cmd += ["--provider", c["provider"]]
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def scan_records(data_dir: Path) -> tuple:
    """Records of this round in the subtree: (judge, dataset, prompt_id) -> (records, recorded
    cost), and judge -> providers recorded.  Counted are the control wrappers and, for a judge
    in PROVIDER, its baseline wrappers; nothing else is expected in the subtree."""
    ids = {v["prompt_id"] for v in variants()}
    base = {v["prompt_id"] for v in baseline_variants()}
    out: dict = {}
    prov: dict = {}
    for judge, _ in PLAN:
        d = data_dir / SUBDIR / "raw" / slug(judge)
        if not d.exists():
            continue
        for fp in sorted(d.glob("*__run*.jsonl")):
            pid = fp.name.split("__run")[0]
            if pid not in ids and not (judge in PROVIDER and pid in base):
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
                    prov.setdefault(judge, set()).add(str(r.get("provider")))
    return out, prov


def control_records(data_dir: Path) -> dict:
    return scan_records(data_dir)[0]


def foreign(prov: dict) -> dict:
    """judge -> providers on disk other than the one fixed for it in PROVIDER."""
    return {j: sorted(p - {PROVIDER[j]}) for j, p in prov.items() if j in PROVIDER and p - {PROVIDER[j]}}


def spent(recs: dict) -> float:
    return float(sum(c for _, c in recs.values()))


# ───────────────────────────── plan / drive ─────────────────────────────

def cmd_plan(args) -> None:
    ch = chunks(Path(args.data_dir))
    print(f"ROUND-4 CONTROL PLAN  cap {args.cap:.2f} USD (approved ceiling {CAP_MAX:.2f})")
    print(f"  {'judge':<30} {'collection':<10} {'wrappers':>8} {'calls':>8} {'est. USD':>9}  provider")
    tot_c = tot_u = 0
    for judge, dss in PLAN:
        for ds in dss:
            sel = [c for c in ch if c["judge"] == judge and c["dataset"] == ds]
            calls, usd = sum(c["calls"] for c in sel), sum(c["usd"] for c in sel)
            tot_c += calls
            tot_u += usd
            note = (f"{PROVIDER[judge]} (not models.yaml); {sum(c['file'] == MAIN_FILE for c in sel)} of the wrappers are "
                    f"its L{'/L'.join(map(str, BASELINE_LEVELS))} baseline") if judge in PROVIDER else "as in config/models.yaml"
            print(f"  {judge:<30} {ds:<10} {len(sel):>8} {calls:>8} {usd:>9.2f}  {note}")
    print(f"  {'total':<30} {'':<10} {len(ch):>8} {tot_c:>8} {tot_u:>9.2f}")
    print(f"  largest single chunk: {max(c['usd'] for c in ch):.2f} USD ({max(ch, key=lambda c: c['usd'])['prompt_id']})")
    if tot_u > args.cap:
        sys.exit(f"STOP: the estimate {tot_u:.2f} exceeds the cap {args.cap:.2f}.")
    print(f"  the estimate leaves {args.cap - tot_u:.2f} USD under the cap")
    recs, prov = scan_records(Path(args.data_dir))
    print(f"  on disk: {sum(n for n, _ in recs.values())} records, recorded cost {spent(recs):.2f} USD; "
          f"providers {({j: sorted(p) for j, p in prov.items()})}")
    if foreign(prov):
        sys.exit(f"STOP: records of another provider than the one fixed for the judge: {foreign(prov)}")


def cmd_drive(args) -> None:
    data_dir = Path(args.data_dir)
    judges = [j.strip() for j in args.judges.split(",")] if args.judges else None
    ch = chunks(data_dir, judges)
    if not ch:
        sys.exit("ERROR: --judges matched no judge of the plan.")
    print(f"ROUND-4 CONTROL DRIVE  cap {args.cap:.2f} USD  chunks {len(ch)}  dry-run {args.dry_run}")
    for i, c in enumerate(ch, 1):
        recs, prov = scan_records(data_dir)
        if foreign(prov):
            sys.exit(f"STOP: records of another provider than the one fixed for the judge: {foreign(prov)}. Nothing was sent.")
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
        print(head + f"  collecting {left} (about {est:.2f} USD)"
              + (f"  provider {c['provider']}" if c["provider"] else ""), flush=True)
        r = subprocess.run(collect_cmd(c, data_dir, args.dry_run), cwd=REPO)
        if r.returncode != 0:
            sys.exit(f"STOP: src.collect exited with {r.returncode}.")
        if args.dry_run:
            print("dry-run: one chunk of 5 calls sent; stopping here.")
            break
    recs, prov = scan_records(data_dir)
    print(f"recorded cost of the round-4 records: {spent(recs):.2f} USD; records {sum(n for n, _ in recs.values())}; "
          f"providers {({j: sorted(p) for j, p in prov.items()})}")
    if foreign(prov):
        sys.exit(f"STOP: records of another provider than the one fixed for the judge: {foreign(prov)}")
    missing = [(c["judge"], c["dataset"], c["prompt_id"], c["calls"] - recs.get((c["judge"], c["dataset"], c["prompt_id"]), (0, 0))[0])
               for c in ch if recs.get((c["judge"], c["dataset"], c["prompt_id"]), (0, 0))[0] < c["calls"]]
    if missing and not args.dry_run:
        print(f"{len(missing)} chunk(s) incomplete (failed calls are retried by running the same command again):")
        for m in missing[:20]:
            print("   ", *m)


# ───────────────────────────── analysis ─────────────────────────────

COLS = ["model_id", "provider", "prompt_id", "politeness_level", "dataset", "qid", "docid", "run", "score", "parse_ok"]


def assemble(judge: str, main_df: pd.DataFrame, ctrl_df: pd.DataFrame) -> tuple:
    """Rows a judge is read from, and the rows printed beside them for comparison.

    A judge served as in config/models.yaml: tone levels from the main table, conditions from
    the subtree; nothing beside.  A judge in PROVIDER: baseline levels AND conditions from the
    subtree, all of them from that provider (anything else stops the run); the tone levels of
    the main table go beside, for comparison only."""
    lv_main = main_df.politeness_level.astype(int)
    lv_ctrl = ctrl_df.politeness_level.astype(int)
    tone = main_df[lv_main.between(1, 5)]
    if judge not in PROVIDER:
        return pd.concat([tone, ctrl_df[lv_ctrl.isin(list(CONDITIONS))]], ignore_index=True), None
    other = sorted(set(ctrl_df.provider.astype(str)) - {PROVIDER[judge]})
    if other:
        sys.exit(f"STOP: {judge} has round-4 records from {other}; only {PROVIDER[judge]} is read for this judge.")
    return ctrl_df[lv_ctrl.isin(list(BASELINE_LEVELS) + list(CONDITIONS))].reset_index(drop=True), tone


def load(data_dir: Path, qrels_files: dict) -> tuple:
    """(judge, collection) -> rows the judge is read from; and, for a judge in PROVIDER,
    (judge, collection) -> its tone levels in the main table (earlier provider)."""
    import round3_followup as fu
    os.environ["DATA_DIR"] = str(data_dir)
    frames, beside = {}, {}
    for judge, dss in PLAN:
        for ds in dss:
            q, source = fu.human_grades(ds, data_dir, qrels_files)
            if q is None:
                sys.exit(f"ERROR: no human grades for {ds}: {source}")
            flt = [("dataset", "==", ds), ("model_id", "==", judge)]
            main_df = pd.read_parquet(data_dir / "derived" / "judgments.parquet", columns=COLS, filters=flt)
            ctrl = data_dir / SUBDIR / "derived" / "judgments.parquet"
            ctrl_df = pd.read_parquet(ctrl, columns=COLS, filters=flt) if ctrl.exists() else main_df.iloc[0:0]
            with open(data_dir / "inputs" / f"pairs_{ds}.jsonl", encoding="utf-8") as f:
                main = {(str(p["qid"]), str(p["docid"])) for p in map(json.loads, f)}

            def finish(df):
                keep = np.fromiter(((a, b) in main for a, b in zip(df.qid.astype(str), df.docid.astype(str))), dtype=bool, count=len(df))
                df = df.loc[keep].copy()
                df["human"] = [q.get((ds, a, b)) for a, b in zip(df.qid.astype(str), df.docid.astype(str))]
                df = df.dropna(subset=["human"])
                df["human"] = df.human.astype(int)
                df["politeness_level"] = df.politeness_level.astype(int)
                return df

            df, tone = assemble(judge, main_df, ctrl_df)
            frames[(judge, ds)] = finish(df)
            if tone is not None:
                beside[(judge, ds)] = finish(tone)
    return frames, beside


def level_means(df: pd.DataFrame, levels=BASELINE_LEVELS) -> dict:
    ok = df[df.parse_ok & df.score.notna()]
    return {l: float(ok[ok.politeness_level == l].score.mean()) for l in levels if (ok.politeness_level == l).any()}


def has_baseline(df: pd.DataFrame) -> bool:
    return bool((df.parse_ok & df.score.notna() & (df.politeness_level == 3)).any())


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
    frames, beside = load(Path(args.data_dir), dict(x.split("=", 1) for x in args.qrels_file))
    print("ROUND-4 CONTROL STEP A (blind: no κ of a control condition, and no κ of a re-collected baseline, is computed)")
    print("  drift = mean score under the condition − mean score at L3; call = direction the sign rule gives")
    print("  for κ against L3 (no call if |drift| < 0.02 or |Δ| < 0.01); implied = κ change the threshold-shift")
    print("  model implies from the L3 labels and the condition's score distribution (tie if |implied| < 0.005)")
    for (judge, ds), df in frames.items():
        print(f"\n### {judge} — {ds}" + (f"（服务商 {PROVIDER[judge]}；基线为同服务商的 L{'/L'.join(map(str, BASELINE_LEVELS))}）" if judge in PROVIDER else ""))
        if not has_baseline(df):
            print("- 没有同服务商的 L3 基线记录" if judge in PROVIDER else "- 没有 L3 记录")
            continue
        r = blind_readings(df)
        td = tone_drifts(df)
        print(f"- Δ = {r['delta']:+.4f}（L3 均分 {r['L3']:.4f} − 人工均分 {r['human']:.4f}）")
        if judge in PROVIDER:
            for l in BASELINE_LEVELS:
                x = df[df.politeness_level == l]
                if len(x):
                    print(f"- 基线 L{l}: 记录 {len(x)}，改写 {x.prompt_id.nunique()}，parse_ok {x.parse_ok.mean():.4f}，"
                          f"均分 {level_means(df).get(l, float('nan')):.4f}")
            print(f"- 语气档的漂移（{PROVIDER[judge]}，本轮基线）: " + "  ".join(f"D(L{l})={v:+.4f}" for l, v in td.items()))
            old = beside[(judge, ds)]
            if has_baseline(old):
                om, otd = level_means(old), tone_drifts(old)
                print(f"- 主表同一批 pair（服务商 {'/'.join(sorted(set(old.provider.astype(str))))}，仅供对照）: "
                      + "  ".join(f"L{l} 均分 {v:.4f}" for l, v in om.items()) + "；"
                      + "  ".join(f"D(L{l})={otd[l]:+.4f}" for l in (1, 5) if l in otd))
        else:
            print("- 语气档的漂移（已有数据，供对照）: " + "  ".join(f"D(L{l})={v:+.4f}" for l, v in td.items()))
        for name, c in r["conditions"].items():
            tie = "tie" if abs(c["implied"]) < TIE else ("+" if c["implied"] > 0 else "−")
            print(f"- {name}: 记录 {c['records']}，改写 {c['wrappers']}，parse_ok {c['parse_ok']:.4f}，均分 {c['mean']:.4f}，"
                  f"D={c['drift']:+.4f}，分布 {'/'.join(f'{v:.3f}' for v in c['dist'])}；"
                  f"符号规则: {c['call']}；模型蕴含 Δκ={c['implied']:+.4f}（{tie}）")
        if not r["conditions"]:
            print("- 没有对照条件的记录")


def has_heading(text: str, heading: str) -> bool:
    """True when a line of the text is the heading itself, alone or followed by a subtitle.  A
    mention of the heading inside a sentence does not count."""
    return any(line == heading or line.startswith(heading + " ") for line in text.splitlines())


def cmd_stepc(args) -> None:
    pred = (REPO / "paper" / "PREDICTIONS.md").read_text(encoding="utf-8")
    if not has_heading(pred, STEP_B_HEADING):
        sys.exit(f"STOP: '{STEP_B_HEADING}' is not in paper/PREDICTIONS.md. Register Step B first.")
    import round3_stepc as r3
    frames, beside = load(Path(args.data_dir), dict(x.split("=", 1) for x in args.qrels_file))
    print("ROUND-4 CONTROL STEP C  κ = mean of the paraphrase kappas (linear weights); dk = κ(condition) − κ(L3)")

    def level_kappa(df):
        vk = r3.variant_kappas(df)
        lvl = df.drop_duplicates("prompt_id").set_index("prompt_id").politeness_level.astype(int)
        return {code: float(np.mean([k for p, k in vk.items() if lvl[p] == code and np.isfinite(k)]))
                for code in sorted(set(lvl)) if any(lvl[p] == code for p in vk)}

    rows = []
    for (judge, ds), df in frames.items():
        if not has_baseline(df):
            print(f"\n### {judge} — {ds}   没有{'同服务商的 ' if judge in PROVIDER else ' '}L3 基线记录")
            continue
        r = blind_readings(df)
        kap = level_kappa(df)
        print(f"\n### {judge} — {ds}   κ(L3) = {kap[3]:.4f}   Δ = {r['delta']:+.4f}"
              + (f"   （服务商 {PROVIDER[judge]}，同服务商基线）" if judge in PROVIDER else ""))
        if judge in PROVIDER and has_baseline(beside[(judge, ds)]):
            old = beside[(judge, ds)]
            ko, td, otd = level_kappa(old), tone_drifts(df), tone_drifts(old)
            keys = ["prompt_id", "qid", "docid", "run"]
            both = df[df.politeness_level == 3].merge(old[old.politeness_level == 3], on=keys, suffixes=("", "_old"))
            both = both[both.parse_ok & both.parse_ok_old & both.score.notna() & both.score_old.notna()]
            print(f"- 两个服务商（只报告，无预测）: " + "  ".join(
                f"L{l}: κ {kap[l]:.4f} / {ko[l]:.4f}" for l in BASELINE_LEVELS if l in kap and l in ko)
                + f"（{PROVIDER[judge]} / {'/'.join(sorted(set(old.provider.astype(str))))}）；"
                + "  ".join(f"D(L{l}) {td[l]:+.4f} / {otd[l]:+.4f}" for l in (1, 5) if l in td and l in otd)
                + (f"；L3 同一记录键上分数相同的比例 {float((both.score == both.score_old).mean()):.4f}（{len(both)} 条）" if len(both) else ""))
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
        ctl = [c for c in ch if c["file"] == CONTROL_FILE]
        base = [c for c in ch if c["file"] == MAIN_FILE]
        check(len(ctl) == 12 * 5 and sum(c["calls"] for c in ctl) == 12 * 2 * (10 + 20 + 10 + 10 + 20),
              "plan: twelve wrappers x two runs x five judge-collection blocks")
        check(len(chunks(d, ["deepseek/deepseek-v4-flash"])) == 24 + 18 and len(chunks(d, ["deepseek-v4.1-flash"])) == 24,
              "the judge filter does not confuse deepseek-v4-flash with deepseek-v4.1-flash")
        tone = {v["prompt_id"]: v for v in main_p["variants"]}
        check(len(base) == 9 * 2 and sum(c["calls"] for c in base) == 9 * 2 * (10 + 20)
              and {c["judge"] for c in base} == set(PROVIDER)
              and sorted({c["prompt_id"] for c in base}) == sorted(p for p, v in tone.items() if v["politeness_level"] in BASELINE_LEVELS),
              "baseline: the nine existing L1 / L3 / L5 wrappers, two runs, only for the judge on another provider")
        check(all((c["provider"] == "SiliconFlow") == (c["judge"] == "deepseek/deepseek-v4-flash") and
                  (c["provider"] is None) == (c["judge"] != "deepseek/deepseek-v4-flash") for c in ch),
              "the provider is replaced for deepseek-v4-flash and for no other judge")
        v4 = [c for c in ch if c["judge"] in PROVIDER and c["dataset"] == "dl21"]
        check([c["file"] for c in v4] == [MAIN_FILE] * 9 + [CONTROL_FILE] * 12, "within a collection the baseline is collected before the conditions")
        cb, cc, cg = collect_cmd(base[0], d), collect_cmd(v4[9], d, dry_run=True), collect_cmd(ch[0], d)
        arg = lambda cmd, k: cmd[cmd.index(k) + 1] if k in cmd else None
        check(arg(cb, "--provider") == arg(cc, "--provider") == "SiliconFlow" and "--provider" not in cg
              and "--prompts-file" not in cb and arg(cc, "--prompts-file") == arg(cg, "--prompts-file") == CONTROL_FILE
              and all(arg(x, "--data-dir") == str(d / SUBDIR) for x in (cb, cc, cg)) and cc[-1] == "--dry-run" and "--dry-run" not in cb,
              "collect calls: provider only where fixed, baseline from config/prompts.yaml, every record into the subtree")
        raw = d / SUBDIR / "raw" / slug("google/gemini-3.5-flash")
        raw.mkdir(parents=True)
        (raw / "NF_a__run1.jsonl").write_text("\n".join(json.dumps({"dataset": "dl21", "usage": {"cost": 0.5}}) for _ in range(3)) + "\n")
        (raw / "L3_a__run1.jsonl").write_text(json.dumps({"dataset": "dl21", "usage": {"cost": 99.0}}) + "\n")
        recs = control_records(d)
        check(recs == {("google/gemini-3.5-flash", "dl21", "NF_a"): (3, 1.5)} and abs(spent(recs) - 1.5) < 1e-12,
              "cost accounting reads usage.cost of the control records only")
        raw4 = d / SUBDIR / "raw" / slug("deepseek/deepseek-v4-flash")
        raw4.mkdir(parents=True)
        (raw4 / "L3_a__run1.jsonl").write_text("\n".join(json.dumps({"dataset": "dl21", "provider": "SiliconFlow", "usage": {"cost": 0.25}}) for _ in range(2)) + "\n")
        (raw4 / "NF_a__run1.jsonl").write_text("")
        recs, prov = scan_records(d)
        check(recs[("deepseek/deepseek-v4-flash", "dl21", "L3_a")] == (2, 0.5) and abs(spent(recs) - 2.0) < 1e-12 and not foreign(prov),
              "cost accounting includes the baseline records of the judge on another provider; an empty file adds nothing")
        (raw4 / "SL_a__run1.jsonl").write_text(json.dumps({"dataset": "dl21", "provider": "Baidu", "usage": {"cost": 0.0}}) + "\n")
        check(foreign(scan_records(d)[1]) == {"deepseek/deepseek-v4-flash": ["Baidu"]},
              "a record of that judge from any other provider is reported (the driver stops on it)")

        import types
        for mod in ("aiohttp", "aiolimiter"):          # src.collect imports them; only its file scan is used here
            if mod not in sys.modules:
                try:
                    __import__(mod)
                except ImportError:
                    sys.modules[mod] = types.SimpleNamespace(AsyncLimiter=None)
        from src import collect
        (raw4 / "TI_a__run1.jsonl").write_text(json.dumps({"model_id": "deepseek/deepseek-v4-flash", "provider": "SiliconFlow"}) + "\n{torn")
        (raw4 / "SL_a__run1.jsonl").write_text(json.dumps({"model_id": "deepseek/deepseek-v4-flash", "provider": "Baidu"}) + "\n")
        check(collect.providers_on_disk(d / SUBDIR / "raw", "deepseek/deepseek-v4-flash") == {"SiliconFlow", "Baidu"}
              and collect.providers_on_disk(d / SUBDIR / "raw", "deepseek/deepseek-v4.1-flash") == set(),
              "src.collect sees which providers a data directory already holds for a model (--provider refuses a second one)")

    def rows_of(provider, levels, score):
        return pd.DataFrame([{"model_id": "m", "provider": provider, "prompt_id": f"P{l}", "politeness_level": str(l), "dataset": "dl21",
                              "qid": "1", "docid": str(i), "run": 1, "score": float(score), "parse_ok": True}
                             for l in levels for i in range(3)], columns=COLS)

    main_df, ctrl_df = rows_of("Baidu", (1, 2, 3, 4, 5), 0), rows_of("SiliconFlow", (1, 3, 5, 6, 7, 8, 9), 2)
    df, tone = assemble("deepseek/deepseek-v4-flash", main_df, ctrl_df)
    check(set(df.provider) == {"SiliconFlow"} and sorted(set(df.politeness_level.astype(int))) == [1, 3, 5, 6, 7, 8, 9]
          and set(df.score) == {2.0} and set(tone.provider) == {"Baidu"} and len(tone) == 15,
          "judge on another provider: baseline and conditions both come from that provider; the main table is kept beside")
    df, tone = assemble("google/gemini-3.5-flash", main_df, ctrl_df)
    check(tone is None and sorted(set(df.politeness_level.astype(int))) == [1, 2, 3, 4, 5, 6, 7, 8, 9]
          and set(df[df.politeness_level.astype(int) <= 5].provider) == {"Baidu"} and len(df) == 15 + 12,
          "other judges: tone levels from the main table, conditions from the subtree, as before")
    try:
        assemble("deepseek/deepseek-v4-flash", main_df, pd.concat([ctrl_df, rows_of("Baidu", (6,), 1)], ignore_index=True))
        stopped = False
    except SystemExit:
        stopped = True
    check(stopped, "judge on another provider: a round-4 record from a second provider stops the reading")
    df, _ = assemble("deepseek/deepseek-v4-flash", main_df, ctrl_df.iloc[0:0])
    check(len(df) == 0 and not has_baseline(df.assign(politeness_level=df.politeness_level.astype(int))),
          "judge on another provider without records yet: nothing is read from the main table in its place")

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
    h = STEP_B_HEADING
    check(not has_heading(f'It follows under the title "{h}" later.\n  {h} indented\n{h}x\n', h) and has_heading(f"text\n{h}\n", h) and has_heading(f"{h} — subtitle\r\nmore", h),
          "a registration heading counts only as a line of its own, not when it is quoted in a sentence")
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
