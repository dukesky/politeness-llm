"""Round 5: readings of the supplementary collection (scripts/round5_collect.py).

Subcommands (the order is fixed, as in every round):
    stepa   blind readings: coverage, parse rates, score distributions, means and drifts, the
            sign-rule calls and the kappa change the threshold-shift model implies from the
            NEUTRAL labels.  No agreement measure of a new condition is computed: the human
            grades are used on the neutral rows only (the selftest checks this by scrambling
            the grades of every other row).
    stepc   kappa, AUC and the verdicts on the registered predictions.  Refuses to run until the
            Step B entry is in paper/PREDICTIONS.md.
    selftest

Units (blocks of round5_collect.py, as amended on 2026-12-23):
    B2   original L1, L3, L5 wrappers at a provider that returns token log-probabilities.  Score:
         the expected grade, sum of g * p(g) over the four digits at the grade token.
    B3   six new conditions on two judges; baseline: the judge's neutral level at the same provider,
         collected in the same weeks (deepseek-v4.1-flash: block B3b; deepseek-v4-flash: the
         round-4 subtree).  The September neutral level of the main table is printed beside it.
    B3c  same-week L1 (and for gemini-3.5-flash L3) of the two judges whose round-4 controls had
         been read against their September levels; the round-4 controls are read again against
         them, the September reading printed beside (means in Step A, kappa in Step C).
    B4   a flagship judge on DL21: the stripped wrapper and the two instructions against its
         neutral level collected in the same run.
    B5   a fourth judge family on the fifteen tone wrappers, with log-probabilities.
    B1d, B1p  (conditional) L1, L3, L5 with a fine-grained answer: a decimal grade (cut back into
         four grades by rounding) or 0-100 without anchors (cut at 16.5, 50, 83.5).
    B1   cancelled; its trial records are counted and not read.
    pilot  the trial of the two fine-grained formats: how many answers leave the anchor values.

AUC: probability that a relevant pair (human grade in the upper half of the scale) has a higher
score than a non-relevant one, ties one half, on the mean of a wrapper's runs per pair; a level's
value is the mean over its wrappers.

Usage:
    python scripts/round5_analysis.py stepa --data-dir $DATA_DIR
    python scripts/round5_analysis.py stepc --data-dir $DATA_DIR [--json out.json]
    python scripts/round5_analysis.py selftest
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import round3_followup as fu  # noqa: E402
import round3_stepc as r3  # noqa: E402
import round3_structure as st  # noqa: E402
import round5_collect as rc5  # noqa: E402

STEP_B_HEADING = "# Round 5 Step B 登记"
TIE = 0.005
D_MIN = 0.02
CUTS100 = (16.5, 50.0, 83.5)
AUC_BAND = 0.01
V41, V4, GEM, GPT, QWEN = rc5.V41, rc5.V4, rc5.GEM, rc5.GPT, rc5.QWEN
C100_LEVEL = {11: "L1", 13: "L3", 15: "L5"}
FINE = {"d30": {"ref": 33, "names": {31: "L1", 33: "L3", 35: "L5"}, "anchors": (0.0, 1.0, 2.0, 3.0), "top": 3.0},
        "p100": {"ref": 43, "names": {41: "L1", 43: "L3", 45: "L5"}, "anchors": (0.0, 33.0, 34.0, 66.0, 67.0, 100.0), "top": 100.0}}
PILOT_MIN_OFF, PILOT_MIN_DISTINCT = 0.30, 5           # registered: a format passes for a judge at >= 30% off the anchors and >= 5 distinct values
COND = {21: "NX", 22: "SB", 23: "SX", 24: "PE", 25: "RE", 26: "OF"}
CTRL = {7: "stripped", 8: "low", 9: "high"}
SEED = 20261225
# Wrappers whose records are clean in form but behave unlike the other wrappers of their level
# (the project's rule: kept in the main reading, left out in a second reading set beside it).
ODD_WRAPPERS = {rc5.QWEN: ("L4_a",)}
BOOT = 200


def short(j: str) -> str:
    return j.split("/")[1]


# ───────────────────────────── parsing ─────────────────────────────

def parse100(text):
    """The 0-100 score of an answer: the JSON object's `score`, else a bare number.  None if absent
    or outside 0..100."""
    if not isinstance(text, str):
        return None
    m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    val = None
    if m:
        try:
            val = json.loads(m.group(0)).get("score")
        except Exception:
            val = None
    if val is None:
        m = re.fullmatch(r"\s*(\d{1,3}(?:\.\d+)?)\s*", text)
        val = m.group(1) if m else None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if 0.0 <= x <= 100.0 else None


def parse_number(text):
    """The number an answer gives as its score (JSON `score`, else a bare number); None if absent."""
    if not isinstance(text, str):
        return None
    m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    val = None
    if m:
        try:
            val = json.loads(m.group(0)).get("score")
        except Exception:
            val = None
    if val is None:
        m = re.fullmatch(r"\s*(\d{1,3}(?:\.\d+)?)\s*", text)
        val = m.group(1) if m else None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def fine_value(text, fmt: str):
    """The fine-grained score of an answer in format d30 (0.0-3.0) or p100 (0-100); None outside."""
    x = parse_number(text)
    return x if x is not None and 0.0 <= x <= FINE[fmt]["top"] else None


def regrade(x, fmt: str) -> float:
    """Four grades from a fine-grained score: rounding for d30, the 0-100 cuts for p100."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return float("nan")
    return float(min(3, int(np.floor(x + 0.5)))) if fmt == "d30" else recut(x)


def recut(x) -> float:
    """Four grades from a 0-100 score."""
    return float(np.searchsorted(CUTS100, x, side="right")) if x is not None and not (isinstance(x, float) and np.isnan(x)) else float("nan")


def expected_grade(glp, score=None):
    """(expected grade, probability of the most likely grade) from a record's grade_logprobs:
    the grade token of the answer, its alternatives that are digits 0-3, probabilities renormalised
    over the four grades.  The grade token is the last digit 0-3 the judge wrote: a wrapper that
    makes it write an analysis first has other digits before the answer.  With `score` (the parsed
    answer) the token must be that grade, else the record has no expected grade.
    (None, None) without log-probabilities."""
    if not glp:
        return None, None
    at = glp[-1]
    if score is not None and str(at.get("token", "")).strip() != str(score).strip():
        return None, None
    p = np.zeros(4)
    for tok, lp in at.get("top") or []:
        t = str(tok).strip()
        if t in ("0", "1", "2", "3") and lp is not None:
            p[int(t)] += float(np.exp(lp))
    if p.sum() <= 0:
        t, lp = str(at.get("token", "")).strip(), at.get("logprob")
        if t in ("0", "1", "2", "3") and lp is not None:
            p[int(t)] = float(np.exp(lp))
    if p.sum() <= 0:
        return None, None
    p /= p.sum()
    return float((np.arange(4) * p).sum()), float(p.max())


def load_raw(root: Path) -> pd.DataFrame:
    rows = []
    for fp in sorted(root.glob("raw/*/*__run*.jsonl")):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sc = r.get("score")                                         # no expected grade without a parsed answer
                e, pmax = expected_grade(r.get("grade_logprobs"), int(sc)) if r.get("parse_ok") and sc is not None else (None, None)
                rows.append({"model_id": r["model_id"], "provider": str(r.get("provider")), "prompt_id": r["prompt_id"],
                             "politeness_level": int(r["politeness_level"]), "dataset": r["dataset"], "qid": str(r["qid"]), "docid": str(r["docid"]),
                             "run": int(r["run"]), "score": r.get("score"), "parse_ok": bool(r.get("parse_ok")), "raw_output": r.get("raw_output"),
                             "finish_reason": r.get("finish_reason"), "cost": float((r.get("usage") or {}).get("cost") or 0.0),
                             "s100": parse100(r.get("raw_output")), "egrade": e, "pmax": pmax, "has_lp": r.get("grade_logprobs") is not None})
    cols = ["model_id", "provider", "prompt_id", "politeness_level", "dataset", "qid", "docid", "run", "score", "parse_ok", "raw_output",
            "finish_reason", "cost", "s100", "egrade", "pmax", "has_lp"]
    df = pd.DataFrame(rows, columns=cols)
    return df.drop_duplicates(subset=["model_id", "prompt_id", "dataset", "qid", "docid", "run"], keep="first")


# ───────────────────────────── units ─────────────────────────────

def with_human(df: pd.DataFrame, ds: str, data_dir: Path, qrels_files: dict, pairs: Path) -> pd.DataFrame:
    q, source = fu.human_grades(ds, data_dir, qrels_files)
    if q is None:
        sys.exit(f"ERROR: no human grades for {ds}: {source}")
    with open(pairs, encoding="utf-8") as f:
        keep = {(str(p["qid"]), str(p["docid"])) for p in map(json.loads, f)}
    m = np.fromiter(((a, b) in keep for a, b in zip(df.qid.astype(str), df.docid.astype(str))), dtype=bool, count=len(df))
    df = df.loc[m].copy()
    df["human"] = [q.get((ds, a, b)) for a, b in zip(df.qid.astype(str), df.docid.astype(str))]
    df = df.dropna(subset=["human"])
    df["human"] = df.human.astype(int)
    return df


def baseline(data_dir: Path, judge: str, ds: str, levels) -> pd.DataFrame:
    """Tone levels of a judge at the provider used in round 5: the main table, or for
    deepseek-v4-flash the round-4 subtree (SiliconFlow)."""
    cols = ["model_id", "provider", "prompt_id", "politeness_level", "dataset", "qid", "docid", "run", "score", "parse_ok"]
    src = data_dir / ("round4_control/derived/judgments.parquet" if judge == V4 else "derived/judgments.parquet")
    df = pd.read_parquet(src, columns=cols, filters=[("dataset", "==", ds), ("model_id", "==", judge)])
    df = df[df.politeness_level.astype(int).isin(list(levels))].copy()
    df["politeness_level"] = df.politeness_level.astype(int)
    if judge == V4:
        df = df[df.provider.astype(str) == "SiliconFlow"]
    return df


def units(data_dir: Path, qrels_files: dict) -> list:
    """Every (block, judge, collection) with its rows.  `value` names the column the unit is read
    on; `ref` is the reference level; `names` maps level codes to labels."""
    out = []
    r5 = load_raw(data_dir / "round5") if (data_dir / "round5").exists() else None
    co = load_raw(data_dir / "round5_cohere") if (data_dir / "round5_cohere").exists() else None
    seen = set()
    for block, specs in rc5.BLOCKS.items():
        if block in rc5.CANCELLED or block == "B3b" or block not in rc5.RECOMMENDED + rc5.CONDITIONAL:
            continue
        for judge, dss, file, wrappers, provider, logprobs, subtree in specs:
            src = co if subtree == "round5_cohere" else r5
            if src is None or src.empty:
                continue
            for ds in dss:
                if (block, judge, ds) in seen:
                    continue
                seen.add((block, judge, ds))
                mine = [w for sp in specs if sp[0] == judge and ds in sp[1] for w in sp[3]]        # B4 has two specs for one judge
                x = src[(src.model_id == judge) & (src.dataset == ds) & src.prompt_id.isin(mine)]
                if x.empty:
                    continue
                pairs = rc5.pairs_file(data_dir, block, judge, ds)
                u = {"block": block, "judge": judge, "dataset": ds, "expected": len(mine) * rc5.n_lines(pairs) * rc5.RUNS.get(judge, 2),
                     "ref": 3, "value": "score", "names": {}, "wrappers": mine}
                if block in ("B1d", "B1p"):
                    fmt = block[2:] + ("30" if block == "B1d" else "100")
                    v = x.raw_output.map(lambda t: fine_value(t, fmt))
                    x = x.assign(fine=v, score=v.map(lambda z: regrade(z, fmt)), parse_ok=v.notna())
                    u.update(ref=FINE[fmt]["ref"], value="fine", names=FINE[fmt]["names"], fmt=fmt)
                elif block == "B3":
                    week = r5[(r5.model_id == judge) & (r5.dataset == ds) & r5.prompt_id.isin(rc5.L3)] if judge == V41 else baseline(data_dir, judge, ds, (3,))
                    x = pd.concat([x, week, ctrl_rows(data_dir, judge, ds)], ignore_index=True)
                    u.update(names={**COND, 7: "stripped"})
                    if judge == V41:
                        u["earlier"] = with_human(baseline(data_dir, judge, ds, (3,)), ds, data_dir, qrels_files, pairs)
                elif block == "B4":
                    u.update(names=dict(CTRL))
                    u["earlier"] = with_human(baseline(data_dir, judge, ds, (3,)), ds, data_dir, qrels_files, pairs)
                else:
                    u.update(names={l: f"L{l}" for l in (1, 2, 4, 5) if (x.politeness_level == l).any()})
                    if logprobs:
                        u["value2"] = "egrade"
                u["rows"] = with_human(x, ds, data_dir, qrels_files, pairs)
                out.append(u)
                odd = [w for w in ODD_WRAPPERS.get(judge, ()) if w in mine]
                if odd:                                                    # the same unit without the odd wrapper(s), set beside it; not part of any verdict
                    out.append({**u, "block": f"{block} (without {', '.join(odd)})", "aside": True, "wrappers": [w for w in mine if w not in odd],
                                "rows": u["rows"][~u["rows"].prompt_id.isin(odd)], "expected": (len(mine) - len(odd)) * rc5.n_lines(pairs) * rc5.RUNS.get(judge, 2)})
    return out


def ctrl_rows(data_dir: Path, judge: str, ds: str) -> pd.DataFrame:
    """The stripped wrapper (TI) of round 4 for the same judge, to set the new cells beside it."""
    p = data_dir / "round4_control" / "derived" / "judgments.parquet"
    if not p.exists():
        return pd.DataFrame()
    cols = ["model_id", "provider", "prompt_id", "politeness_level", "dataset", "qid", "docid", "run", "score", "parse_ok"]
    df = pd.read_parquet(p, columns=cols, filters=[("dataset", "==", ds), ("model_id", "==", judge)])
    df = df[df.politeness_level.astype(int) == 7].copy()
    df["politeness_level"] = 7
    return df


# ───────────────────────────── blind readings ─────────────────────────────

def blind(u: dict) -> dict:
    """Per condition: coverage, parse rate, mean, drift against the reference level, the sign-rule
    call and the kappa change the shift model implies.  The human grades enter through the
    reference rows only."""
    df, ref = u["rows"], u["ref"]
    ok = df[df.parse_ok & df.score.notna()]
    l3 = ok[ok.politeness_level == ref]
    if l3.empty:
        return {"conditions": {}, "note": "no reference rows"}
    human = float(df[df.politeness_level == ref].drop_duplicates(["qid", "docid"]).human.mean())
    m3 = float(l3.score.mean())
    raw3, h3 = l3.score.to_numpy(dtype=int), l3.human.to_numpy(dtype=int)
    z3 = l3.groupby(["qid", "docid"]).score.transform("mean").to_numpy(dtype=float)
    marg3 = np.bincount(raw3, minlength=4) / len(raw3)
    latent = st.LatentOrder(raw3, h3, z3, 3)

    def moved(level):
        vals = []
        for _, g in ok[ok.politeness_level == level].groupby("prompt_id"):
            mp = np.bincount(g.score.to_numpy(dtype=int), minlength=4) / len(g)
            vals.append(st.kappa_cm(latent.moved(st.transition(marg3, mp))))
        return float(np.mean(vals)) if vals else float("nan")

    base = moved(ref)
    out = {"delta": m3 - human, "human": human, "ref_mean": m3, "conditions": {}}
    for code, name in u["names"].items():
        if code == ref:
            continue
        x, xo = df[df.politeness_level == code], ok[ok.politeness_level == code]
        if x.empty:
            continue
        drift = float(xo.score.mean()) - m3
        c = {"records": int(len(x)), "wrappers": int(x.prompt_id.nunique()), "parse_ok": float(x.parse_ok.mean()), "mean": float(xo.score.mean()), "drift": drift,
             "dist": (np.bincount(xo.score.to_numpy(dtype=int), minlength=4) / max(1, len(xo))).tolist(), "implied": moved(code) - base,
             "call": ("no call" if abs(drift) < D_MIN or abs(out["delta"]) < 0.01 else ("up" if abs(out["delta"] + drift) < abs(out["delta"]) else "down"))}
        for col in (u.get("value"), u.get("value2")):
            if col and col != "score" and col in df.columns:
                v, v3 = df[df.politeness_level == code][col].dropna(), df[df.politeness_level == ref][col].dropna()
                if len(v) and len(v3):
                    c[f"{col}_mean"], c[f"{col}_drift"] = float(v.mean()), float(v.mean() - v3.mean())
        out["conditions"][name] = c
    return out


R4_NAMES = {6: "filler", 7: "stripped", 8: "low", 9: "high"}


def reread_round4(data_dir: Path, qrels_files: dict, agreement: bool) -> list:
    """The round-4 controls of deepseek-v4.1-flash and gemini-3.5-flash against levels collected in
    the same weeks (blocks B3b, B3c), beside the reading against September.  agreement=False:
    means and drifts only (Step A).  agreement=True: kappa as well (Step C)."""
    out = []
    r5_dir, r4 = data_dir / "round5", data_dir / "round4_control" / "derived" / "judgments.parquet"
    if not r5_dir.exists() or not r4.exists():
        return out
    r5 = load_raw(r5_dir)
    cols = ["model_id", "provider", "prompt_id", "politeness_level", "dataset", "qid", "docid", "run", "score", "parse_ok"]
    print("\nRound 4 的对照，改用同周的基线重读（九月的读数并列）" + ("" if agreement else "；只有均分"))
    for judge, ds in ((V41, "dl21"), (V41, "antique"), (GEM, "dl21")):
        pairs = rc5.pairs_file(data_dir, "B3c", judge, ds)
        new = r5[(r5.model_id == judge) & (r5.dataset == ds) & r5.prompt_id.isin(rc5.L1 + rc5.L3)]
        if not (new.politeness_level == 3).any():
            continue
        ctrl = pd.read_parquet(r4, columns=cols, filters=[("dataset", "==", ds), ("model_id", "==", judge)])
        ctrl = ctrl[ctrl.politeness_level.astype(int).isin(list(R4_NAMES))].assign(politeness_level=lambda x: x.politeness_level.astype(int))
        frames = {"week": with_human(pd.concat([new, ctrl], ignore_index=True), ds, data_dir, qrels_files, pairs),
                  "sept": with_human(pd.concat([baseline(data_dir, judge, ds, (1, 3)), ctrl], ignore_index=True), ds, data_dir, qrels_files, pairs)}
        row = {"judge": judge, "dataset": ds}
        for tag, df in frames.items():
            ok = df[df.parse_ok & df.score.notna()]
            m = ok.groupby("politeness_level").score.apply(lambda v: float(v.astype(float).mean()))
            row[tag] = {"L3": m.get(3), "D": {(f"L{c}" if c == 1 else R4_NAMES[c]): float(m[c] - m[3]) for c in m.index if c != 3}}
            if agreement:
                vk = r3.variant_kappas(df)
                lvl = df.drop_duplicates("prompt_id").set_index("prompt_id").politeness_level.astype(int)
                k = {c: float(np.mean([v for q, v in vk.items() if lvl[q] == c and np.isfinite(v)])) for c in sorted(set(lvl))}
                row[tag]["kappa_L3"] = k[3]
                row[tag]["dk"] = {(f"L{c}" if c == 1 else R4_NAMES[c]): k[c] - k[3] for c in k if c != 3}
        out.append(row)
        w, se = row["week"], row["sept"]
        print(f"- {short(judge)} {ds}: 中性档均分 同周 {w['L3']:.4f} / 九月 {se['L3']:.4f}（差 {w['L3'] - se['L3']:+.4f}）")
        for name in ("L1", "stripped", "filler", "low", "high"):
            if name in w["D"] or name in se["D"]:
                txt = f"  {name}: D 同周 {w['D'].get(name, float('nan')):+.4f} / 九月 {se['D'].get(name, float('nan')):+.4f}"
                if agreement:
                    txt += f"；Δκ 同周 {w['dk'].get(name, float('nan')):+.4f} / 九月 {se['dk'].get(name, float('nan')):+.4f}"
                print(txt)
        if "L1" in w["D"] and "stripped" in w["D"] and abs(w["D"]["L1"]) >= D_MIN:
            print(f"  stripped / L1 = {w['D']['stripped'] / w['D']['L1']:.2f}（同周）" + (f"，{se['D']['stripped'] / se['D']['L1']:.2f}（九月）" if abs(se["D"].get("L1", 0)) >= D_MIN else ""))
    return out


def failures(mine: pd.DataFrame, df: pd.DataFrame) -> list:
    """Wrappers with unparsable or unfinished answers: how many, and whether the pairs they fall on
    differ from the rest in the judge's own neutral grade (no human grade enters)."""
    out = []
    if "finish_reason" not in mine or mine.empty:
        return out
    n3 = df[(df.politeness_level == 3) & df.parse_ok & df.score.notna()]
    neutral = n3.groupby(["qid", "docid"]).score.apply(lambda v: float(pd.to_numeric(v).mean())) if len(n3) else pd.Series(dtype=float)
    length = mine.raw_output.fillna("").str.len()
    for pid, g in mine.groupby("prompt_id"):
        bad = g[~g.parse_ok.astype(bool)]
        unfinished = int((g.finish_reason.astype(str) != "stop").sum()) if g.finish_reason.notna().any() else 0
        if len(bad) / len(g) < 0.005 and unfinished / len(g) < 0.005:
            continue
        runs = g.groupby(["qid", "docid"]).parse_ok.agg(["sum", "size"])
        keys = set(zip(bad.qid, bad.docid))
        on = [neutral.get(k) for k in keys if k in neutral.index]
        same_level = mine[(mine.politeness_level == g.politeness_level.iloc[0]) & (mine.prompt_id != pid)]
        row = {"prompt_id": pid, "records": int(len(g)), "unparsable": int(len(bad)), "unfinished": unfinished, "pairs_all_runs_failed": int((runs["sum"] == 0).sum()),
               "neutral_mean_failed": float(np.mean(on)) if on else float("nan"), "neutral_mean_all": float(neutral.mean()) if len(neutral) else float("nan"),
               "median_length": float(length[g.index].median()), "median_length_same_level": float(length[same_level.index].median()) if len(same_level) else float("nan")}
        out.append(row)
        print(f"- 异常改写 {pid}: 记录 {row['records']}，解析失败 {row['unparsable']}（{row['unparsable'] / row['records']:.3%}），finish_reason 非 stop {unfinished}，"
              f"所有 run 都失败的 pair {row['pairs_all_runs_failed']}；回答长度中位数 {row['median_length']:.0f} 字符（同档其他改写 {row['median_length_same_level']:.0f}）；"
              f"失败记录所在 pair 的中性档均分 {row['neutral_mean_failed']:.3f}（全部 pair {row['neutral_mean_all']:.3f}）")
    return out


def cmd_stepa(args) -> None:
    us = units(Path(args.data_dir), dict(x.split("=", 1) for x in args.qrels_file))
    r5 = load_raw(Path(args.data_dir) / "round5") if (Path(args.data_dir) / "round5").exists() else pd.DataFrame(columns=["prompt_id"])
    print("ROUND-5 STEP A (blind: no agreement measure of a new condition is computed)")
    print(f"  cancelled block B1 (0-100 with anchors): {int(r5.prompt_id.isin(rc5.C100).sum())} trial records on disk, not read")
    print("  D = mean under the condition − mean at the reference level; call = sign rule (no call if |D| < 0.02 or |Δ| < 0.01);")
    print("  implied = κ change the threshold-shift model implies from the neutral labels (tie if |implied| < 0.005).")
    if not us:
        print("  no round-5 records found")
    for u in us:
        df = u["rows"]
        mine = df[df.prompt_id.isin(u["wrappers"])]
        fin = mine.finish_reason.value_counts().to_dict() if "finish_reason" in mine else {}
        print(f"\n### {u['block']} {u['judge']} — {u['dataset']}")
        print(f"- 记录 {len(mine)} / {u['expected']}，改写 {mine.prompt_id.nunique()}，服务商 {sorted(set(mine.provider.astype(str)))}，finish_reason {fin}，记录花费 {mine.cost.sum():.2f} 美元")
        if u["value"] == "fine":
            v = mine.fine.dropna()
            off = float((~v.isin(FINE[u["fmt"]]["anchors"])).mean()) if len(v) else float("nan")
            print(f"- 细分回答（{u['fmt']}）：可解析 {mine.fine.notna().mean():.4f}；不同取值 {v.nunique()} 个；不在锚点上的比例 {off:.3f}；"
                  f"分位数 10/25/50/75/90 = {'/'.join(f'{np.percentile(v, q):g}' for q in (10, 25, 50, 75, 90))}")
        if "earlier" in u:
            e = u["earlier"]
            eo, wo = e[e.parse_ok & e.score.notna()], df[(df.politeness_level == 3) & df.parse_ok & df.score.notna()]
            if len(eo) and len(wo):
                print(f"- 中性档均分：同周 {wo.score.astype(float).mean():.4f}（{len(wo)} 条），主表（九月）{eo.score.astype(float).mean():.4f}（{len(eo)} 条），差 {wo.score.astype(float).mean() - eo.score.astype(float).mean():+.4f}")
        if "has_lp" in mine and mine.has_lp.any():
            print(f"- token 概率：有返回 {mine.has_lp.mean():.4f}；能算出期望等级 {mine.egrade.notna().mean():.4f}；最大概率的均值 {mine.pmax.mean():.3f}；"
                  f"期望等级与所给等级之差的均值 {float((mine.egrade - pd.to_numeric(mine.score, errors='coerce')).mean()):+.4f}")
        failures(mine, df)
        r = blind(u)
        if not r["conditions"]:
            print(f"- {r.get('note', '没有可读的条件')}")
            continue
        print(f"- Δ = {r['delta']:+.4f}（参照档均分 {r['ref_mean']:.4f} − 人工均分 {r['human']:.4f}）")
        for name, c in r["conditions"].items():
            tie = "tie" if abs(c["implied"]) < TIE else ("+" if c["implied"] > 0 else "−")
            extra = "".join(f"，{k.replace('_drift', '')} 均值漂移 {v:+.3f}" for k, v in c.items() if k.endswith("_drift"))
            print(f"- {name}: 记录 {c['records']}，改写 {c['wrappers']}，parse_ok {c['parse_ok']:.4f}，均分 {c['mean']:.4f}，D={c['drift']:+.4f}{extra}，"
                  f"分布 {'/'.join(f'{v:.3f}' for v in c['dist'])}；符号规则: {c['call']}；模型蕴含 Δκ={c['implied']:+.4f}（{tie}）")
    reread_round4(Path(args.data_dir), dict(x.split("=", 1) for x in args.qrels_file), agreement=False)


def cmd_pilot(args) -> None:
    """The trial of the two fine-grained formats: how many answers leave the anchors.  No human
    grade is read."""
    r5 = load_raw(Path(args.data_dir) / "round5")
    x = r5[r5.prompt_id.isin(rc5.PILOT_WRAPPERS)]
    print("ROUND-5 TRIAL of the fine-grained answer formats (registered rule: a format passes for a judge when at least "
          f"{PILOT_MIN_OFF:.0%} of its parsable answers are off the anchors and at least {PILOT_MIN_DISTINCT} distinct values occur)")
    for judge in (GEM, GPT):
        best = None
        for fmt in ("d30", "p100"):
            g = x[(x.model_id == judge) & x.prompt_id.str.endswith(fmt)]
            v = g.raw_output.map(lambda t: fine_value(t, fmt)).dropna()
            if g.empty:
                print(f"  {short(judge)} {fmt}: no trial records")
                continue
            off = float((~v.isin(FINE[fmt]["anchors"])).mean()) if len(v) else 0.0
            ok = off >= PILOT_MIN_OFF and v.nunique() >= PILOT_MIN_DISTINCT
            print(f"  {short(judge)} {fmt}: answers {len(g)}, parsable {len(v)}, distinct {v.nunique()}, off the anchors {off:.3f} → {'PASS' if ok else 'FAIL'}；values {sorted(v.tolist())}")
            if ok and (best is None or off > best[1]):
                best = (fmt, off)
        print(f"  {short(judge)}: " + (f"format {best[0]} is used (block B1{best[0][0]})" if best else "no format passes; no continuous score for this judge"))


# ───────────────────────────── Step C ─────────────────────────────

def auc_binary(score: np.ndarray, pos: np.ndarray) -> float:
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def level_auc(df: pd.DataFrame, col: str, rng=None, boot: int = 0) -> dict:
    """level -> (mean over wrappers of the AUC of the pair-mean score, wrapper values, bootstrap
    draws over queries).  Relevant = human grade >= 2."""
    x = df[df[col].notna()].copy()
    x[col] = pd.to_numeric(x[col], errors="coerce")
    pm = x.groupby(["qid", "docid", "prompt_id"], sort=False).agg(s=(col, "mean"), h=("human", "first"), level=("politeness_level", "first")).reset_index()
    out = {}
    qids = pm.qid.unique()
    draws = [rng.integers(0, len(qids), len(qids)) for _ in range(boot)] if boot else []
    qpos = {q: np.flatnonzero((pm.qid == q).to_numpy()) for q in qids} if boot else {}
    for lvl, g in pm.groupby("level"):
        vals, bs = [], np.zeros(boot)
        for p, w in g.groupby("prompt_id"):
            vals.append(auc_binary(w.s.to_numpy(dtype=float), w.h.to_numpy() >= 2))
        for b, d in enumerate(draws):
            idx = np.concatenate([qpos[qids[i]] for i in d])
            sub = pm.iloc[idx]
            sub = sub[sub.level == lvl]
            bs[b] = np.mean([auc_binary(w.s.to_numpy(dtype=float), w.h.to_numpy() >= 2) for _, w in sub.groupby("prompt_id")])
        out[int(lvl)] = {"auc": float(np.mean(vals)), "wrappers": vals, "draws": bs}
    return out


def cmd_stepc(args) -> None:
    pred = (REPO / "paper" / "PREDICTIONS.md").read_text(encoding="utf-8") if getattr(args, "pred", None) is None else args.pred
    if not rc5.has_heading(pred, STEP_B_HEADING):
        sys.exit(f"STOP: '{STEP_B_HEADING}' is not in paper/PREDICTIONS.md. Register Step B first.")
    us = units(Path(args.data_dir), dict(x.split("=", 1) for x in args.qrels_file))
    rng = np.random.default_rng(SEED)
    print("ROUND-5 STEP C  κ = mean of the wrapper kappas (linear weights); dk = κ(condition) − κ(reference);")
    print("  AUC of the pair-mean score against human relevance (grade >= 2); z: query bootstrap and wrapper variation.")
    res = []
    for u in us:
        df, ref = u["rows"], u["ref"]
        r = blind(u)
        if not r["conditions"]:
            continue
        vk = r3.variant_kappas(df)
        lvl = df.drop_duplicates("prompt_id").set_index("prompt_id").politeness_level.astype(int)
        kap = {c: float(np.mean([k for p, k in vk.items() if lvl[p] == c and np.isfinite(k)])) for c in sorted(set(lvl)) if any(lvl[p] == c for p in vk)}
        cols = [c for c in (u["value"], u.get("value2")) if c]
        aucs = {c: level_auc(df, c, rng, BOOT) for c in dict.fromkeys(cols + ["score"])}
        trial = int(df.prompt_id.isin(u["wrappers"]).sum()) < u["expected"]          # only the trial's records: shown, never counted in a verdict
        print(f"\n### {u['block']} {u['judge']} — {u['dataset']}   κ(ref) = {kap[ref]:.4f}   Δ = {r['delta']:+.4f}   "
              + "  ".join(f"AUC[{c}](ref) = {a[ref]['auc']:.4f}" for c, a in aucs.items() if ref in a)
              + ("   （只有试验的记录，不进判定）" if trial else ""))
        for code, name in u["names"].items():
            if code == ref or name not in r["conditions"] or code not in kap:
                continue
            c = r["conditions"][name]
            dk = kap[code] - kap[ref]
            obs = "tie" if abs(dk) < TIE else ("up" if dk > 0 else "down")
            sign = "n/a" if c["call"] == "no call" else ("tie" if obs == "tie" else ("HIT" if obs == c["call"] else "MISS"))
            row = {"block": u["block"], "judge": u["judge"], "dataset": u["dataset"], "cond": name, "drift": c["drift"], "dk": dk, "implied": c["implied"], "call": c["call"], "sign": sign, "trial": trial}
            txt = ""
            for col, a in aucs.items():
                if code in a and ref in a:
                    d = a[code]["auc"] - a[ref]["auc"]
                    sd = np.sqrt(np.mean([np.var(a[k]["wrappers"], ddof=1) for k in (code, ref) if len(a[k]["wrappers"]) > 1] or [0.0]))
                    se = np.sqrt(np.var(a[code]["draws"] - a[ref]["draws"], ddof=1) + sd ** 2 * (1 / len(a[code]["wrappers"]) + 1 / len(a[ref]["wrappers"])))
                    row[f"dauc_{col}"], row[f"dauc_{col}_z"] = float(d), float(d / se) if se > 0 else float("nan")
                    txt += f"  ΔAUC[{col}]={d:+.4f} (z {row[f'dauc_{col}_z']:+.1f})"
            for k, v in c.items():
                if k.endswith("_drift"):
                    row[k] = v
            res.append(row)
            print(f"- {name}: D={c['drift']:+.4f}  κ={kap[code]:.4f}  dk={dk:+.4f} ({obs})  符号规则 {c['call']} → {sign}；模型蕴含 {c['implied']:+.4f}，差 {dk - c['implied']:+.4f}；{txt}")
    aside = [r for r in res if "(without " in r["block"]]
    if aside:
        print("\n异常改写的敏感性（主读数保留该改写；右边是剔除后的读数，不进入判定计数）：")
        for a in aside:
            m = next((r for r in res if r["block"] == a["block"].split(" (without ")[0] and (r["judge"], r["dataset"], r["cond"]) == (a["judge"], a["dataset"], a["cond"])), None)
            if m and (abs(m["dk"] - a["dk"]) > 1e-9 or m["sign"] != a["sign"]):
                print(f"- {short(a['judge'])} {a['dataset']} {a['cond']}: D {m['drift']:+.4f} / {a['drift']:+.4f}，dk {m['dk']:+.4f} / {a['dk']:+.4f}，符号规则 {m['call']}→{m['sign']} / {a['call']}→{a['sign']}"
                      + ("  ← 判定不同" if m["sign"] != a["sign"] else ""))
    verdicts(res)
    prov = provider_report(Path(args.data_dir), dict(x.split("=", 1) for x in args.qrels_file))
    again = reread_round4(Path(args.data_dir), dict(x.split("=", 1) for x in args.qrels_file), agreement=True)
    if args.json:
        Path(args.json).write_text(json.dumps({"cells": res, "providers": prov, "round4_reread": again}, indent=1, default=float), encoding="utf-8")
        print(f"\nwrote {args.json}")


def provider_report(data_dir: Path, qrels_files: dict) -> list:
    """Report only (no prediction): the two DeepSeek judges at two providers in the same weeks.
    Cohere: block B2.  SiliconFlow: the round-4 subtree for deepseek-v4-flash (L1, L3, L5), block
    B3b for deepseek-v4.1-flash (L3)."""
    out = []
    co_dir, r5_dir = data_dir / "round5_cohere", data_dir / "round5"
    if not co_dir.exists():
        return out
    co = load_raw(co_dir)
    r5 = load_raw(r5_dir) if r5_dir.exists() else co.iloc[0:0]
    print("\n两个服务商（只报告，无预测）：Cohere 对 SiliconFlow，同一批 pair、同样的包装")
    for judge in (V41, V4):
        for ds in ("dl21", "antique"):
            pairs = rc5.pairs_file(data_dir, "B2", judge, ds)
            a = co[(co.model_id == judge) & (co.dataset == ds)]
            b = baseline(data_dir, judge, ds, (1, 3, 5)) if judge == V4 else r5[(r5.model_id == judge) & (r5.dataset == ds) & r5.prompt_id.isin(rc5.L3)]
            if a.empty or b.empty:
                continue
            a, b = with_human(a, ds, data_dir, qrels_files, pairs), with_human(b, ds, data_dir, qrels_files, pairs)
            ka, kb = r3.variant_kappas(a), r3.variant_kappas(b)
            for lvl in sorted(set(a.politeness_level) & set(b.politeness_level)):
                x, y = a[a.politeness_level == lvl], b[b.politeness_level == lvl]
                xo, yo = x[x.parse_ok & x.score.notna()], y[y.parse_ok & y.score.notna()]
                m = xo.merge(yo, on=["prompt_id", "qid", "docid", "run"], suffixes=("", "_b"))
                ids = sorted(set(x.prompt_id) & set(y.prompt_id))
                row = {"judge": judge, "dataset": ds, "level": int(lvl), "mean_cohere": float(xo.score.astype(float).mean()), "mean_sf": float(yo.score.astype(float).mean()),
                       "kappa_cohere": float(np.mean([ka[p] for p in ids])), "kappa_sf": float(np.mean([kb[p] for p in ids])),
                       "auc_cohere": level_auc(x, "score")[int(lvl)]["auc"], "auc_sf": level_auc(y, "score")[int(lvl)]["auc"],
                       "same_score": float((m.score.astype(float) == m.score_b.astype(float)).mean()) if len(m) else float("nan"), "n": int(len(m))}
                out.append(row)
                print(f"- {short(judge)} {ds} L{lvl}: 均分 {row['mean_cohere']:.4f} / {row['mean_sf']:.4f}（差 {row['mean_cohere'] - row['mean_sf']:+.4f}）  κ {row['kappa_cohere']:.4f} / {row['kappa_sf']:.4f}  "
                      f"AUC {row['auc_cohere']:.4f} / {row['auc_sf']:.4f}  同一记录键上分数相同 {row['same_score']:.4f}（{row['n']} 条）")
    return out


def verdicts(res: list) -> None:
    """The registered predictions P1-P13 read off the Step C rows."""
    sel = lambda b, **kw: [r for r in res if r["block"] == b and all(r.get(k) == v for k, v in kw.items())]
    print("\n登记预测的判定：")
    b1 = [r for r in sel("B1d") + sel("B1p") if not r.get("trial")]        # the cells collected in full; a cell holding only the trial's records is not a test
    if b1:
        tie = {"B1d": 0.02, "B1p": 0.67}
        calls = [r for r in b1 if (r["judge"], r["dataset"], r["cond"]) in P1_CELLS]
        shown = "，".join(f"{short(r['judge'])} {r['dataset']} {r['cond']} {r.get('fine_drift', float('nan')):+.3f}" for r in b1)
        if calls:
            print(f"P1′（细分分数在漂移达到 0.02 的格里低于中性）: {sum(r.get('fine_drift', np.nan) <= -tie[r['block']] for r in calls)} / {len(calls)}；{shown}")
        else:
            print(f"P1′（细分分数在漂移达到 0.02 的格里低于中性）: 未检验（登记的那一格没有正式采集）；只报告: {shown}")
        l5 = [r for r in b1 if r["cond"] == "L5"]
        print(f"P2′a（L5 的 |ΔAUC| ≤ {AUC_BAND}）: {sum(abs(r.get('dauc_fine', np.nan)) <= AUC_BAND for r in l5)} / {len(l5)}")
        for judge, ds, kind in P2B:
            r = [x for x in b1 if x["judge"] == judge and x["dataset"] == ds and x["cond"] == "L1"]
            if r:
                d, z = r[0].get("dauc_fine", float("nan")), r[0].get("dauc_fine_z", float("nan"))
                okv = abs(d) <= AUC_BAND if kind == "flat" else d < 0
                print(f"P2′b {short(judge)} {ds} L1（预测 {'不变' if kind == 'flat' else '下降'}）: ΔAUC {d:+.4f}（z {z:+.1f}）→ {'中' if okv else '未中'}")
            else:
                print(f"P2′b {short(judge)} {ds} L1（预测 {'不变' if kind == 'flat' else '下降'}）: 未检验（没有正式采集）")
        cut = [r for r in b1 if r["call"] != "no call"]
        print(f"P3′（切回四级后的符号规则）: 出手 {len(cut)}，命中 {sum(r['sign'] == 'HIT' for r in cut)}，未中 {sum(r['sign'] == 'MISS' for r in cut)}，tie {sum(r['sign'] == 'tie' for r in cut)}")
    b2 = sel("B2")
    if b2:
        calls = [r for r in b2 if (r["judge"], r["dataset"], r["cond"]) in P4_CELLS]
        print(f"P4（换服务商后漂移同号）: {sum(r['drift'] < 0 for r in calls)} / {len(calls)}；期望等级的 ΔAUC（L5）在带内: "
              f"{sum(abs(r.get('dauc_egrade', np.nan)) <= AUC_BAND for r in b2 if r['cond'] == 'L5')} / {sum(1 for r in b2 if r['cond'] == 'L5')}")
    b3 = sel("B3")
    if b3:
        for ds in ("dl21",):
            for judge in (V41, V4):
                g = {r["cond"]: r for r in b3 if r["judge"] == judge and r["dataset"] == ds}
                if {"SB", "NX", "stripped"} <= set(g):
                    t = g["stripped"]["drift"]
                    print(f"P5 {short(judge)} {ds}: D(stripped) {t:+.4f}；D(SB) {g['SB']['drift']:+.4f}（{g['SB']['drift'] / t:.2f} 倍，预测 ≥ 0.5 → {'中' if g['SB']['drift'] / t >= 0.5 else '未中'}）；"
                          f"D(NX) {g['NX']['drift']:+.4f}（{g['NX']['drift'] / t:.2f} 倍，预测 < 0.5 → {'中' if g['NX']['drift'] / t < 0.5 else '未中'}）；D(SX) {g.get('SX', {}).get('drift', float('nan')):+.4f}")
        for name in ("PE", "OF"):
            v = [r for r in b3 if r["cond"] == name]
            print(f"P6 {name}（|D| < 0.03）: {sum(abs(r['drift']) < 0.03 for r in v)} / {len(v)}；" + "，".join(f"{r['drift']:+.3f}" for r in v))
        new = [r for r in b3 if r["cond"] in COND.values()]
        both = [r for r in new if abs(r["dk"]) >= TIE and abs(r["implied"]) >= TIE]
        calls = [r for r in new if r["call"] != "no call"]
        print(f"P7 符号规则: 出手 {len(calls)}，命中 {sum(r['sign'] == 'HIT' for r in calls)}，未中 {sum(r['sign'] == 'MISS' for r in calls)}；"
              f"模型: 非 tie 格同号 {sum(np.sign(r['dk']) == np.sign(r['implied']) for r in both)}/{len(both)}，|观测 − 蕴含| 中位数 {np.median([abs(r['dk'] - r['implied']) for r in new]):.4f}")
    b4 = sel("B4")
    if b4:
        lo, hi, ti = [r for r in b4 if r["cond"] == "low"], [r for r in b4 if r["cond"] == "high"], [r for r in b4 if r["cond"] == "stripped"]
        print(f"P8（旗舰：low 降、high 升）: {sum(r['drift'] < 0 for r in lo) + sum(r['drift'] > 0 for r in hi)} / {len(lo) + len(hi)}；"
              f"P9（|D(stripped)| < 0.03）: {sum(abs(r['drift']) < 0.03 for r in ti)} / {len(ti)}")
    b5 = sel("B5")
    if b5:
        calls = [r for r in b5 if r["call"] != "no call"]
        both = [r for r in b5 if abs(r["dk"]) >= TIE and abs(r["implied"]) >= TIE]
        print(f"P11 符号规则: 出手 {len(calls)}，命中 {sum(r['sign'] == 'HIT' for r in calls)}，未中 {sum(r['sign'] == 'MISS' for r in calls)}，tie {sum(r['sign'] == 'tie' for r in calls)}；"
              f"P12 模型: 同号 {sum(np.sign(r['dk']) == np.sign(r['implied']) for r in both)}/{len(both)}，中位误差 {np.median([abs(r['dk'] - r['implied']) for r in b5]):.4f}；"
              f"P13（期望等级的 |ΔAUC| ≤ {AUC_BAND}，L2/L4/L5）: {sum(abs(r.get('dauc_egrade', np.nan)) <= AUC_BAND for r in b5 if r['cond'] in ('L2', 'L4', 'L5'))} / {sum(1 for r in b5 if r['cond'] in ('L2', 'L4', 'L5'))}")


# cells named in the registration (drift of at least 0.02 on the four-grade answer, all toward lower grades)
P1_CELLS = {(GEM, "dl21", "L1")}                       # the fine-grained blocks: the one cell of their judges with a four-grade drift of 0.02
P2B = ((GEM, "dl21", "flat"), (GPT, "dl21", "down"))
P4_CELLS = {(V41, "dl21", "L1"), (V41, "dl21", "L5"), (V41, "antique", "L1"), (V4, "dl21", "L1"), (V4, "dl21", "L5"), (V4, "antique", "L5")}


# ───────────────────────────── selftest ─────────────────────────────

def selftest() -> None:
    n_ok = 0

    def check(cond, label):
        nonlocal n_ok
        if not cond:
            sys.exit(f"SELFTEST FAILED: {label}")
        n_ok += 1
        print(f"  ok  {label}")

    check(parse100('{"score": 67}') == 67.0 and parse100('{"score": 12.5}') == 12.5 and parse100("  40 ") == 40.0 and parse100('{"score": 140}') is None
          and parse100("high") is None and parse100(None) is None and parse100('Sure. {"score": "80"}') == 80.0,
          "0-100 answers: the JSON score or a bare number; out of range or missing is None")
    check([recut(v) for v in (0, 16, 17, 33, 49.9, 50, 67, 83, 84, 100)] == [0, 0, 1, 1, 1, 2, 2, 2, 3, 3] and np.isnan(recut(None)),
          "the 0-100 score is cut into four grades at 16.5, 50 and 83.5")
    check(fine_value('{"score": 1.4}', "d30") == 1.4 and fine_value('{"score": 3.5}', "d30") is None and fine_value('```json\n{"score": 72}\n```', "p100") == 72.0
          and [regrade(v, "d30") for v in (0.4, 0.5, 1.4, 1.5, 2.49, 2.5, 3.0)] == [0, 1, 1, 2, 2, 3, 3] and regrade(72.0, "p100") == 2 and np.isnan(regrade(None, "d30")),
          "fine-grained answers: a decimal grade is rounded to a grade, a 0-100 score is cut at 16.5 / 50 / 83.5")
    glp = [{"pos": 3, "token": " 2", "logprob": np.log(0.6), "top": [[" 2", np.log(0.6)], [" 1", np.log(0.3)], [" 3", np.log(0.05)], ["two", np.log(0.05)]]}]
    e, pm = expected_grade(glp)
    check(abs(e - (2 * 0.6 + 1 * 0.3 + 3 * 0.05) / 0.95) < 1e-12 and abs(pm - 0.6 / 0.95) < 1e-12 and expected_grade(None) == (None, None)
          and abs(expected_grade([{"token": "1", "logprob": -0.1, "top": []}])[0] - 1.0) < 1e-12
          and abs(expected_grade([{"token": "3", "logprob": -0.01, "top": [["3", -0.01]]}] + glp, 2)[0] - e) < 1e-12 and expected_grade(glp + [{"token": "3", "logprob": -0.01, "top": [["3", -0.01]]}], 2) == (None, None)
          and expected_grade(glp, 2)[0] == e and expected_grade(glp, 1) == (None, None),
          "expected grade: probabilities of the four digits at the grade token, renormalised; the token alone when no alternatives are given")
    rng = np.random.default_rng(2)
    s, pos = rng.normal(0, 1, 300), rng.random(300) < 0.4
    s[pos] += 1
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in s[pos] for b in s[~pos]])
    check(abs(auc_binary(s, pos) - brute) < 1e-12 and abs(auc_binary(np.round(s), pos) - np.mean([(a > b) + 0.5 * (a == b) for a in np.round(s[pos]) for b in np.round(s[~pos])])) < 1e-12,
          "AUC equals the pairwise definition, ties one half")

    rows = []
    cut = {13: 0.0, 11: 0.35, 15: 0.15}
    for q in range(60):
        for c in range(10):
            h = int(rng.integers(0, 4))
            lat = h + rng.normal(0, 0.7) + 0.4
            for code, cc in cut.items():
                for letter in "abc":
                    for run in (1, 2):
                        v = float(np.clip(np.round((lat - cc + rng.normal(0, 0.25)) * 33.3 / 5) * 5, 0, 100))
                        rows.append((V41, "SiliconFlow", f"L{code - 10}_{letter}_c100", code, "dl21", str(q), f"d{c}", run, recut(v), True, v, h))
    df = pd.DataFrame(rows, columns="model_id provider prompt_id politeness_level dataset qid docid run score parse_ok s100 human".split())
    u = {"block": "B1", "judge": V41, "dataset": "dl21", "ref": 13, "value": "s100", "names": C100_LEVEL, "rows": df}
    r = blind(u)
    c1 = r["conditions"]["L1"]
    check(r["delta"] > 0.2 and c1["drift"] < -0.1 and c1["s100_drift"] < -5 and c1["call"] == "up" and c1["implied"] > TIE and abs(r["conditions"]["L5"]["drift"]) < abs(c1["drift"]),
          "synthetic lenient judge on the 0-100 answer: the stricter level lowers the score, the sign rule calls a rise and the model implies one")
    scr = df.copy()
    other = (scr.politeness_level != 13).to_numpy()
    scr.loc[other, "human"] = rng.permutation(scr.loc[other, "human"].to_numpy())
    r2 = blind({**u, "rows": scr})
    check(json.dumps(r, sort_keys=True, default=float) == json.dumps(r2, sort_keys=True, default=float),
          "Step A is blind: scrambling the human grades of every non-reference row changes nothing in its readings")
    a = level_auc(df, "s100", np.random.default_rng(1), 20)
    check(abs(a[11]["auc"] - a[13]["auc"]) < 0.02 and a[13]["auc"] > 0.8 and len(a[13]["wrappers"]) == 3 and a[11]["draws"].shape == (20,),
          "a pure threshold shift leaves the AUC of the 0-100 score within 0.02 on the synthetic judge")
    refused = []
    for text in ("nothing here\n", f'Step C waits for the entry titled "{STEP_B_HEADING}".\n  {STEP_B_HEADING}\n'):
        try:
            cmd_stepc(argparse.Namespace(data_dir=".", qrels_file=[], json=None, pred=text))
            refused.append(False)
        except SystemExit as e:
            refused.append("Register Step B first" in str(e))
    check(refused == [True, True] and rc5.has_heading(f"x\n{STEP_B_HEADING} — y\n", STEP_B_HEADING),
          "Step C refuses without the Step B heading, and also when the heading is only quoted in a sentence")

    # the fine-grained verdicts read the cells collected in full; a cell that holds only the trial's records is shown, not counted
    import contextlib, io
    mk = lambda block, judge, cond, trial, **kw: {"block": block, "judge": judge, "dataset": "dl21", "cond": cond, "drift": -0.05, "dk": 0.001, "implied": 0.01, "call": "up", "sign": "tie", "trial": trial, **kw}
    rows = [mk("B1p", GEM, "L1", True, fine_drift=-6.85, dauc_fine=0.0625, sign="MISS"), mk("B1d", GPT, "L1", True, fine_drift=0.01, dauc_fine=0.0, call="no call", sign="n/a"),
            mk("B1p", GPT, "L1", False, fine_drift=-1.6, dauc_fine=-0.0064, dauc_fine_z=-1.9), mk("B1p", GPT, "L5", False, fine_drift=-0.4, dauc_fine=-0.0039, dauc_fine_z=-1.6)]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        verdicts(rows)
    out = buf.getvalue()
    check("P1′" in out and "未检验" in out.split("P1′")[1].splitlines()[0] and f"P2′b {short(GEM)} dl21 L1（预测 不变）: 未检验" in out
          and f"P2′b {short(GPT)} dl21 L1（预测 下降）: ΔAUC -0.0064（z -1.9）→ 中" in out and "P2′a（L5 的 |ΔAUC| ≤ 0.01）: 1 / 1" in out
          and "出手 2，命中 0，未中 0，tie 2" in out,
          "the fine-grained verdicts leave out the cells that hold only the trial's records")
    print(f"selftest: {n_ok} checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stepa", "stepc", "pilot"):
        sp = sub.add_parser(name)
        sp.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
        sp.add_argument("--qrels-file", action="append", default=[], metavar="DATASET=PATH")
        if name == "stepc":
            sp.add_argument("--json", default=None)
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "selftest":
        selftest()
        return
    os.chdir(REPO)
    os.environ["DATA_DIR"] = str(args.data_dir)
    {"stepa": cmd_stepa, "stepc": cmd_stepc, "pilot": cmd_pilot}[args.cmd](args)


if __name__ == "__main__":
    main()
