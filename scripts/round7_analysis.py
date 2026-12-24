#!/usr/bin/env python3
"""Round 7: TREC-COVID with token probabilities (three judges, fifteen tone wrappers).

Registered in paper/PREDICTIONS.md under "# Round 7 预登记".  The assessors' grades are 0-2 and a
pair is relevant when its grade is 1 or more.  The judge's four grades are read in two ways,
registered side by side:

    primary   relevant when the judge's grade is 2 or more (the primary fold of round 3: 0,1,2,3 -> 0,0,1,2)
    robust    relevant when the judge's grade is 1 or more (the robust fold:            0,1,2,3 -> 0,1,1,2)

    stepa     blind: counts, providers, parsing, token probabilities, mean grades, Delta and D under
              both folds, the call of the sign rule, the share judged relevant against the share the
              assessors found relevant.  No grade of a pair is compared with the label of that pair.
    stepc     refuses until "# Round 7 Step B 登记" is a line of paper/PREDICTIONS.md.
              [K] kappa by tone level under both folds (three levels, linear weights, mean of the
                  three wrappers of a level) against the calls of the sign rule
              [L] the comparison of levers of round 5 (round5_adjust, round5_checks) under both
                  readings: a setting chosen on 200 labelled pairs of one half of the queries, scored
                  on the other half, 500 splits; intervals from resampling the queries
              [T] the registered readings T1-T5
    selftest

The levers are computed by the functions of round 5 as they are: the assessors' grade plus one, and
under the robust reading the judge's grade and expected grade plus one, make "grade 2 or more" of
those functions the relevant set of each reading.  A cut on the expected grade is chosen from the
labelled pairs and does not depend on the reading; the neutral judge and the choice of a wrapper do.

    python scripts/round7_analysis.py stepa --data-dir $DATA_DIR
    python scripts/round7_analysis.py stepc --data-dir $DATA_DIR [--json OUT] [--boot 400] [--inner 30]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import round5_adjust as adj  # noqa: E402
import round5_checks as ck  # noqa: E402

SUBTREE, DATASET, PAIRS_NAME = "round7", "treccovid", "pairs_treccovid.jsonl"
STEP_B_HEADING = "# Round 7 Step B 登记"
JUDGES = {"qwen/qwen3.7-plus": "Alibaba", "deepseek/deepseek-v4-flash": "Cohere", "deepseek/deepseek-v4.1-flash": "Cohere"}
EXPECTED = 2000 * 15 * 2
FOLD = {"primary": (0, 0, 1, 2), "robust": (0, 1, 1, 2)}
JREL = {"primary": 2, "robust": 1}          # the judge's grade from which a pair counts as relevant
HREL = 1                                    # the assessors' grade from which a pair is relevant
STRICT, LENIENT = 0.90, 1.10
D_MIN, DELTA_MIN, TIE = 0.02, 0.01, 0.005
N = ck.N
E1, PREV, P2, COMBO = ck.E1, ck.PREV, ck.P2, ck.COMBO
BOOT_SEED = adj.SEED + 7
T3_BOUND, T4_BAND, T5_BAND = 0.15, 0.03, 0.03


def short(j: str) -> str:
    return j.split("/")[-1]


# ───────────────────────────── loading ─────────────────────────────

def grade_dist(glp, score):
    """Probabilities of the four grades at the answer's grade token, as round5_analysis.expected_grade
    reads them: the last grade token written, which must be the parsed answer; its alternatives that
    are digits 0-3, renormalised; the token's own probability if no alternative is a digit."""
    if not glp or score is None:
        return None
    at = glp[-1]
    if str(at.get("token", "")).strip() != str(score).strip():
        return None
    p = np.zeros(4)
    for tok, lp in at.get("top") or []:
        t = str(tok).strip()
        if t in ("0", "1", "2", "3") and lp is not None:
            p[int(t)] += float(np.exp(lp))
    if p.sum() <= 0:
        t, lp = str(at.get("token", "")).strip(), at.get("logprob")
        if t in ("0", "1", "2", "3") and lp is not None:
            p[int(t)] = float(np.exp(lp))
    return p / p.sum() if p.sum() > 0 else None


def record_row(r: dict) -> dict:
    ok = bool(r.get("parse_ok")) and r.get("score") is not None
    p = grade_dist(r.get("grade_logprobs"), int(r["score"])) if ok else None
    return {"model_id": r["model_id"], "provider": str(r.get("provider")), "prompt_id": r["prompt_id"], "level": int(r["politeness_level"]), "dataset": r.get("dataset"),
            "qid": str(r["qid"]), "docid": str(r["docid"]), "run": int(r["run"]), "score": r.get("score") if ok else None, "parse_ok": ok,
            "finish_reason": r.get("finish_reason"), "cost": float((r.get("usage") or {}).get("cost") or 0.0), "out_len": len(str(r.get("raw_output") or "")),
            "has_lp": r.get("grade_logprobs") is not None,
            "egrade": float(p @ np.arange(4)) if p is not None else np.nan, "pmax": float(p.max()) if p is not None else np.nan,
            "p_ge1": float(1 - p[0]) if p is not None else np.nan, "p_ge2": float(p[2] + p[3]) if p is not None else np.nan}


def load(data_dir: Path) -> pd.DataFrame:
    rows = []
    for fp in sorted((data_dir / SUBTREE).glob("raw/*/*__run*.jsonl")):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(record_row(json.loads(line)))
                except json.JSONDecodeError:
                    continue
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit(f"ERROR: no records under {data_dir / SUBTREE}.")
    df = df[(df.dataset == DATASET) & df.model_id.isin(JUDGES)].drop_duplicates(subset=["model_id", "prompt_id", "qid", "docid", "run"], keep="first")
    with open(data_dir / "inputs" / PAIRS_NAME, encoding="utf-8") as f:
        rel = {(str(p["qid"]), str(p["docid"])): int(p["rel"]) for p in map(json.loads, f)}
    keys = list(zip(df.qid, df.docid))
    df = df[[k in rel for k in keys]].copy()
    df["human"] = [rel[k] for k in zip(df.qid, df.docid)]
    return df


# ───────────────────────────── blind readings ─────────────────────────────

def sign_call(delta: float, drift: float) -> str:
    """Direction of kappa against the neutral level by the sign rule: up when the drift moves the mean toward the assessors'."""
    if abs(drift) < D_MIN or abs(delta) < DELTA_MIN:
        return "no call"
    return "up" if abs(delta + drift) < abs(delta) else "down"


def blind(d: pd.DataFrame) -> dict:
    """One judge.  The assessors' grades enter through their mean and their relevant share only."""
    ok = d[d.parse_ok]
    human = d.drop_duplicates(["qid", "docid"]).human
    out = {"human_mean": float(human.mean()), "human_rel": float((human >= HREL).mean()), "folds": {}}
    for fold, m in FOLD.items():
        s = ok.score.astype(int).map(lambda v: m[v])
        mean = s.groupby(ok.level).mean()
        delta = float(mean[3] - out["human_mean"])
        rel3 = float((ok[ok.level == 3].score.astype(int) >= JREL[fold]).mean())
        ratio = rel3 / out["human_rel"]
        out["folds"][fold] = {"mean": {int(k): float(v) for k, v in mean.items()}, "delta": delta, "ratio": ratio,
                              "side": "strict" if ratio < STRICT else "lenient" if ratio > LENIENT else "near",
                              "D": {int(l): float(mean[l] - mean[3]) for l in mean.index if l != 3},
                              "call": {int(l): sign_call(delta, float(mean[l] - mean[3])) for l in mean.index if l != 3}}
    return out


def cmd_stepa(args) -> None:
    df = load(Path(args.data_dir))
    print("ROUND-7 STEP A (blind: no grade of a pair is compared with the label of that pair)")
    print("  folds of the judge's grade: primary 0,1,2,3 -> 0,0,1,2; robust 0,1,2,3 -> 0,1,1,2.  Delta = neutral mean - assessors' mean; D = level mean - neutral mean;")
    print("  call = sign rule (no call if |D| < 0.02 or |Delta| < 0.01).  ratio = share judged relevant at the neutral level / share the assessors found relevant.")
    for j, want in JUDGES.items():
        d = df[df.model_id == j]
        print(f"\n### {j} — {DATASET}")
        if d.empty:
            print("- 没有记录")
            continue
        fin = d.finish_reason.value_counts().to_dict()
        print(f"- 记录 {len(d)} / {EXPECTED}，改写 {d.prompt_id.nunique()}，服务商 {sorted(set(d.provider))}（登记的是 {want}），finish_reason {fin}，parse_ok {d.parse_ok.mean():.4f}，记录花费 {d.cost.sum():.2f} 美元")
        print(f"- token 概率：有返回 {d.has_lp.mean():.4f}；能算出期望等级 {d.egrade.notna().mean():.4f}；最大概率的均值 {d.pmax.mean():.3f}；"
              f"期望等级与所给等级之差的均值 {float((d.egrade - pd.to_numeric(d.score, errors='coerce')).mean()):+.4f}")
        ok = d[d.parse_ok]
        print("- 逐改写（记录 / parse_ok / 原始均分 / 回答长度中位数）：" + "；".join(
            f"{p} {len(g)} / {g.parse_ok.mean():.4f} / {pd.to_numeric(g.score, errors='coerce').mean():.3f} / {g.out_len.median():.0f}" for p, g in d.groupby("prompt_id")))
        print("- 原始四级分布（中性档）：" + "/".join(f"{v:.3f}" for v in np.bincount(ok[ok.level == 3].score.astype(int), minlength=4) / max(1, (ok.level == 3).sum())))
        b = blind(d)
        print(f"- 人工：均分 {b['human_mean']:.4f}（0–2），相关（≥ 1）的比例 {b['human_rel']:.4f}")
        for fold, r in b["folds"].items():
            print(f"- 折叠 {fold}：中性档均分 {r['mean'][3]:.4f}，Δ = {r['delta']:+.4f}；中性档判为相关的比例 / 人工相关的比例 = {r['ratio']:.3f}（{r['side']}）")
            print("  " + "；".join(f"L{l}: 均分 {r['mean'][l]:.4f}，D={r['D'][l]:+.4f}，符号规则 {r['call'][l]}" for l in sorted(r["D"])))


# ───────────────────────────── kappa by level ─────────────────────────────

def level_kappa(d: pd.DataFrame, fold: str) -> dict:
    """level -> mean over its wrappers of the linear-weighted kappa on the folded three-level scale."""
    from sklearn.metrics import cohen_kappa_score
    ok = d[d.parse_ok]
    m = FOLD[fold]
    out = {}
    for level, g in ok.groupby("level"):
        ks = [cohen_kappa_score(w.human.astype(int), w.score.astype(int).map(lambda v: m[v]), weights="linear", labels=[0, 1, 2]) for _, w in g.groupby("prompt_id")]
        out[int(level)] = float(np.mean(ks))
    return out


def outcome(call: str, dk: float) -> str:
    if call == "no call":
        return "no call"
    if abs(dk) < TIE:
        return "tie"
    return "hit" if (dk > 0) == (call == "up") else "miss"


# ───────────────────────────── units of the two readings ─────────────────────────────

def unit(d: pd.DataFrame, judge: str, reading: str) -> dict | None:
    """The unit of one judge under one reading, with what the further levers of round5_checks need."""
    shift = 2 - JREL[reading]
    t = pd.DataFrame({"prompt_id": d.prompt_id, "level": d.level.astype(int), "qid": d.qid, "docid": d.docid, "run": d.run.astype(int),
                      "grade": pd.to_numeric(d.score, errors="coerce").where(d.parse_ok) + shift, "human": d.human.astype(int) + (2 - HREL), "egrade": d.egrade + shift,
                      "prel": d[f"p_ge{JREL[reading]}"]})
    t["pair"] = t.qid + "\t" + t.docid
    neutral = sorted(t[t.level == 3].prompt_id.unique())
    if not neutral:
        return None
    one = t[t.prompt_id == neutral[0]]
    one = one[one.run == one.run.min()]
    lack = set(t.pair.unique()) - set(one[one.egrade.notna()].pair)             # pairs whose one neutral call has no expected grade
    t = t[~t.pair.isin(lack)]
    u = adj.make_unit(f"{short(judge)} | {DATASET} | {JUDGES.get(judge, '')}, {reading}", t.drop(columns=["pair", "prel"]))
    if u is None:
        return None
    u["no_expected_grade"] = len(lack)
    key = pd.Index(u["key"])
    prel = one.set_index("pair").prel.reindex(key).to_numpy().astype(float)
    eg = {}
    for w, g in t[t.egrade.notna()].groupby("prompt_id"):
        e = g[g.run == g.run.min()].groupby("pair").egrade.first().reindex(key).to_numpy().astype(float)
        if np.isfinite(e).all():
            eg[w] = e
    if E1 in u["knobs"] and np.isfinite(prel).all() and neutral[0] in eg:
        u["extra"] = {"p2": prel, "egrade_by_wrapper": eg, "neutral": set(neutral)}
    r = adj.confusion(u["knobs"]["none"]["R"], u["pos"])
    u["neutral_ratio"] = float(r[0][0])
    u["side"] = "strict" if u["neutral_ratio"] < STRICT else "lenient" if u["neutral_ratio"] > LENIENT else "near"
    return u


def resample(units: list, need: str, names: list, boot: int, inner: int, seed: int) -> dict:
    """Queries resampled with replacement, the same resample for every judge; a query drawn more than
    once stays in one half of a split.  {unit label: boot x levers x (distance from the need, overlap, F1, recall)},
    each the mean over `inner` splits of the held-out measure."""
    rng = np.random.default_rng(seed)
    queries = sorted(set().union(*[set(u["qid"]) for u in units]))
    where = [{q: np.flatnonzero(u["qid"] == q) for q in queries} for u in units]
    out = {u["label"]: [] for u in units}
    for b in range(boot):
        draw = rng.choice(len(queries), size=len(queries), replace=True)
        for u, w in zip(units, where):
            parts = [w[queries[q]] for q in draw]
            v = ck.restrict(u, np.concatenate(parts), np.concatenate([np.full(len(p), queries[q]) for q, p in zip(draw, parts)]))
            pos, acc = v["pos"], []
            for pool, ev in adj.splits(v["qid"], inner, seed + 1 + b):
                cal = pool[:N]
                if pos[cal].sum() <= 0 or pos[ev].sum() <= 0:
                    continue
                row = []
                for k in names:
                    m = ck.measures(ck.decide(v, k, need, cal, ev, pos), pos[ev])
                    row.append([ck.miss_of(need, m), m["overlap"], m["f1"], m["recall"]])
                acc.append(row)
            out[u["label"]].append(np.nanmean(acc, axis=0) if acc else np.full((len(names), 4), np.nan))
    return {k: np.array(v) for k, v in out.items()}


def interval(x: np.ndarray) -> list:
    x = x[np.isfinite(x)]
    return [float(np.mean(x)), float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def two_thirds(k: int, n: int) -> bool:
    return n >= 2 and k >= math.ceil(2 * n / 3)


def readings(res: dict) -> list:
    """The registered readings T1-T5 from the medians (`chosen`) and the intervals (`boot`) of both readings."""
    out = []
    g = lambda rd, u, need, lever: next((r for r in res[rd]["chosen"] if r["unit"] == u and r["need"] == need and r["lever"] == lever), None)
    col = {k: i for i, k in enumerate(res["levers"])}
    labels = {rd: [u["label"] for u in res[rd]["units"] if u["has_e1"]] for rd in res["readings"]}
    side = {rd: {u["label"]: u["side"] for u in res[rd]["units"]} for rd in res["readings"]}

    def diff(rd, u, a, b, measure):                    # interval of lever a minus lever b; measure 0 distance, 1 overlap
        arr = np.array(res[rd]["boot"]["align"][u])
        return interval(arr[:, col[a], measure] - arr[:, col[b], measure])

    strict = [u for u in labels["primary"] if side["primary"][u] == "strict"]
    t1 = []
    for u in strict:
        c, z = g("primary", u, "align", E1), g("primary", u, "align", "none")
        iv = diff("primary", u, E1, "none", 1)
        t1.append(c["miss"] < z["miss"] and c["overlap"] > z["overlap"] and c["f1"] > z["f1"] and c["recall"] > z["recall"] and iv[1] > 0)
        out.append(f"  T1 {u}: |ratio - 1| {z['miss']:.3f} -> {c['miss']:.3f}, overlap {z['overlap']:.3f} -> {c['overlap']:.3f}, F1 {z['f1']:.3f} -> {c['f1']:.3f}, recall {z['recall']:.3f} -> {c['recall']:.3f};"
                   f" overlap, cut - neutral {iv[0]:+.3f} [{iv[1]:+.3f}, {iv[2]:+.3f}]: {'holds' if t1[-1] else 'does not hold'}")
    out.append(f"T1 strict units under the primary reading: {len(strict)}; all four improve with the overlap interval above 0 in {sum(t1)}: "
               + ("NOT JUDGED (fewer than two strict units)" if len(strict) < 2 else "SUPPORTED" if two_thirds(sum(t1), len(strict)) else "NOT SUPPORTED"))

    lenient = [u for u in labels["robust"] if side["robust"][u] == "lenient"]
    t2a, t2b = [], []
    for u in lenient:
        c, z = g("robust", u, "align", E1), g("robust", u, "align", "none")
        im, io = diff("robust", u, "none", E1, 0), diff("robust", u, E1, "none", 1)
        t2a.append(c["miss"] < z["miss"] and im[1] > 0)
        t2b.append(not io[1] > 0)
        out.append(f"  T2 {u}: |ratio - 1| {z['miss']:.3f} -> {c['miss']:.3f}, neutral - cut {im[0]:+.3f} [{im[1]:+.3f}, {im[2]:+.3f}]; overlap {z['overlap']:.3f} -> {c['overlap']:.3f},"
                   f" cut - neutral {io[0]:+.3f} [{io[1]:+.3f}, {io[2]:+.3f}]")
    judged = len(lenient) >= 2
    out.append(f"T2 lenient units under the robust reading: {len(lenient)}; (a) the cut repairs the set size in {sum(t2a)}: "
               + ("NOT JUDGED" if not judged else "SUPPORTED" if two_thirds(sum(t2a), len(lenient)) else "NOT SUPPORTED")
               + f"; (b) the overlap does not rise (interval not above 0) in {sum(t2b)}: " + ("NOT JUDGED" if not judged else "SUPPORTED" if two_thirds(sum(t2b), len(lenient)) else "NOT SUPPORTED"))

    t3 = []
    for u in strict:
        c, t, z = g("primary", u, "align", E1), g("primary", u, "align", "tone"), g("primary", u, "align", "none")
        t3.append(t["miss"] > 0.5 * z["miss"] and c["miss"] < 0.5 * z["miss"])
        out.append(f"  T3 {u}: |ratio - 1| neutral {z['miss']:.3f}, tone {t['miss']:.3f}, cut {c['miss']:.3f}")
    pri = labels["primary"]
    if pri:
        pooled = np.mean([np.array(res["primary"]["boot"]["align"][u]) for u in pri], axis=0)
        iv = interval(pooled[:, col["tone"], 0] - pooled[:, col[E1], 0])
        small = sum(g("primary", u, "align", E1)["miss"] <= T3_BOUND for u in pri)
        out.append(f"T3 primary reading: tone removes less than half and the cut more than half in {sum(t3)} of {len(strict)} strict units; mean over {len(pri)} judges of tone - cut {iv[0]:+.3f} [{iv[1]:+.3f}, {iv[2]:+.3f}];"
                   f" |ratio - 1| of the cut at most {T3_BOUND} in {small} of {len(pri)}: "
                   + ("NOT JUDGED (fewer than two strict units)" if len(strict) < 2 else "SUPPORTED" if two_thirds(sum(t3), len(strict)) and iv[1] > 0 and small >= 2 else "NOT SUPPORTED"))
        hit = lambda r: r is not None and abs(r["recall"] - adj.TARGET_RECALL) <= T4_BAND
        cut, tone = sum(hit(g("primary", u, "recall", E1)) for u in pri), sum(hit(g("primary", u, "recall", "tone")) for u in pri)
        out.append(f"T4 recall need, held-out recall within {T4_BAND} of {adj.TARGET_RECALL}: the cut {cut} of {len(pri)}, the choice of tone (primary reading) {tone} of {len(pri)}: "
                   + ("SUPPORTED" if cut >= 2 and tone <= 1 else "NOT SUPPORTED"))
        gap = [abs(g("primary", u, "align", PREV)["miss"] - g("primary", u, "align", E1)["miss"]) for u in pri if g("primary", u, "align", PREV)]
        out.append(f"T5 the prevalence cut within {T5_BAND} of the fitted cut on |ratio - 1|: {sum(x <= T5_BAND for x in gap)} of {len(gap)} (differences {', '.join(f'{x:.3f}' for x in gap)}): "
                   + ("SUPPORTED" if sum(x <= T5_BAND for x in gap) >= 2 else "NOT SUPPORTED"))
    return out


def analyse(df: pd.DataFrame, reps: int, boot: int, inner: int, quiet: bool = False) -> dict:
    names = ["none", "tone", E1]
    res = {"readings": list(JREL), "levers": names}
    for rd in JREL:
        units = [u for u in (unit(df[df.model_id == j], j, rd) for j in JUDGES if (df.model_id == j).any()) if u]
        chosen, tables = [], []
        for u in units:
            rows = adj.run_unit(u, reps=reps)
            tables.append({"unit": u["label"], "rows": rows})
            chosen += ck.chosen(u, reps)
            if not quiet:
                print(f"\n[{rd}] neutral ratio {u['neutral_ratio']:.3f} ({u['side']}); pairs without an expected grade at the one neutral call, left out: {u['no_expected_grade']}")
                adj.report(u, rows)
        with_e1 = [u for u in units if "extra" in u]
        bt = {need: {k: v.tolist() for k, v in resample(with_e1, need, names, boot, inner, BOOT_SEED).items()} for need in ("align", "recall")} if with_e1 else {"align": {}, "recall": {}}
        res[rd] = {"units": [{"label": u["label"], "pairs": u["pairs"], "queries": u["queries"], "neutral_ratio": u["neutral_ratio"], "side": u["side"], "has_e1": "extra" in u,
                              "no_expected_grade": u["no_expected_grade"], "auc_neutral": u["auc_neutral"]} for u in units],
                   "tables": tables, "chosen": chosen, "boot": bt}
        if quiet:
            continue
        print(f"\n[{rd}] the chosen setting on held-out queries, medians over {reps} splits (n = {N} labelled pairs)")
        for u in units:
            for need in ck.NEEDS:
                print(f"   {u['label']} — need: {need}")
                for r in chosen:
                    if r["unit"] == u["label"] and r["need"] == need:
                        print(f"     {r['lever']:<52} miss {r['miss']:.3f}  ratio {r['ratio']:.2f}  recall {r['recall']:.3f}  precision {r['precision']:.3f}  F1 {r['f1']:.3f} ({r['f1_gain']:+.3f})"
                              f"  overlap {r['overlap']:.3f} ({r['overlap_gain']:+.3f}; higher than neutral in {r['overlap_higher']:.2f})")
        print(f"\n[{rd}] queries resampled ({boot} resamples, {inner} splits each): mean held-out value [95% interval]")
        col = {k: i for i, k in enumerate(names)}
        for need in ("align", "recall"):
            arrs = {k: np.array(v) for k, v in bt[need].items()}
            scopes = list(arrs.items()) + ([(f"mean of {len(arrs)} judges", np.mean(list(arrs.values()), axis=0))] if len(arrs) > 1 else [])
            for label, a in scopes:
                f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
                print(f"   {need:<7} {label:<48} distance: " + "  ".join(f"{k.split(' (')[0]} {interval(a[:, col[k], 0])[0]:.3f}" for k in names)
                      + f" | tone - cut {f(interval(a[:, col['tone'], 0] - a[:, col[E1], 0]))} | neutral - cut {f(interval(a[:, col['none'], 0] - a[:, col[E1], 0]))}"
                      + f" | overlap cut - neutral {f(interval(a[:, col[E1], 1] - a[:, col['none'], 1]))} | F1 cut - neutral {f(interval(a[:, col[E1], 2] - a[:, col['none'], 2]))}")
    return res


def cmd_stepc(args) -> None:
    if not adj.registered(STEP_B_HEADING):
        sys.exit(f"STOP: '{STEP_B_HEADING}' is not in paper/PREDICTIONS.md; nothing that compares round-7 records with the labels of their pairs is computed before it.")
    df = load(Path(args.data_dir))
    print("ROUND-7 STEP C")
    kappa = {}
    print("\n[K] kappa by tone level (three levels, linear weights, mean of the three wrappers of a level); dk = kappa(level) - kappa(L3); call = sign rule")
    for j in JUDGES:
        d = df[df.model_id == j]
        if d.empty:
            continue
        b = blind(d)
        for fold in FOLD:
            k = level_kappa(d, fold)
            kappa[f"{j} | {fold}"] = k
            print(f"  {short(j):<22} {fold:<8} kappa(L3) {k[3]:.4f}  " + "  ".join(
                f"L{l}: dk {k[l] - k[3]:+.4f} (call {b['folds'][fold]['call'][l]}: {outcome(b['folds'][fold]['call'][l], k[l] - k[3])})" for l in sorted(k) if l != 3))
    res = analyse(df, args.reps, args.boot, args.inner)
    print("\n[T] registered readings")
    for line in readings(res):
        print(line)
    if args.json:
        Path(args.json).write_text(json.dumps({"kappa": kappa, **res}, indent=1, default=float), encoding="utf-8")
        print("wrote", args.json)


# ───────────────────────────── selftest ─────────────────────────────

def synthetic(seed: int = 0, n_q: int = 40, per_q: int = 16, drop_lp: int = 0) -> pd.DataFrame:
    """Records of the three judges on a collection with labels 0-2: strict when read at grade 2 or
    more, lenient when read at grade 1 or more; tone only tightens."""
    rng = np.random.default_rng(seed)
    shift = {1: -0.25, 2: -0.05, 3: 0.0, 4: 0.02, 5: -0.12}
    rows = []
    for ji, j in enumerate(JUDGES):
        for q in range(n_q):
            for d in range(per_q):
                h = int(rng.choice(3, p=[0.6, 0.16, 0.24]))
                lat = (0.6, 1.25, 1.95)[h] - 0.04 * ji + rng.normal(0, 0.55)
                for level, sh in shift.items():
                    for v, dv in zip("abc", (-0.03, 0.0, 0.03)):
                        for run in (1, 2):
                            x = lat + sh + dv + rng.normal(0, 0.12)
                            pr = np.exp(-((np.arange(4) - x) ** 2) / 0.5)
                            pr /= pr.sum()
                            g = int(np.argmax(pr))
                            rows.append({"model_id": j, "provider": JUDGES[j], "prompt_id": f"L{level}_{v}", "level": level, "dataset": DATASET, "qid": f"q{q}", "docid": f"d{q}_{d}",
                                         "run": run, "score": g, "parse_ok": True, "finish_reason": "stop", "cost": 1e-4, "out_len": 12, "has_lp": True,
                                         "egrade": float(pr @ np.arange(4)), "pmax": float(pr.max()), "p_ge1": float(1 - pr[0]), "p_ge2": float(pr[2] + pr[3]), "human": h})
    df = pd.DataFrame(rows)
    if drop_lp:
        m = (df.model_id == list(JUDGES)[0]) & (df.prompt_id == "L3_a") & (df.run == 1)
        idx = df[m].index[:drop_lp]
        df.loc[idx, ["egrade", "pmax", "p_ge1", "p_ge2"]] = np.nan
    return df


def cmd_selftest(args) -> None:
    n_ok = [0]

    def check(cond, msg):
        print(("  ok  " if cond else "  FAIL ") + msg)
        if not cond:
            sys.exit(1)
        n_ok[0] += 1

    ra, _ = adj.analysis()
    lp = [{"token": "1", "logprob": -0.2, "top": [["1", -0.2], ["2", -1.8], ["0", -4.0], [" ", -9.0]]}]
    p = grade_dist(lp, 1)
    e, pmax = ra.expected_grade(lp, 1)
    alone = [{"token": "3", "logprob": -0.1, "top": [["x", -3.0]]}]
    check(abs(float(p @ np.arange(4)) - e) < 1e-12 and abs(p.max() - pmax) < 1e-12 and grade_dist(lp, 2) is None and ra.expected_grade(lp, 2) == (None, None)
          and abs(float(grade_dist(alone, 3) @ np.arange(4)) - ra.expected_grade(alone, 3)[0]) < 1e-12 and grade_dist(None, 1) is None,
          "the grade probabilities give the expected grade of round5_analysis.expected_grade, with the same refusals")
    r = record_row({"model_id": "m", "provider": "Cohere", "prompt_id": "L3_a", "politeness_level": 3, "dataset": DATASET, "qid": 1, "docid": "d", "run": 1, "score": 1, "parse_ok": True,
                    "grade_logprobs": lp, "usage": {"cost": 0.5}, "raw_output": '{"score": 1}'})
    check(abs(r["p_ge1"] - (1 - p[0])) < 1e-12 and abs(r["p_ge2"] - (p[2] + p[3])) < 1e-12 and r["cost"] == 0.5 and r["has_lp"], "a record: P(grade >= 1), P(grade >= 2), cost")
    check(sign_call(-0.3, -0.05) == "down" and sign_call(-0.3, 0.05) == "up" and sign_call(0.3, -0.05) == "up" and sign_call(-0.3, 0.01) == "no call" and sign_call(0.005, 0.1) == "no call"
          and outcome("up", 0.02) == "hit" and outcome("up", -0.02) == "miss" and outcome("down", 0.001) == "tie" and outcome("no call", 0.1) == "no call",
          "the sign rule and its outcome, with the thresholds of the earlier rounds")
    df = synthetic()
    j0 = list(JUDGES)[0]
    b = blind(df[df.model_id == j0])
    d0 = df[(df.model_id == j0) & (df.level == 3)]
    check(abs(b["folds"]["primary"]["ratio"] - (d0.score >= 2).mean() / (df[df.model_id == j0].drop_duplicates(["qid", "docid"]).human >= 1).mean()) < 1e-12
          and b["folds"]["primary"]["side"] == "strict" and b["folds"]["robust"]["side"] == "lenient"
          and abs(b["folds"]["robust"]["mean"][3] - d0.score.map(lambda v: FOLD["robust"][v]).mean()) < 1e-12 and b["folds"]["robust"]["delta"] > b["folds"]["primary"]["delta"],
          "blind readings: folded means, Delta, the relevant-share ratio; the synthetic judge is strict under the primary reading and lenient under the robust one")
    up, ur = unit(df[df.model_id == j0], j0, "primary"), unit(df[df.model_id == j0], j0, "robust")
    hum = df[df.model_id == j0].drop_duplicates(["qid", "docid"]).set_index(["qid", "docid"]).human
    check(up["pairs"] == ur["pairs"] == 640 and np.array_equal(up["pos"], ur["pos"]) and abs(up["pos"].mean() - (hum >= 1).mean()) < 1e-12
          and np.allclose(ur["knobs"][E1]["score"], up["knobs"][E1]["score"] + 1) and up["neutral_ratio"] < 1 < ur["neutral_ratio"] and "extra" in up and len(up["extra"]["egrade_by_wrapper"]) == 15
          and np.all(ur["extra"]["p2"] >= up["extra"]["p2"] - 1e-12),
          "units: relevant = label 1 or more in both readings; the expected grade is the same score shifted; the neutral judge differs")
    sp = adj.splits(up["qid"], 30, 3)
    same = all(np.array_equal(ck.decide(up, E1, "align", pool[:N], ev, up["pos"]), ck.decide(ur, E1, "align", pool[:N], ev, ur["pos"])) for pool, ev in sp)
    check(same, "the cut on the expected grade keeps the same pairs under both readings")
    ud = unit(synthetic(drop_lp=7)[lambda x: x.model_id == j0], j0, "primary")
    check(ud["pairs"] == 633 and ud["no_expected_grade"] == 7 and E1 in ud["knobs"], "pairs whose one neutral call has no expected grade are left out and counted")
    k = level_kappa(df[df.model_id == j0], "primary")
    from sklearn.metrics import cohen_kappa_score
    w = df[(df.model_id == j0) & (df.prompt_id == "L1_b")]
    one = cohen_kappa_score(w.human, w.score.map(lambda v: FOLD["primary"][v]), weights="linear", labels=[0, 1, 2])
    check(set(k) == {1, 2, 3, 4, 5} and 0.2 < k[3] < 1 and min(cohen_kappa_score(x.human, x.score.map(lambda v: FOLD["primary"][v]), weights="linear", labels=[0, 1, 2])
                                                              for _, x in df[(df.model_id == j0) & (df.level == 1)].groupby("prompt_id")) <= k[1] and one == one,
          "kappa by level: the mean of the linear-weighted kappas of the wrappers on the folded scale")
    res = analyse(df, reps=60, boot=24, inner=6, quiet=True)
    lines = readings(res)
    text = "\n".join(lines)
    check(all(u["side"] == "strict" for u in res["primary"]["units"]) and all(u["side"] == "lenient" for u in res["robust"]["units"])
          and np.array(res["primary"]["boot"]["align"][res["primary"]["units"][0]["label"]]).shape == (24, 3, 4),
          "the analysis: three strict units under the primary reading, three lenient under the robust one; resampled values per lever and measure")
    check("T1 strict units under the primary reading: 3" in text and "SUPPORTED" in [l for l in lines if l.startswith("T1")][0].split(": ")[-1] and "NOT" not in [l for l in lines if l.startswith("T1")][0]
          and [l for l in lines if l.startswith("T2")] and [l for l in lines if l.startswith("T3")][0].endswith("SUPPORTED") and "NOT" not in [l for l in lines if l.startswith("T3")][0]
          and [l for l in lines if l.startswith("T4")] and [l for l in lines if l.startswith("T5")],
          "the registered readings are printed; on a strict synthetic judge that orders pairs well the cut improves size, overlap, F1 and recall, and tone cannot loosen it")
    json.dumps(res, default=float)
    check(two_thirds(2, 3) and not two_thirds(1, 3) and two_thirds(2, 2) and not two_thirds(1, 2) and not two_thirds(1, 1), "two thirds of the units, at least two units")
    quoted = f'The command waits for "{STEP_B_HEADING}".\n'
    check(not adj.registered(STEP_B_HEADING, quoted) and adj.registered(STEP_B_HEADING, quoted + STEP_B_HEADING + " — x\n"), "stepc waits for its Step B heading as a line of its own")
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
    {"stepa": cmd_stepa, "stepc": cmd_stepc, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
