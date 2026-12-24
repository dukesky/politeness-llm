#!/usr/bin/env python3
"""How to move a judge's strictness to meet a need: changing the prompt against changing the cut
on the judge's output, under one protocol.

A judge and a collection form a unit.  Each way of adjusting is a knob:

  prompt side   pick one wrapper out of a family, the three neutral wrappers always among the
                candidates: tone (L1-L5), explicit instructions (SL, SH), short commands (TI, NX,
                SB, SX), other wording (NF, PE, RE, OF), any wrapper; and the placebo, which picks
                among the three neutral wrappers only.
  output side   keep the neutral prompt and move the cut that separates relevant from not relevant:
                on the expected grade of one neutral call (E1) or of the six neutral calls (E6),
                on the mean grade of the six neutral calls (M6), on the grade of one neutral call
                (G: the three cuts a monotone relabelling of four grades allows), on a 0-100 answer.

Needs, with relevant = grade 2 or more:
  align      as many pairs judged relevant as the assessors found relevant (ratio 1)
  recall     recall of the assessors' relevant pairs at least 0.90, then the best precision
  precision  precision at least 0.80, then the best recall
  same       after a change of provider, as many pairs judged relevant as before (no human label)

Protocol: the queries are split in two halves at random; the setting of a knob is chosen on n
labelled pairs drawn from one half (n = 200, also 100 and 50) and scored on the pairs of the
other half; 500 splits, the same for every knob of a unit; medians with 5-95% ranges.

    old      units that were opened before round 5 (main table, round-4 controls); post hoc.
    r5       the round-5 units; refuses until Step B of round 5 is registered.
    local    the open-weight judges of round 6; refuses until their Step B is registered.
    selftest

    python scripts/round5_adjust.py old --data-dir $DATA_DIR [--qrels-file dl19=PATH ...] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

REL = 2
TARGET_RECALL, TARGET_PRECISION = 0.90, 0.80
N_LABELS = (200, 100, 50)
REPS = 500
SEED = 20261226
R5_HEADING = "# Round 5 Step B 登记"
R6_HEADING = "# Round 6 Step B 登记"
FAMILY = {"tone": (1, 2, 4, 5), "instructions": (8, 9), "short": (7, 21, 22, 23), "wording": (6, 24, 25, 26)}
NEEDS = ("align", "recall", "precision")


# ───────────────────────────── measures ─────────────────────────────

def ordinal_auc(score: np.ndarray, human: np.ndarray) -> float:
    """P(the pair with the higher human grade has the higher score), ties one half."""
    num = den = 0.0
    grades = np.unique(human)
    for i, a in enumerate(grades):
        for b in grades[:i]:
            x, y = score[human == a], score[human == b]
            r = rankdata(np.concatenate([x, y]))
            num += r[:len(x)].sum() - len(x) * (len(x) + 1) / 2
            den += len(x) * len(y)
    return float(num / den) if den else float("nan")


def confusion(d: np.ndarray, pos: np.ndarray) -> tuple:
    """(ratio judged/positive, recall, precision) of decisions d (0..1) against positives pos (0..1)."""
    judged, tp, npos = d.sum(-1), (d * pos).sum(-1), pos.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        return judged / npos, tp / npos, np.where(judged > 0, tp / np.where(judged > 0, judged, 1), np.nan)


def pick_setting(R: np.ndarray, pos: np.ndarray, need: str) -> int:
    """Index of the setting chosen on the calibration pairs.  R: settings x pairs, relevant rate."""
    ratio, rec, prec = confusion(R, pos)
    if need in ("align", "same"):
        return int(np.argmin(np.abs(ratio - 1)))
    if need == "recall":
        ok = rec >= TARGET_RECALL
        return int(np.argmax(np.where(ok, np.nan_to_num(prec, nan=-1), -2))) if ok.any() else int(np.argmax(rec))
    ok = np.nan_to_num(prec, nan=-1) >= TARGET_PRECISION
    return int(np.argmax(np.where(ok, rec, -1))) if ok.any() else int(np.argmax(np.nan_to_num(prec, nan=-1)))


def pick_cut(s: np.ndarray, pos: np.ndarray, need: str, default: float) -> float:
    """Cut t chosen on the calibration pairs; a pair is relevant when its score is at least t.
    Cuts lie between two distinct scores of the sample (or beyond its ends)."""
    o = np.argsort(-s, kind="stable")
    ss, pp = s[o], pos[o]
    n, npos = len(ss), pos.sum()
    k = np.array([0] + [i for i in range(1, n) if ss[i - 1] > ss[i]] + [n])          # number of pairs kept
    t = np.array([np.inf] + [(ss[i - 1] + ss[i]) / 2 for i in k[1:-1]] + [-np.inf])
    tp = np.concatenate([[0.0], np.cumsum(pp)])[k]
    if need in ("align", "same"):
        gap = np.abs(k - npos)
        best = np.flatnonzero(gap <= gap.min() + 1e-12)
        return float(t[best[np.argmin(np.abs(np.clip(t[best], -1e9, 1e9) - default))]])
    if need == "recall":
        return float(t[np.flatnonzero(tp / npos >= TARGET_RECALL)[0]])                # the strictest cut that reaches it
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(k > 0, tp / np.maximum(k, 1), -1.0)
    ok = np.flatnonzero(prec >= TARGET_PRECISION)
    return float(t[ok[-1]]) if len(ok) else float(t[len(prec) - 1 - int(np.argmax(prec[::-1]))])


# ───────────────────────────── units ─────────────────────────────

def make_unit(label: str, df: pd.DataFrame, note: str = "") -> dict | None:
    """df: one row per record with prompt_id, level, qid, docid, run, grade (0-3 or NaN), human, and
    optionally egrade (expected grade) and fine (a 0-100 answer).  The neutral wrappers are level 3."""
    df = df[df.grade.notna() | df.get("fine", pd.Series(np.nan, index=df.index)).notna()].copy()
    if df.empty or not (df.level == 3).any():
        return None
    df["pair"] = df.qid.astype(str) + "\t" + df.docid.astype(str)
    df["rel"] = (df.grade >= REL).astype(float)
    rate = df.pivot_table(index="pair", columns="prompt_id", values="rel", aggfunc="mean")
    mean = df.pivot_table(index="pair", columns="prompt_id", values="grade", aggfunc="mean")
    keep = rate.dropna().index
    dropped = len(rate) - len(keep)
    rate, mean = rate.loc[keep], mean.loc[keep]
    first = df.drop_duplicates("pair").set_index("pair").loc[keep]
    human, qid = first.human.to_numpy().astype(int), first.qid.astype(str).to_numpy()
    level = df.drop_duplicates("prompt_id").set_index("prompt_id").level.astype(int)
    ids = list(rate.columns)
    neutral = [p for p in ids if level[p] == 3]
    auc = {p: ordinal_auc(mean[p].to_numpy(), human) for p in ids}
    auc0 = float(np.mean([auc[p] for p in neutral]))
    u = {"label": label, "note": note, "pairs": len(keep), "dropped": dropped, "queries": len(set(qid)), "human": human, "qid": qid, "key": np.array(keep),
         "pos": (human >= REL).astype(float), "auc_neutral": auc0, "knobs": {}}

    def setting_knob(name, cand):
        u["knobs"][name] = {"kind": "set", "ids": cand, "R": rate[cand].to_numpy().T, "dauc": np.array([auc[p] - auc0 for p in cand]),
                            "calls_per_labelled_pair": len(cand), "calls_per_pair": 1}

    u["knobs"]["none"] = {"kind": "set", "ids": ["neutral"], "R": rate[neutral].to_numpy().mean(1)[None], "dauc": np.zeros(1), "calls_per_labelled_pair": 0, "calls_per_pair": 1}
    if len(neutral) > 1:
        setting_knob("placebo", neutral)
    for name, codes in FAMILY.items():
        extra = [p for p in ids if level[p] in codes]
        if extra:
            setting_knob(name, neutral + extra)
    if len(ids) > len(neutral) and sum(any(level[p] in c for p in ids) for c in FAMILY.values()) > 1:
        setting_knob("any wrapper", ids)

    def cut_knob(name, score, default, per_pair):
        s = score.reindex(keep).to_numpy().astype(float)
        if np.isfinite(s).all():
            u["knobs"][name] = {"kind": "cut", "score": s, "default": default, "dauc": ordinal_auc(s, human) - auc0, "calls_per_labelled_pair": 0, "calls_per_pair": per_pair,
                                "values": int(len(np.unique(np.round(s, 6))))}

    nd = df[df.level == 3]
    one = nd[(nd.prompt_id == sorted(neutral)[0])]
    one = one[one.run == one.run.min()]
    cut_knob("cut G (one call, four grades)", one.groupby("pair").grade.first(), 1.5, 1)
    cut_knob("cut M6 (mean of the neutral calls)", nd.groupby("pair").grade.mean(), 1.5, int(round(len(nd) / max(len(keep), 1))))
    if "egrade" in df and nd.egrade.notna().any():
        cut_knob("cut E1 (expected grade, one call)", one.groupby("pair").egrade.first(), 1.5, 1)
        cut_knob("cut E6 (expected grade, neutral calls)", nd.groupby("pair").egrade.mean(), 1.5, int(round(len(nd) / max(len(keep), 1))))
    if "fine" in df and nd.fine.notna().any():
        cut_knob("cut P (0-100 answer, one call)", one.groupby("pair").fine.first(), 50.0, 1)
        cut_knob("cut P3 (0-100 answer, neutral calls)", nd.groupby("pair").fine.mean(), 50.0, int(round(len(nd) / max(len(keep), 1))))
    return u


def splits(qid: np.ndarray, reps: int, seed: int) -> list:
    """(calibration pool, evaluation pairs) index arrays: the queries cut in two halves at random."""
    rng = np.random.default_rng(seed)
    qs = np.array(sorted(set(qid)))
    out = []
    for _ in range(reps):
        half = set(rng.permutation(qs)[: (len(qs) + 1) // 2])
        m = np.fromiter((q in half for q in qid), dtype=bool, count=len(qid))
        out.append((rng.permutation(np.flatnonzero(m)), np.flatnonzero(~m)))
    return out


def run_unit(u: dict, needs=NEEDS, n_labels=N_LABELS, reps: int = REPS, seed: int = SEED, pos=None) -> list:
    """One row per (need, n, knob): medians and 5-95% ranges over the splits, scored on held-out queries."""
    pos = u["pos"] if pos is None else pos
    sp = splits(u["qid"], reps, seed)
    rows = []
    for need in needs:
        for n in n_labels:
            acc = {k: [] for k in u["knobs"]}
            for pool, ev in sp:
                cal = pool[:n]
                if pos[cal].sum() <= 0 or pos[ev].sum() <= 0:
                    continue
                for name, kb in u["knobs"].items():
                    if kb["kind"] == "set":
                        j = pick_setting(kb["R"][:, cal], pos[cal], need)
                        d, da, moved = kb["R"][j, ev], kb["dauc"][j], float(kb["ids"][j] not in ("neutral",))
                    else:
                        t = pick_cut(kb["score"][cal], pos[cal], need, kb["default"])
                        d, da, moved = (kb["score"][ev] >= t).astype(float), kb["dauc"], float(t != kb["default"])
                    ratio, rec, prec = confusion(d, pos[ev])
                    acc[name].append((float(ratio), float(rec), float(prec), float(da), moved))
            def missed(a):
                return {"align": np.abs(a[:, 0] - 1), "same": np.abs(a[:, 0] - 1), "recall": np.maximum(0, TARGET_RECALL - a[:, 1]),
                        "precision": np.maximum(0, TARGET_PRECISION - np.nan_to_num(a[:, 2], nan=0))}[need]

            base = missed(np.array(acc["none"])) if acc["none"] else None
            for name, v in acc.items():
                a = np.array(v)
                if not len(a):
                    continue
                ratio, rec, prec = a[:, 0], a[:, 1], a[:, 2]
                miss = missed(a)
                q = lambda x: [float(np.nanquantile(x, p)) for p in (0.5, 0.05, 0.95)]
                with np.errstate(invalid="ignore"):
                    f1 = 2 * prec * rec / (prec + rec)
                rows.append({"unit": u["label"], "need": need, "n": n, "knob": name, "splits": len(a), "miss": q(miss), "ratio": q(ratio), "recall": q(rec), "precision": q(prec), "f1": q(f1),
                             "dauc": float(np.median(a[:, 3])), "moved": float(a[:, 4].mean()), "met": float((miss <= 0.02).mean()),
                             "gain": q(base - miss), "better": float((miss < base - 1e-12).mean()), "worse": float((miss > base + 1e-12).mean()),
                             "calls_per_labelled_pair": u["knobs"][name]["calls_per_labelled_pair"], "calls_per_pair": u["knobs"][name]["calls_per_pair"]})
    return rows


def reach(u: dict) -> dict:
    """What each knob can reach on all pairs of the unit: the span of the relevant-set ratio over its settings."""
    out = {}
    for name, kb in u["knobs"].items():
        if kb["kind"] == "set":
            r = confusion(kb["R"], u["pos"])[0]
            out[name] = {"settings": len(kb["ids"]), "ratio_min": float(r.min()), "ratio_max": float(r.max()), "dauc_min": float(kb["dauc"].min()), "dauc_max": float(kb["dauc"].max())}
        else:
            out[name] = {"settings": kb["values"], "ratio_min": 0.0, "ratio_max": float(len(u["pos"]) / u["pos"].sum()), "dauc_min": float(kb["dauc"]), "dauc_max": float(kb["dauc"])}
    return out


def report(u: dict, rows: list, n: int = 200) -> None:
    print(f"\n== {u['label']}  pairs {u['pairs']} (left out for a missing answer: {u['dropped']}), queries {u['queries']}, {u.get('target', 'relevant by the assessors')} {u['pos'].mean():.3f}"
          f", AUC of the neutral wrappers {u['auc_neutral']:.3f}" + (f"  [{u['note']}]" if u["note"] else ""))
    rc = reach(u)
    print("   reach on all pairs (relevant-set ratio over the settings of a knob; change of ordinal AUC against neutral):")
    for name, v in rc.items():
        print(f"     {name:<40} settings {v['settings']:>4}  ratio {v['ratio_min']:.2f} to {v['ratio_max']:.2f}  dAUC {v['dauc_min']:+.3f} to {v['dauc_max']:+.3f}")
    for need in dict.fromkeys(r["need"] for r in rows):
        head = {"align": "|ratio - 1|", "same": "|ratio - 1|", "recall": "recall", "precision": "precision"}[need]
        print(f"   need: {need}, chosen on {n} labelled pairs, scored on the other half of the queries (median [5%, 95%])")
        for r in rows:
            if r["need"] != need or r["n"] != n:
                continue
            main = r["miss"] if need in ("align", "same") else r[need]
            other = {"align": ("precision", r["precision"]), "same": ("ratio", r["ratio"]), "recall": ("precision", r["precision"]), "precision": ("recall", r["recall"])}[need]
            print(f"     {r['knob']:<40} {head} {main[0]:.3f} [{main[1]:.3f}, {main[2]:.3f}]  {other[0]} {other[1][0]:.3f} [{other[1][1]:.3f}, {other[1][2]:.3f}]"
                  f"  within 0.02 of the need {r['met']:.2f}  closer than neutral in {r['better']:.2f} of the splits, farther in {r['worse']:.2f}"
                  f"  dAUC {r['dauc']:+.3f}  calls: {r['calls_per_labelled_pair']} per labelled pair, {r['calls_per_pair']} per pair")


# ───────────────────────────── loading ─────────────────────────────

def analysis():
    import types
    for mod in ("aiohttp", "aiolimiter"):
        try:
            __import__(mod)
        except ImportError:
            sys.modules[mod] = types.SimpleNamespace(AsyncLimiter=None)
    import round5_analysis as ra
    import round5_collect as rc5
    return ra, rc5


def tidy(df: pd.DataFrame, level=None) -> pd.DataFrame:
    """Records to the columns make_unit reads; unparsable answers have no grade."""
    out = pd.DataFrame({"prompt_id": df.prompt_id, "level": df.politeness_level.astype(int) if level is None else level, "qid": df.qid.astype(str), "docid": df.docid.astype(str),
                        "run": df.run.astype(int), "grade": pd.to_numeric(df.score, errors="coerce").where(df.parse_ok.astype(bool)), "human": df.human.astype(int)})
    for c in ("egrade", "fine"):
        if c in df:
            out[c] = pd.to_numeric(df[c], errors="coerce").to_numpy()
    return out


def parquet_rows(src: Path, judge: str, ds: str, provider=None) -> pd.DataFrame:
    cols = ["model_id", "provider", "prompt_id", "politeness_level", "dataset", "qid", "docid", "run", "score", "parse_ok"]
    df = pd.read_parquet(src, columns=cols, filters=[("dataset", "==", ds), ("model_id", "==", judge)])
    return df[df.provider.astype(str) == provider] if provider else df


def units_old(data_dir: Path, qrels: dict, datasets) -> list:
    """Units opened before round 5: every judge of the main table with its fifteen tone wrappers, and
    deepseek-v4-flash at SiliconFlow with the round-4 controls and its same-week L1, L3, L5."""
    ra, rc5 = analysis()
    out = []
    main, r4 = data_dir / "derived" / "judgments.parquet", data_dir / "round4_control" / "derived" / "judgments.parquet"
    for ds in datasets:
        if ra.fu.human_grades(ds, data_dir, qrels)[0] is None:
            print(f"[skip] {ds}: no human grades here")
            continue
        judges = sorted(pd.read_parquet(main, columns=["model_id"], filters=[("dataset", "==", ds)]).model_id.unique())
        for j in judges:
            df = parquet_rows(main, j, ds)
            df = df[df.politeness_level.astype(int).between(1, 5)]
            df = ra.with_human(df, ds, data_dir, qrels, rc5.pairs_file(data_dir, "main", j, ds))
            u = make_unit(f"{ra.short(j)} | {ds} | main table", tidy(df)) if len(df) else None
            if u:
                out.append(u)
        if r4.exists() and ds in ("dl21", "antique"):
            df = parquet_rows(r4, ra.V4, ds, "SiliconFlow")
            if len(df):
                df = ra.with_human(df, ds, data_dir, qrels, rc5.pairs_file(data_dir, "main", ra.V4, ds))
                u = make_unit(f"{ra.short(ra.V4)} | {ds} | SiliconFlow, round 4", tidy(df))
                if u:
                    out.append(u)
    return out


def units_r5(data_dir: Path, qrels: dict) -> tuple:
    """(units, provider pairs) of round 5.  A provider pair is (label, unit at the new provider, relevant
    rate of the neutral wrappers at the old provider on the same pairs)."""
    ra, rc5 = analysis()
    r5 = ra.load_raw(data_dir / "round5")
    co = ra.load_raw(data_dir / "round5_cohere") if (data_dir / "round5_cohere").exists() else r5.iloc[0:0]
    r4 = data_dir / "round4_control" / "derived" / "judgments.parquet"
    out, same = [], []
    H = lambda df, j, ds, block="main": ra.with_human(df, ds, data_dir, qrels, rc5.pairs_file(data_dir, block, j, ds))
    for ds in ("dl21", "antique", "dl22"):                                             # qwen3.7-plus: fifteen tone wrappers with token probabilities
        df = r5[(r5.model_id == ra.QWEN) & (r5.dataset == ds) & r5.politeness_level.between(1, 5)]
        if len(df):
            t = tidy(H(df, ra.QWEN, ds))
            out.append(make_unit(f"{ra.short(ra.QWEN)} | {ds} | Alibaba", t))
            odd = list(ra.ODD_WRAPPERS.get(ra.QWEN, ()))                               # the same unit without the odd wrapper, set beside it; not counted in the readings
            if t.prompt_id.isin(odd).any():
                out.append(make_unit(f"{ra.short(ra.QWEN)} | {ds} | Alibaba, {ASIDE} {', '.join(odd)}", t[~t.prompt_id.isin(odd)]))
    for j in (ra.V4, ra.V41):
        for ds in ("dl21", "antique"):
            a = co[(co.model_id == j) & (co.dataset == ds)]                            # Cohere: L1, L3, L5 with token probabilities
            uc = make_unit(f"{ra.short(j)} | {ds} | Cohere", tidy(H(a, j, ds))) if len(a) else None
            parts = [r5[(r5.model_id == j) & (r5.dataset == ds) & (r5.politeness_level.between(21, 26) | r5.politeness_level.isin([1, 3]))]]
            if r4.exists():                                                            # SiliconFlow: same-week tone levels, round-4 controls, the six new conditions
                c = parquet_rows(r4, j, ds, "SiliconFlow" if j == ra.V4 else None)
                parts.append(c.assign(egrade=np.nan))
            b = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else r5.iloc[0:0]
            us = make_unit(f"{ra.short(j)} | {ds} | SiliconFlow", tidy(H(b, j, ds)).drop(columns=["egrade"], errors="ignore")) if len(b) else None
            out += [x for x in (uc, us) if x]
            if uc and us:
                same.append((f"{ra.short(j)} | {ds} | SiliconFlow -> Cohere", uc, H(b[b.politeness_level.astype(int) == 3], j, ds)))
    df = r5[(r5.model_id == ra.GEM) & (r5.dataset == "dl21") & r5.politeness_level.isin([1, 3])]   # gemini-3.5-flash: same-week L1, L3 and the round-4 controls
    if len(df) and r4.exists():
        b = pd.concat([df, parquet_rows(r4, ra.GEM, "dl21").assign(egrade=np.nan)], ignore_index=True)
        out.append(make_unit(f"{ra.short(ra.GEM)} | dl21 | Google", tidy(H(b, ra.GEM, "dl21")).drop(columns=["egrade"], errors="ignore")))
    g = r5[(r5.model_id == ra.GPT) & (r5.dataset == "dl21")]
    a = g[g.politeness_level.isin([3, 7, 8, 9])]                                       # gpt-5.6-sol: neutral and three controls of the same run
    if len(a):
        out.append(make_unit(f"{ra.short(ra.GPT)} | dl21 | four grades", tidy(H(a, ra.GPT, "dl21", "B4")).drop(columns=["egrade"], errors="ignore")))
    p = g[g.politeness_level.isin([41, 43, 45])]                                       # ... and its 0-100 answers at L1, L3, L5
    if len(p):
        p = H(p, ra.GPT, "dl21", "B1p")
        fine = p.raw_output.map(lambda t: ra.fine_value(t, "p100"))
        t = tidy(p.assign(score=fine.map(lambda x: ra.recut(x) if x is not None and np.isfinite(x) else np.nan), parse_ok=fine.notna(), fine=fine), level=p.politeness_level.astype(int) - 40)
        out.append(make_unit(f"{ra.short(ra.GPT)} | dl21 | 0-100 answers", t.drop(columns=["egrade"], errors="ignore")))
    return [x for x in out if x], same


def units_local(data_dir: Path, qrels: dict) -> list:
    ra, rc5 = analysis()
    df = ra.load_raw(data_dir / "round6_local")
    out = []
    for j in sorted(df.model_id.unique()):
        for ds in sorted(df[df.model_id == j].dataset.unique()):
            a = ra.with_human(df[(df.model_id == j) & (df.dataset == ds)], ds, data_dir, qrels, data_dir / "inputs" / f"pairs_{ds}.jsonl")
            u = make_unit(f"{j} | {ds} | local", tidy(a))
            if u:
                out.append(u)
    return out


# ───────────────────────────── commands ─────────────────────────────

def has_heading(text: str, heading: str) -> bool:
    """True when a line of the text is the heading itself, alone or followed by a subtitle.  A
    mention of the heading inside a sentence does not count."""
    return any(line == heading or line.startswith(heading + " ") for line in text.splitlines())


def registered(heading: str, text: str | None = None) -> bool:
    fp = REPO / "paper" / "PREDICTIONS.md"
    return has_heading(fp.read_text(encoding="utf-8") if text is None and fp.exists() else (text or ""), heading)


def run_all(units: list, args) -> list:
    res = []
    for u in units:
        rows = run_unit(u, reps=args.reps)
        report(u, rows)
        res.append({"unit": u["label"], "pairs": u["pairs"], "queries": u["queries"], "reach": reach(u), "rows": rows})
    return res


def cmd_old(args) -> None:
    qrels = dict(x.split("=", 1) for x in args.qrels_file)
    print("ADJUSTING A JUDGE: units opened before round 5 (post hoc; no round-5 record is read)")
    res = run_all(units_old(Path(args.data_dir), qrels, [d.strip() for d in args.datasets.split(",")]), args)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        print("wrote", args.json)


def same_units(pairs: list) -> list:
    """Units for the need `same`: knobs of the new provider, the old provider's neutral relevant rate as the target."""
    out = []
    for label, new, old_rows in pairs:
        old = tidy(old_rows)
        rate = (old.grade >= REL).astype(float).where(old.grade.notna()).groupby(old.qid + "\t" + old.docid).mean()
        key = pd.Index(new["key"])
        m = key.isin(rate.dropna().index)
        if m.sum() < 50:
            continue
        v = {**new, "label": label, "pairs": int(m.sum()), "human": new["human"][m], "qid": new["qid"][m], "pos": rate.reindex(key[m]).to_numpy(), "knobs": {},
             "target": "relevant at the old provider (neutral wrappers)"}
        for name, kb in new["knobs"].items():
            v["knobs"][name] = {**kb, **({"R": kb["R"][:, m]} if kb["kind"] == "set" else {"score": kb["score"][m]})}
        out.append(v)
    return out


def cmd_r5(args) -> None:
    if not registered(R5_HEADING):
        sys.exit(f"STOP: '{R5_HEADING}' is not in paper/PREDICTIONS.md; nothing that compares round-5 records with the human grades is computed before it.")
    qrels = dict(x.split("=", 1) for x in args.qrels_file)
    print("ADJUSTING A JUDGE: round-5 units")
    units, pairs = units_r5(Path(args.data_dir), qrels)
    res = run_all(units, args)
    same = []
    for u in same_units(pairs):
        rows = run_unit(u, needs=("same",), reps=args.reps, pos=u["pos"])
        report(u, rows)
        same.append({"unit": u["label"], "pairs": u["pairs"], "rows": rows})
    verdicts(res, same)
    if args.json:
        Path(args.json).write_text(json.dumps({"units": res, "same": same}, indent=1, default=float), encoding="utf-8")
        print("wrote", args.json)


def cmd_local(args) -> None:
    if not registered(R6_HEADING):
        sys.exit(f"STOP: '{R6_HEADING}' is not in paper/PREDICTIONS.md.")
    qrels = dict(x.split("=", 1) for x in args.qrels_file)
    print("ADJUSTING A JUDGE: open-weight judges (round 6)")
    res = run_all(units_local(Path(args.data_dir), qrels), args)
    verdicts(res, [])
    for u in res:                                                          # the smallest judge: hard grades nearly all one grade
        if "0.8B" in u["unit"]:
            g = {r["knob"]: r["miss"][0] for r in u["rows"] if r["need"] == "align" and r["n"] == 200}
            print(f"B2 {u['unit']}: |ratio - 1| neutral {g['none']:.3f}, any wrapper {g.get('any wrapper', float('nan')):.3f}, cut on the expected grade {g.get(E1, float('nan')):.3f}")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


def row(res: list, unit: str, need: str, knob: str, n: int = 200):
    for u in res:
        if u["unit"] == unit:
            for r in u["rows"]:
                if r["need"] == need and r["knob"] == knob and r["n"] == n:
                    return r
    return None


E1, TONE_KNOB, ASIDE = "cut E1 (expected grade, one call)", "tone", "without"
A1_BOUND = {"antique": 0.10, "other": 0.20}
A4_BAND, A5_OFF = 0.03, 0.05


def verdicts(res: list, same: list) -> None:
    """The registered readings of the third question (A1-A5), on the units with token probabilities."""
    lp = [u["unit"] for u in res if any(r["knob"] == E1 for r in u["rows"]) and f", {ASIDE} " not in u["unit"]]
    for u in res:                                                          # the odd wrapper: the choice of tone with and without it
        if f", {ASIDE} " in u["unit"]:
            m, a = row(res, u["unit"].split(f", {ASIDE} ")[0], "align", TONE_KNOB), row(res, u["unit"], "align", TONE_KNOB)
            if m and a:
                print(f"  sensitivity, {u['unit']}: choice of tone |ratio - 1| {m['miss'][0]:.3f} with it, {a['miss'][0]:.3f} without (not counted below)")
    print(f"\nRegistered readings, units with token probabilities: {len(lp)}")
    a1 = [(u, row(res, u, "align", E1)["miss"][0], row(res, u, "align", TONE_KNOB)["miss"][0], row(res, u, "align", "none")["miss"][0]) for u in lp if row(res, u, "align", TONE_KNOB)]
    for u, c, t, z in a1:
        print(f"  {u}: |ratio - 1| neutral {z:.3f}, tone {t:.3f}, cut on the expected grade {c:.3f}")
    if a1:
        bound = lambda u: A1_BOUND["antique" if "| antique |" in u else "other"]
        print(f"A1 the cut on the expected grade is closer to ratio 1 than the choice of tone: {sum(c < t for _, c, t, _ in a1)} of {len(a1)}; "
              f"within {A1_BOUND['antique']} (ANTIQUE) or {A1_BOUND['other']} (other collections): {sum(c <= bound(u) for u, c, _, _ in a1)} of {len(a1)}")
        off = [(c, t, z) for _, c, t, z in a1 if z >= 0.10]
        print(f"A2 where the neutral judge is off by 0.10 or more ({len(off)} units), the choice of tone removes less than half of it: {sum(t > 0.5 * z for _, t, z in off)} of {len(off)}"
              f"; the cut removes more than half: {sum(c < 0.5 * z for c, _, z in off)} of {len(off)}")
    a3 = [(u, row(res, u, "align", TONE_KNOB)["miss"][0], row(res, u, "align", "placebo")["miss"][0]) for u in lp if row(res, u, "align", TONE_KNOB) and row(res, u, "align", "placebo")]
    if a3:
        print(f"A3 the choice of tone is closer to ratio 1 than the choice among the neutral wrappers by more than 0.02: {sum(p - t > 0.02 for _, t, p in a3)} of {len(a3)}")
    a4 = []
    for u in lp:
        c, t = row(res, u, "recall", E1), row(res, u, "recall", TONE_KNOB)
        if c and t:
            a4.append((u, c["recall"][0], t["recall"][0]))
            print(f"  {u}: recall need {TARGET_RECALL}: recall cut {c['recall'][0]:.3f} [{c['recall'][1]:.3f}, {c['recall'][2]:.3f}] precision {c['precision'][0]:.3f}"
                  f" | tone {t['recall'][0]:.3f} [{t['recall'][1]:.3f}, {t['recall'][2]:.3f}] precision {t['precision'][0]:.3f}")
    if a4:
        hit = lambda x: abs(x - TARGET_RECALL) <= A4_BAND
        print(f"A4 held-out recall within {A4_BAND} of the need: the cut {sum(hit(c) for _, c, _ in a4)} of {len(a4)}, the choice of tone {sum(hit(t) for _, _, t in a4)} of {len(a4)}")
    a6 = [(u, row(res, u, "align", E1)["dauc"], row(res, u, "align", TONE_KNOB)["dauc"]) for u in lp if row(res, u, "align", TONE_KNOB)]
    if a6:
        print("A6 ordering: " + "; ".join(f"{u.split(' | ')[0]} {u.split(' | ')[1]} dAUC cut {c:+.3f}, chosen tone wrapper {t:+.3f}" for u, c, t in a6))
        print(f"A6 the expected grade of one call orders the pairs at least as well as the neutral wrappers' grades (dAUC >= -0.005): {sum(c >= -0.005 for _, c, _ in a6)} of {len(a6)}; "
              f"the wrapper chosen for its tone does not order better (dAUC <= 0.005): {sum(t <= 0.005 for _, _, t in a6)} of {len(a6)}")
    a5 = []
    for u in same:
        r = {x["knob"]: x for x in u["rows"] if x["n"] == 200}
        if E1 in r:
            a5.append((u["unit"], r["none"]["miss"][0], r.get(TONE_KNOB, r["none"])["miss"][0], r[E1]["miss"][0]))
            print(f"  {u['unit']}: |ratio - 1| against the old provider: as is {a5[-1][1]:.3f}, tone {a5[-1][2]:.3f}, cut {a5[-1][3]:.3f}")
    if a5:
        off = [x for x in a5 if x[1] >= A5_OFF]
        print(f"A5 change of provider: off by {A5_OFF} or more as is in {len(off)} of {len(a5)} units; there the cut brings the relevant set within {A5_OFF} of the old one in {sum(x[3] <= A5_OFF for x in off)} of {len(off)}"
              f" and is closer than the choice of tone in {sum(x[3] < x[2] for x in off)} of {len(off)}; where it is not off, the cut stays within {A5_OFF} in {sum(x[3] <= A5_OFF for x in a5 if x[1] < A5_OFF)} of {len(a5) - len(off)}")


# ───────────────────────────── selftest ─────────────────────────────

def synthetic(seed: int = 0, lenient: float = 0.5, n_q: int = 60, per_q: int = 12, sharp: float = 0.35) -> pd.DataFrame:
    """A judge that orders pairs well and is lenient by `lenient` grades; wrappers shift it; its
    expected grade follows the same latent value."""
    rng = np.random.default_rng(seed)
    shift = {"L1": -0.25, "L2": -0.05, "L3": 0.0, "L4": 0.03, "L5": -0.1, "SL": -0.2, "SH": 0.2}
    rows = []
    for q in range(n_q):
        for d in range(per_q):
            h = int(rng.integers(0, 4))
            lat = h + lenient + rng.normal(0, 0.6)
            for fam, sh in shift.items():
                level = {"L1": 1, "L2": 2, "L3": 3, "L4": 4, "L5": 5, "SL": 8, "SH": 9}[fam]
                for v, dv in zip("abc", (-0.03, 0.0, 0.03)):
                    for run in (1, 2):
                        x = lat + sh + dv + rng.normal(0, 0.25)
                        pr = np.exp(-((np.arange(4) - x) ** 2) / sharp)
                        pr /= pr.sum()
                        rows.append({"prompt_id": f"{fam}_{v}", "level": level, "qid": f"q{q}", "docid": f"d{q}_{d}", "run": run,
                                     "grade": float(np.clip(np.round(x), 0, 3)), "egrade": float(pr @ np.arange(4)), "human": h})
    return pd.DataFrame(rows)


def cmd_selftest(args) -> None:
    n_ok = [0]

    def check(cond, msg):
        print(("  ok  " if cond else "  FAIL ") + msg)
        if not cond:
            sys.exit(1)
        n_ok[0] += 1

    rng = np.random.default_rng(1)
    s, h = rng.normal(size=300), rng.integers(0, 4, size=300)
    brute = np.mean([(a > b) + 0.5 * (a == b) for i in range(300) for j in range(300) if h[i] > h[j] for a, b in [(s[i], s[j])]])
    check(abs(ordinal_auc(s, h) - brute) < 1e-12 and abs(ordinal_auc(np.round(s), h) - np.mean([(a > b) + 0.5 * (a == b) for i in range(300) for j in range(300) if h[i] > h[j]
          for a, b in [(round(s[i]), round(s[j]))]])) < 1e-12, "ordinal AUC equals the pair count, with and without ties")

    sc = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    pos = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 1], dtype=float)
    t_al, t_re, t_pr = (pick_cut(sc, pos, nd, 0.55) for nd in NEEDS)
    check((sc >= t_al).sum() == 5 and ((sc >= t_re) * pos).sum() == 5 and (sc >= t_re).sum() == 6 and (sc >= t_pr).sum() == 6
          and pick_cut(np.array([1.0, 1, 1, 2, 2, 2]), np.array([0.0, 0, 0, 1, 1, 0]), "align", 1.5) == 1.5,
          "the cut: as many kept as positives for align; the strictest cut reaching the recall; the loosest cut holding the precision; cuts only between distinct scores")
    R = np.array([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]], dtype=float)
    check([pick_setting(R, pos, nd) for nd in NEEDS] == [1, 1, 1] and pick_setting(R[[0, 2]], pos, "recall") == 0 and pick_setting(R[[2, 0]], pos, "align") == 0
          and pick_setting(R[[0, 2]], pos, "precision") == 1 and pick_setting(np.vstack([R[0], R[0] * (1 - pos) + 0.2 * pos]), pos, "precision") == 0,
          "the setting: closest ratio for align; the best precision among those reaching the recall, else the highest recall; the best recall among those holding the precision")

    u = make_unit("synthetic", synthetic())
    sp = splits(u["qid"], 20, 3)
    check(all(not (set(u["qid"][a]) & set(u["qid"][b])) for a, b in sp) and u["pairs"] == 720 and set(u["knobs"]) >= {"none", "placebo", "tone", "instructions", "any wrapper",
          "cut G (one call, four grades)", "cut M6 (mean of the neutral calls)", "cut E1 (expected grade, one call)", "cut E6 (expected grade, neutral calls)"}
          and len(u["knobs"]["tone"]["ids"]) == 15 and len(u["knobs"]["instructions"]["ids"]) == 9, "a unit: its knobs, the neutral wrappers among the candidates of every family, calibration and evaluation queries disjoint")
    rows = run_unit(u, reps=120, n_labels=(200,))
    g = {(r["need"], r["knob"]): r for r in rows}
    rows2 = run_unit(u, reps=120, n_labels=(200,))
    check(rows == rows2, "the same seed gives the same table")
    none, tone, cut, plc = (g[("align", k)]["miss"][0] for k in ("none", "tone", "cut E1 (expected grade, one call)", "placebo"))
    check(none > 0.2 and cut < 0.1 and cut < tone < none and plc > tone and abs(g[("align", "cut E1 (expected grade, one call)")]["dauc"]) < 0.05,
          f"a lenient synthetic judge: |ratio - 1| neutral {none:.3f}, placebo {plc:.3f}, tone {tone:.3f}, cut on the expected grade {cut:.3f}")
    rr, rt = g[("recall", "cut E1 (expected grade, one call)")], g[("recall", "tone")]
    pp = g[("precision", "cut E1 (expected grade, one call)")]
    check(rr["recall"][0] > 0.86 and rr["precision"][0] >= rt["precision"][0] - 0.02 and pp["precision"][0] > 0.76 and 0 < pp["recall"][0] < 1,
          f"recall need: cut recall {rr['recall'][0]:.3f} precision {rr['precision'][0]:.3f} (tone {rt['precision'][0]:.3f}); precision need: cut precision {pp['precision'][0]:.3f}")
    strict = make_unit("strict", synthetic(seed=5, lenient=-0.45))
    new = make_unit("new provider", synthetic(seed=5, lenient=0.1))
    old_rows = synthetic(seed=5, lenient=-0.45).query("level == 3").rename(columns={"level": "politeness_level", "grade": "score"}).assign(parse_ok=True)
    sm = same_units([("old -> new", new, old_rows)])[0]
    srows = {r["knob"]: r for r in run_unit(sm, needs=("same",), reps=80, n_labels=(200,), pos=sm["pos"])}
    check(srows["none"]["miss"][0] > 0.15 and srows["cut E1 (expected grade, one call)"]["miss"][0] < 0.08 and sm["pairs"] == 720,
          f"change of provider, no human label: |ratio - 1| against the old provider as is {srows['none']['miss'][0]:.3f}, tone {srows['tone']['miss'][0]:.3f}, cut {srows['cut E1 (expected grade, one call)']['miss'][0]:.3f}")
    check(reach(u)["tone"]["ratio_min"] < reach(u)["placebo"]["ratio_min"] and reach(u)["instructions"]["ratio_max"] > reach(u)["tone"]["ratio_max"]
          and confusion(strict["knobs"]["none"]["R"], strict["pos"])[0][0] < 1 < confusion(new["knobs"]["none"]["R"], new["pos"])[0][0], "reach of the knobs on all pairs")
    quoted = f'The command waits for the entry titled "{R5_HEADING}".\n  {R5_HEADING} (indented)\n{R5_HEADING}x\n'
    check(not registered("# no such heading") and not registered(R5_HEADING, quoted) and registered(R5_HEADING, quoted + R5_HEADING + " — y\n") and registered(R6_HEADING, R6_HEADING),
          "the round-5 and round-6 commands wait for their Step B headings as lines of their own; a heading quoted in a sentence does not open them")
    print(f"selftest: {n_ok[0]} checks passed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("old", "r5", "local"):
        sp = sub.add_parser(name)
        sp.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
        sp.add_argument("--qrels-file", action="append", default=[], metavar="DATASET=PATH")
        sp.add_argument("--reps", type=int, default=REPS)
        sp.add_argument("--json", default=None)
        if name == "old":
            sp.add_argument("--datasets", default="dl21,dl22,antique")
    sub.add_parser("selftest")
    args = ap.parse_args()
    {"old": cmd_old, "r5": cmd_r5, "local": cmd_local, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
