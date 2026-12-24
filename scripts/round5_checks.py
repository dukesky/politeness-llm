#!/usr/bin/env python3
"""Round 5, post hoc checks of the comparison of levers (not registered; asked for in review).

Same units, needs and protocol as round5_adjust.py (a setting chosen on 200 labelled pairs of one half
of the queries, scored on the other half), on the units of round 5.  Three additions:

  [O] what the chosen setting looks like beyond the measure it was chosen for: held-out ratio, recall,
      precision, F1, the overlap of the judged relevant set with the assessors' (|A and B| / |A or B|)
      and Cohen's kappa of the two binary labellings, for every lever and need.
  [B] three more levers on the units with token probabilities:
        cut P2        a cut on the probability of grade 2 or more (one neutral call)
        prevalence    the cut on the expected grade that makes the judged share of the pairs to be
                      scored equal to the relevant share among the labelled pairs (need: set size)
        tone + cut    for every tone wrapper with token probabilities, the cut on its expected grade
                      chosen for the need; the wrapper kept is the one whose cut does best on the
                      labelled pairs (F1 for set size, precision for recall-first, recall for
                      precision-first)
  [Q] uncertainty from the sampling of queries in place of the spread over splits: the queries of a
      collection are resampled with replacement, the same resample for every judge of the collection
      (a query drawn more than once stays in one half of a split), and the whole procedure (splits,
      choice, scoring) is repeated on each resample; 95% percentile
      intervals for the mean held-out distance of each lever and for differences between levers, per
      unit, per collection (mean over its judges) and over all units.

    python scripts/round5_checks.py run --data-dir $DATA_DIR [--json OUT] [--boot 400] [--inner 30]
    python scripts/round5_checks.py selftest
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import round5_adjust as adj  # noqa: E402

N = 200
E1, M6, G = "cut E1 (expected grade, one call)", "cut M6 (mean of the neutral calls)", "cut G (one call, four grades)"
P2, PREV, COMBO = "cut P2 (probability of grade 2 or more, one call)", "prevalence cut on the expected grade", "tone + cut on the expected grade"
NEEDS = ("align", "recall", "precision")


# ───────────────────────────── measures at a chosen setting ─────────────────────────────

def measures(d: np.ndarray, pos: np.ndarray) -> dict:
    """d: decisions in [0, 1] per pair (a rate when a wrapper has two runs); pos: 0/1."""
    judged, tp, npos, n = d.sum(), (d * pos).sum(), pos.sum(), len(pos)
    ratio = judged / npos
    rec = tp / npos
    prec = tp / judged if judged > 0 else np.nan
    f1 = 2 * tp / (judged + npos) if judged + npos > 0 else np.nan
    overlap = tp / (judged + npos - tp) if judged + npos - tp > 0 else np.nan
    po = (tp + ((1 - d) * (1 - pos)).sum()) / n
    pe = (judged / n) * (npos / n) + (1 - judged / n) * (1 - npos / n)
    kappa = (po - pe) / (1 - pe) if pe < 1 else np.nan
    return {"ratio": ratio, "recall": rec, "precision": prec, "f1": f1, "overlap": overlap, "kappa": kappa}


def miss_of(need: str, m: dict) -> float:
    if need == "align":
        return abs(m["ratio"] - 1)
    if need == "recall":
        return max(0.0, adj.TARGET_RECALL - m["recall"])
    return max(0.0, adj.TARGET_PRECISION - (0.0 if np.isnan(m["precision"]) else m["precision"]))


def secondary(need: str, d: np.ndarray, pos: np.ndarray) -> float:
    """What a combined lever is chosen by on the labelled pairs, once its cut has met the need."""
    m = measures(d, pos)
    v = {"align": m["f1"], "recall": m["precision"], "precision": m["recall"]}[need]
    return -1.0 if np.isnan(v) else float(v)


def decide(u: dict, name: str, need: str, cal: np.ndarray, ev: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Decisions of lever `name` on the pairs `ev`, its setting chosen on the labelled pairs `cal`."""
    kb = u["knobs"].get(name)
    if kb is not None and kb["kind"] == "set":
        return kb["R"][adj.pick_setting(kb["R"][:, cal], pos[cal], need), ev]
    if kb is not None:
        return (kb["score"][ev] >= adj.pick_cut(kb["score"][cal], pos[cal], need, kb["default"])).astype(float)
    x = u["extra"]
    if name == P2:
        return (x["p2"][ev] >= adj.pick_cut(x["p2"][cal], pos[cal], need, 0.5)).astype(float)
    if name == PREV:
        share = pos[cal].mean()
        s = u["knobs"][E1]["score"][ev]
        k = int(round(share * len(s)))
        if k <= 0:
            return np.zeros(len(s))
        t = np.sort(s)[::-1][min(k, len(s)) - 1]
        return (s >= t).astype(float)
    if name == COMBO:
        best, out = None, None
        for w, e in x["egrade_by_wrapper"].items():
            t = adj.pick_cut(e[cal], pos[cal], need, 1.5)
            v = (secondary(need, (e[cal] >= t).astype(float), pos[cal]), w in x["neutral"])      # ties: a neutral wrapper
            if best is None or v > best:
                best, out = v, (e[ev] >= t).astype(float)
        return out
    raise KeyError(name)


def levers(u: dict, need: str) -> list:
    names = [k for k in u["knobs"] if not k.startswith("cut E6") and not k.startswith("cut P3")]
    if "extra" in u:
        names += [P2] + ([PREV] if need == "align" else []) + ([COMBO] if len(u["extra"]["egrade_by_wrapper"]) > 3 else [])
    return names


def chosen(u: dict, reps: int) -> list:
    """[O] and [B]: medians over the splits of the held-out measures of every lever, for every need."""
    pos, rows = u["pos"], []
    sp = adj.splits(u["qid"], reps, adj.SEED)
    for need in NEEDS:
        acc = {k: [] for k in levers(u, need)}
        for pool, ev in sp:
            cal = pool[:N]
            if pos[cal].sum() <= 0 or pos[ev].sum() <= 0:
                continue
            for name in acc:
                m = measures(decide(u, name, need, cal, ev, pos), pos[ev])
                acc[name].append([miss_of(need, m)] + [m[k] for k in ("ratio", "recall", "precision", "f1", "overlap", "kappa")])
        base = np.array(acc["none"])
        for name, v in acc.items():
            a = np.array(v)
            med = lambda j: float(np.nanmedian(a[:, j]))
            rows.append({"unit": u["label"], "need": need, "lever": name, "splits": len(a), "miss": med(0), "ratio": med(1), "recall": med(2), "precision": med(3),
                         "f1": med(4), "overlap": med(5), "kappa": med(6), "f1_gain": float(np.nanmedian(a[:, 4] - base[:, 4])),
                         "overlap_gain": float(np.nanmedian(a[:, 5] - base[:, 5])), "overlap_higher": float((a[:, 5] > base[:, 5] + 1e-12).mean())})
    return rows


# ───────────────────────────── [Q] resampling the queries ─────────────────────────────

def restrict(u: dict, idx: np.ndarray, qid: np.ndarray) -> dict:
    """The unit on the pairs idx (with repeats), their queries renamed qid."""
    v = {"label": u["label"], "qid": qid, "pos": u["pos"][idx], "knobs": {}}
    for name, kb in u["knobs"].items():
        v["knobs"][name] = {**kb, **({"R": kb["R"][:, idx]} if kb["kind"] == "set" else {"score": kb["score"][idx]})}
    if "extra" in u:
        v["extra"] = {"p2": u["extra"]["p2"][idx], "neutral": u["extra"]["neutral"], "egrade_by_wrapper": {w: e[idx] for w, e in u["extra"]["egrade_by_wrapper"].items()}}
    return v


def mean_miss(u: dict, names: list, need: str, reps: int, seed: int) -> np.ndarray:
    """Mean over `reps` splits of the held-out distance from the need, one value per lever."""
    pos, acc = u["pos"], []
    for pool, ev in adj.splits(u["qid"], reps, seed):
        cal = pool[:N]
        if pos[cal].sum() <= 0 or pos[ev].sum() <= 0:
            continue
        acc.append([miss_of(need, measures(decide(u, k, need, cal, ev, pos), pos[ev])) for k in names])
    return np.mean(acc, axis=0) if acc else np.full(len(names), np.nan)


def query_bootstrap(units: list, need: str, names: list, boot: int, inner: int, seed: int) -> dict:
    """Units of one collection, resampled jointly: {unit label: boot x levers array of mean held-out distances}."""
    rng = np.random.default_rng(seed)
    queries = sorted(set().union(*[set(u["qid"]) for u in units]))
    where = [{q: np.flatnonzero(u["qid"] == q) for q in queries} for u in units]
    out = {u["label"]: [] for u in units}
    for b in range(boot):
        draw = rng.choice(len(queries), size=len(queries), replace=True)
        for u, w in zip(units, where):
            parts = [w[queries[q]] for q in draw]
            idx = np.concatenate(parts)
            # a query drawn twice keeps one name, so that its pairs stay in one half of every split
            qid = np.concatenate([np.full(len(p), queries[q]) for q, p in zip(draw, parts)])
            out[u["label"]].append(mean_miss(restrict(u, idx, qid), names, need, inner, seed + 1 + b))
    return {k: np.array(v) for k, v in out.items()}


def interval(x: np.ndarray) -> list:
    x = x[np.isfinite(x)]
    return [float(np.mean(x)), float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def resampled(units: list, boot: int, inner: int) -> list:
    """[Q] per unit, per collection and over all units: intervals for each lever and for differences."""
    out = []
    lp = [u for u in units if E1 in u["knobs"]]
    for need, group, names, pairs in (("align", lp, ["none", "tone", E1], [("tone", E1), ("none", E1), ("none", "tone")]),
                                      ("recall", lp, ["none", "tone", E1], [("tone", E1)])):
        by_ds = {}
        for u in group:
            by_ds.setdefault((u["label"].split(" | ") + ["all"])[1], []).append(u)
        draws = {}
        for ds, us in by_ds.items():
            draws.update(query_bootstrap(us, need, names, boot, inner, adj.SEED + {"dl21": 1, "antique": 2, "dl22": 3}.get(ds, 9)))
        col = {k: i for i, k in enumerate(names)}

        def emit(scope, arr):                                   # arr: boot x levers (a mean over units for pooled scopes)
            row = {"need": need, "scope": scope, "levers": {k: interval(arr[:, col[k]]) for k in names}, "differences": {}}
            for a, b in pairs:
                d = arr[:, col[a]] - arr[:, col[b]]
                row["differences"][f"{a} - {b}"] = interval(d) + [float((d > 0).mean())]
            out.append(row)

        for u in group:
            emit(u["label"], draws[u["label"]])
        for ds, us in by_ds.items():
            if len(us) > 1:
                emit(f"{ds}: mean of {len(us)} judges", np.mean([draws[u["label"]] for u in us], axis=0))
        emit(f"all {len(group)} units", np.mean([draws[u["label"]] for u in group], axis=0))
    return out


# ───────────────────────────── loading ─────────────────────────────

def grade_probs(glp) -> np.ndarray | None:
    """The four grade probabilities at the answer's grade token, renormalised (as round5_analysis.expected_grade)."""
    if not glp:
        return None
    p = np.zeros(4)
    for tok, lp in glp[-1].get("top") or []:
        t = str(tok).strip()
        if t in ("0", "1", "2", "3") and lp is not None:
            p[int(t)] += float(np.exp(lp))
    return p / p.sum() if p.sum() > 0 else None


def p2_of_one_call(data_dir: Path, root: str, judge: str, ds: str, prompt_id: str, run: int) -> dict:
    out = {}
    fp = data_dir / root / "raw" / judge.replace("/", "_") / f"{prompt_id}__run{run}.jsonl"
    with open(fp, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("dataset") != ds or not r.get("parse_ok"):
                continue
            p = grade_probs(r.get("grade_logprobs"))
            if p is not None:
                out[f"{r['qid']}\t{r['docid']}"] = float(p[2] + p[3])
    return out


def with_extras(units: list, data_dir: Path) -> list:
    """Adds to every unit with token probabilities: P(grade >= 2) of the neutral call the cut E1 uses, and the
    expected grade of one call of every wrapper that has it for all pairs."""
    ra, _ = adj.analysis()
    for u in units:
        if E1 not in u["knobs"] or "frame" not in u or " | " not in u["label"]:
            continue
        judge_short, ds, where = u["label"].split(" | ")[:3]
        judge = {ra.short(j): j for j in (ra.V4, ra.V41, ra.QWEN)}[judge_short]
        root = "round5_cohere" if where.startswith("Cohere") else "round5"
        df = u["frame"].assign(pair=lambda d: d.qid.astype(str) + "\t" + d.docid.astype(str))
        key = pd.Index(u["key"])
        neutral = sorted(df[df.level == 3].prompt_id.unique())
        first = df[df.prompt_id == neutral[0]]
        run = int(first.run.min())
        p2 = pd.Series(p2_of_one_call(data_dir, root, judge, ds, neutral[0], run)).reindex(key).to_numpy()
        eg = {}
        for w, g in df[df.egrade.notna()].groupby("prompt_id"):
            e = g[g.run == g.run.min()].groupby("pair").egrade.first().reindex(key).to_numpy().astype(float)
            if np.isfinite(e).all():
                eg[w] = e
        if np.isfinite(p2).all() and neutral[0] in eg:
            u["extra"] = {"p2": p2, "egrade_by_wrapper": eg, "neutral": set(neutral)}
    return units


def load_units(data_dir: Path, qrels: dict) -> list:
    orig = adj.make_unit

    def capture(label, df, note=""):
        u = orig(label, df, note)
        if u:
            u["frame"] = df
        return u

    adj.make_unit = capture
    try:
        units, _ = adj.units_r5(data_dir, qrels)
    finally:
        adj.make_unit = orig
    return with_extras([u for u in units if f", {adj.ASIDE} " not in u["label"]], data_dir)


# ───────────────────────────── commands ─────────────────────────────

def cmd_run(args) -> None:
    if not adj.registered(adj.R5_HEADING):
        sys.exit(f"STOP: '{adj.R5_HEADING}' is not in paper/PREDICTIONS.md.")
    units = load_units(Path(args.data_dir), dict(x.split("=", 1) for x in args.qrels_file))
    out = {"chosen": [], "resampled": []}
    print("ROUND 5, POST HOC CHECKS (not registered)")
    print(f"\n[O] [B] the chosen setting on held-out queries, medians over {args.reps} splits (n = {N} labelled pairs)")
    for u in units:
        rows = chosen(u, args.reps)
        out["chosen"] += rows
        print(f"\n== {u['label']}" + ("" if "extra" not in u else f"  (wrappers with expected grades: {len(u['extra']['egrade_by_wrapper'])})"))
        for need in NEEDS:
            print(f"   need: {need}")
            for r in rows:
                if r["need"] == need:
                    print(f"     {r['lever']:<52} miss {r['miss']:.3f}  ratio {r['ratio']:.2f}  recall {r['recall']:.3f}  precision {r['precision']:.3f}  F1 {r['f1']:.3f} ({r['f1_gain']:+.3f})"
                          f"  overlap {r['overlap']:.3f} ({r['overlap_gain']:+.3f}; higher than neutral in {r['overlap_higher']:.2f})  kappa {r['kappa']:.3f}")
    print(f"\n[Q] queries resampled ({args.boot} resamples, {args.inner} splits each): mean held-out distance from the need [95% interval]")
    out["resampled"] = resampled(units, args.boot, args.inner)
    for r in out["resampled"]:
        lv = "  ".join(f"{k.split(' (')[0]} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" for k, v in r["levers"].items())
        df = "  ".join(f"{k.replace(' (expected grade, one call)', '')} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] (>0 in {v[3]:.2f})" for k, v in r["differences"].items())
        print(f"   {r['need']:<7} {r['scope']:<42} {lv}  |  {df}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        print("wrote", args.json)


def cmd_selftest(args) -> None:
    ok = True

    def check(c, msg):
        nonlocal ok
        ok &= bool(c)
        print(("ok   " if c else "FAIL ") + msg)

    d, pos = np.array([1, 1, 0, 0, 1.0]), np.array([1, 0, 0, 0, 1.0])
    m = measures(d, pos)
    check(abs(m["ratio"] - 1.5) < 1e-12 and abs(m["recall"] - 1) < 1e-12 and abs(m["precision"] - 2 / 3) < 1e-12, "ratio, recall, precision of a small case")
    check(abs(m["f1"] - 0.8) < 1e-12 and abs(m["overlap"] - 2 / 3) < 1e-12, "F1 and overlap of a small case")
    check(abs(measures(pos, pos)["kappa"] - 1) < 1e-12 and abs(measures(pos, pos)["overlap"] - 1) < 1e-12, "identical labellings: kappa 1, overlap 1")
    u = adj.make_unit("synthetic", adj.synthetic(seed=2, lenient=0.5))
    rows = {r["knob"]: r for r in adj.run_unit(u, needs=("align",), n_labels=(N,), reps=60)}
    mine = {r["lever"]: r for r in chosen(u, 60) if r["need"] == "align"}
    check(all(abs(mine[k]["miss"] - rows[k]["miss"][0]) < 1e-9 for k in ("none", "tone", E1) if k in rows and k in mine), "the medians of round5_adjust.run_unit are reproduced")
    rng = np.random.default_rng(1)
    e = u["knobs"][E1]["score"]
    u["extra"] = {"p2": 1 / (1 + np.exp(-4 * (e - 1.5))), "neutral": {"n"}, "egrade_by_wrapper": {"n": e, "a": e + rng.normal(scale=0.02, size=len(e)), "b": e - 0.2, "c": e * 1.1}}
    more = {r["lever"]: r for r in chosen(u, 40) if r["need"] == "align"}
    check(abs(more[P2]["miss"] - more[E1]["miss"]) < 0.03, "a monotone transform of the expected grade gives nearly the same cut")
    check(more[PREV]["miss"] < more["none"]["miss"] and more[COMBO]["miss"] < more["none"]["miss"], "the prevalence cut and tone + cut move the judge toward the need")
    q = resampled([u], boot=12, inner=6)
    a = [r for r in q if r["need"] == "align"][0]
    check(a["levers"][E1][0] < a["levers"]["none"][0] and len(a["differences"]["tone - " + E1]) == 4, "query resampling returns intervals; the cut is closer than neutral")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data-dir", required=True)
    r.add_argument("--qrels-file", action="append", default=[])
    r.add_argument("--json")
    r.add_argument("--reps", type=int, default=adj.REPS)
    r.add_argument("--boot", type=int, default=400)
    r.add_argument("--inner", type=int, default=30)
    r.set_defaults(func=cmd_run)
    s = sub.add_parser("selftest")
    s.set_defaults(func=cmd_selftest)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
