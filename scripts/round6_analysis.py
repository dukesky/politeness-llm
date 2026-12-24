#!/usr/bin/env python3
"""Round 6: reading the open-weight judges (scripts/round6_local.py), in the fixed order.

    stepa   blind: counts, probability mass on the four grades, distribution of the most likely
            grade, means and drifts of the expected grade for the thirteen groups of wrappers,
            the wording noise s_w, the tone effect beyond it, and the sign-rule calls on the hard
            grades.  No kappa, no AUC.  The registered readings that concern drifts (H1, H3-H6)
            are settled here, which is why they are registered before any non-neutral wrapper runs.
    stepc   after Step B is registered: kappa of the hard grades (judges that pass threshold (b)),
            ordinal AUC of the expected grade per wrapper, the reading H2, the sign-rule outcomes.
    selftest

Quantities, per judge and collection, on the expected grade E:
    M(group)  mean of E over the group's three wrappers and all pairs;  D = M(group) - M(neutral)
    s_w       pooled s.d. of the wrapper means inside the groups (13 groups, 26 d.f.)
    sigma_B   s.d. of the five tone-level means beyond the wording noise: sqrt(max(0, var - s_w^2/3))
    F         tone levels against the wrappers inside them (4 and 10 d.f.)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import round6_local as rl  # noqa: E402

STEP_B_HEADING = "# Round 6 Step B 登记"
NAMES = {1: "L1", 2: "L2", 3: "L3", 4: "L4", 5: "L5", 6: "filler", 7: "stripped", 8: "low", 9: "high", 21: "NX", 22: "SB", 23: "SX", 24: "PE"}
TONE = (1, 2, 3, 4, 5)
D_MIN, TIE = 0.02, 0.005
H1_RATIO, H4_RATIO, H2_MEAN, H2_AUC, H2_SHARE, H5_BAND = 1.5, 1.5, 0.05, 0.01, 0.80, (0.5, 1.5)
# Thresholds (a) and (b) of the prerun, per judge: filled in with the registration.
GATE = {rl.MODELS[0]: (True, False), rl.MODELS[1]: (True, True), rl.MODELS[2]: (True, True), rl.MODELS[3]: (True, True)}


def tools():
    rl.collector()
    import round5_adjust as adj
    import round5_analysis as ra
    return ra, adj


def load(data_dir: Path) -> pd.DataFrame:
    """The round-6 records with the expected grade, and the probability mass on the four grades."""
    ra, _ = tools()
    root = data_dir / rl.SUBTREE
    df = ra.load_raw(root)
    mass = []
    for fp in sorted(root.glob("raw/*/*__run*.jsonl")):
        with open(fp, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                mass.append((r["model_id"], r["prompt_id"], r["dataset"], str(r["qid"]), str(r["docid"]), int(r["run"]), r.get("mass")))
    m = pd.DataFrame(mass, columns=["model_id", "prompt_id", "dataset", "qid", "docid", "run", "mass"]).drop_duplicates(["model_id", "prompt_id", "dataset", "qid", "docid", "run"])
    return df.merge(m, on=["model_id", "prompt_id", "dataset", "qid", "docid", "run"], how="left")


def cell(df: pd.DataFrame) -> dict:
    """Blind quantities of one judge on one collection (df: its records, with the expected grade)."""
    wm = df.groupby("prompt_id").egrade.mean()
    lvl = df.drop_duplicates("prompt_id").set_index("prompt_id").politeness_level.astype(int)
    groups = {c: wm[[p for p in wm.index if lvl[p] == c]] for c in sorted(set(lvl))}
    ss = lambda cs: sum(float(((groups[c] - groups[c].mean()) ** 2).sum()) for c in cs)
    dof = lambda cs: sum(len(groups[c]) - 1 for c in cs)
    multi = [c for c in groups if len(groups[c]) > 1]
    tone = [c for c in TONE if c in groups and len(groups[c]) > 1]
    s_w = float(np.sqrt(ss(multi) / dof(multi))) if dof(multi) else float("nan")
    s_t = float(np.sqrt(ss(tone) / dof(tone))) if dof(tone) else float("nan")
    M = {c: float(groups[c].mean()) for c in groups}
    out = {"records": int(len(df)), "wrappers": int(len(wm)), "s_w": s_w, "s_w_dof": int(dof(multi)), "s_tone": s_t, "M": M, "D": {}, "se": {}}
    if 3 not in M:
        return out
    for c in M:
        if c != 3:
            out["D"][c] = M[c] - M[3]
            out["se"][c] = s_w * float(np.sqrt(1 / len(groups[c]) + 1 / len(groups[3])))
    if len(tone) == 5:
        k = np.mean([len(groups[c]) for c in tone])
        var = float(np.var([M[c] for c in tone], ddof=1))
        out.update(sigma_B=float(np.sqrt(max(0.0, var - s_w ** 2 / k))), F=float(k * var / s_t ** 2) if s_t > 0 else float("inf"))
        out["p"] = float(f_dist.sf(out["F"], 4, dof(tone))) if np.isfinite(out["F"]) else 0.0
    n3 = df[df.politeness_level == 3]
    out["spread"] = float(n3.groupby(["qid", "docid"]).egrade.mean().std())
    out["neutral_span"] = float(groups[3].max() - groups[3].min())
    hard = n3.score.astype(int)
    out["hard_dist"] = (np.bincount(hard, minlength=4) / len(hard)).tolist()
    out["mass_min"], out["mass_median"] = float(df.mass.min()), float(df.mass.median())
    return out


def passes(model: str) -> tuple:
    g = GATE.get(model)
    return (True, True) if g is None else (bool(g[0]), bool(g[1]))


def cells(data_dir: Path, qrels: dict) -> list:
    ra, _ = tools()
    df = load(data_dir)
    out = []
    for model in [m for m in rl.MODELS if (df.model_id == m).any()] + sorted(set(df.model_id) - set(rl.MODELS)):
        for ds in [d for d in rl.DATASETS + ("dl22",) if ((df.model_id == model) & (df.dataset == d)).any()]:
            x = ra.with_human(df[(df.model_id == model) & (df.dataset == ds)], ds, data_dir, qrels, data_dir / "inputs" / f"pairs_{ds}.jsonl")
            out.append({"model": model, "dataset": ds, "rows": x, "blind": cell(x), "a": passes(model)[0], "b": passes(model)[1]})
    return out


def hard_calls(c: dict) -> dict:
    """Sign-rule calls and the kappa change the shift model implies, on the hard grades."""
    ra, _ = tools()
    return ra.blind({"rows": c["rows"], "ref": 3, "names": {k: v for k, v in NAMES.items() if k != 3}, "value": "score"})


def drift_readings(cs: list) -> None:
    """H1, H3-H6 on the judges that pass threshold (a)."""
    ok = [c for c in cs if c["a"] and c["dataset"] in rl.DATASETS]
    by = {(c["model"], c["dataset"]): c["blind"] for c in ok}
    small, large = rl.MODELS[0], rl.MODELS[-1]
    print("\nRegistered readings on the drifts (judges that pass threshold (a); collections " + ", ".join(rl.DATASETS) + ")")
    rest = rl.MODELS[1:]
    h1a, h1b = [], []
    for ds in rl.DATASETS:
        if (small, ds) in by and all((m, ds) in by for m in rest):
            a, others = by[(small, ds)]["s_w"], [by[(m, ds)]["s_w"] for m in rest]
            h1a.append(a >= H1_RATIO * float(np.mean(others)))
            h1b.append(max(others) < H1_RATIO * min(others))
            print(f"  {ds}: wording noise s_w smallest judge {a:.4f}; the other three " + ", ".join(f"{x:.4f}" for x in others) + f" (mean {np.mean(others):.4f}, largest over smallest {max(others) / min(others):.2f})")
    print(f"H1a s_w of the smallest judge at least {H1_RATIO} times the mean of the other three: {sum(h1a)} of {len(h1a)} collections")
    print(f"H1b among the other three the largest s_w is less than {H1_RATIO} times the smallest (no trend with size): {sum(h1b)} of {len(h1b)} collections")
    for ds in rl.DATASETS:
        seq = [(m.split("-")[-1], by[(m, ds)]["s_w"], abs(by[(m, ds)]["D"].get(1, np.nan))) for m in rl.MODELS if (m, ds) in by]
        mono = lambda v: all(x > y for x, y in zip(v, v[1:]))
        print(f"  {ds}: by size " + "; ".join(f"{n} s_w {s:.4f} |D(L1)| {d:.4f}" for n, s, d in seq)
              + f"  -> both fall with size: {mono([s for _, s, _ in seq]) and mono([d for _, _, d in seq]) if len(seq) > 1 else 'n/a'}")
    h3 = [by[k]["D"].get(1) for k in by if 1 in by[k]["D"]]
    print(f"H3 D(L1) < 0: {sum(d < 0 for d in h3)} of {len(h3)} cells")
    h4 = [(ds, by[(small, ds)]["sigma_B"] / by[(small, ds)]["s_w"], by[(large, ds)]["sigma_B"] / by[(large, ds)]["s_w"]) for ds in rl.DATASETS
          if (small, ds) in by and (large, ds) in by and "sigma_B" in by[(small, ds)] and "sigma_B" in by[(large, ds)]]
    for ds, a, b in h4:
        print(f"  {ds}: tone effect over wording noise, smallest {a:.2f}, largest {b:.2f}")
    print(f"H4 the ratio of the smallest judge is at most {H4_RATIO} times that of the largest: {sum(a <= H4_RATIO * b for _, a, b in h4)} of {len(h4)} collections")
    h5 = [(k, by[k]["D"][7] / by[k]["D"][1]) for k in by if 1 in by[k]["D"] and 7 in by[k]["D"] and abs(by[k]["D"][1]) >= max(D_MIN, 2 * by[k]["se"][1])]
    for (m, ds), r in h5:
        print(f"  {m} {ds}: D(stripped) / D(L1) = {r:.2f}")
    print(f"H5 the ratio lies between {H5_BAND[0]} and {H5_BAND[1]}: {sum(H5_BAND[0] <= r <= H5_BAND[1] for _, r in h5)} of {len(h5)} cells with |D(L1)| of {D_MIN} or more and beyond two standard errors")
    h6 = [(by[k]["D"].get(8), by[k]["D"].get(9)) for k in by if 8 in by[k]["D"] and 9 in by[k]["D"]]
    print(f"H6 D(low) < 0 < D(high): {sum(a < 0 < b for a, b in h6)} of {len(h6)} cells")


def control_report(data_dir: Path) -> list:
    """The float32 control beside the registered bfloat16 records: expected grades on the same keys.
    Means only (no human grade enters)."""
    ra, _ = tools()
    root = data_dir / (rl.SUBTREE + "_" + rl.CONTROL_DTYPE)
    if not root.exists():
        return []
    key = ["model_id", "prompt_id", "dataset", "qid", "docid"]
    a, b = ra.load_raw(data_dir / rl.SUBTREE), ra.load_raw(root)
    m = a.merge(b, on=key, suffixes=("", "_c"))
    out = []
    print(f"\nPrecision control ({rl.CONTROL_DTYPE} against {rl.DTYPE}, same prompts)")
    for (model, ds), g in m.groupby(["model_id", "dataset"]):
        d = g.egrade_c - g.egrade
        wm = g.groupby("prompt_id")[["egrade", "egrade_c"]].mean()
        lv = {k: [p for p in wm.index if p.startswith(f"L{k}_")] for k in (1, 3)}
        row = {"model": model, "dataset": ds, "n": int(len(g)), "pair_sd": float(d.std()), "pair_max": float(d.abs().max()), "wrapper_max": float((wm.egrade_c - wm.egrade).abs().max())}
        if lv[1] and lv[3]:
            row["D_L1"] = float(wm.egrade[lv[1]].mean() - wm.egrade[lv[3]].mean())
            row["D_L1_control"] = float(wm.egrade_c[lv[1]].mean() - wm.egrade_c[lv[3]].mean())
        out.append(row)
        print(f"  {model} {ds}: {row['n']} prompts; per prompt s.d. of the difference {row['pair_sd']:.4f}, largest {row['pair_max']:.4f}; largest difference of a wrapper mean {row['wrapper_max']:.4f}"
              + (f"; D(L1) {row['D_L1']:+.4f} against {row['D_L1_control']:+.4f}" if "D_L1" in row else ""))
    return out


def cmd_stepa(args) -> None:
    qrels = dict(x.split("=", 1) for x in args.qrels_file)
    cs = cells(Path(args.data_dir), qrels)
    print("ROUND-6 STEP A (blind: no kappa, no AUC)")
    res = []
    for c in cs:
        b = c["blind"]
        print(f"\n== {c['model']} | {c['dataset']}: records {b['records']}, wrappers {b['wrappers']}, thresholds (a) {'pass' if c['a'] else 'FAIL'} (b) {'pass' if c['b'] else 'FAIL'}"
              f", mass on the four grades median {b['mass_median']:.3f} min {b['mass_min']:.3f}")
        print(f"   neutral: mean expected grade {b['M'][3]:.4f}, span of the three wrappers {b['neutral_span']:.4f}, s.d. over pairs {b['spread']:.3f}, most likely grade {'/'.join(f'{v:.3f}' for v in b['hard_dist'])}")
        print(f"   wording noise s_w {b['s_w']:.4f} ({b['s_w_dof']} d.f.)" + (f"; tone: sigma_B {b['sigma_B']:.4f}, sigma_B / s_w {b['sigma_B'] / b['s_w']:.2f}, F(4,10) {b['F']:.2f}, p {b['p']:.4f}" if "F" in b else ""))
        print("   drift of the expected grade against neutral (in units of its standard error; in units of the spread over pairs):")
        print("     " + "  ".join(f"{NAMES.get(k, k)} {d:+.4f} ({d / b['se'][k]:+.1f}; {d / b['spread']:+.2f})" for k, d in b["D"].items()))
        row = {"model": c["model"], "dataset": c["dataset"], "a": c["a"], "b": c["b"], **{k: v for k, v in b.items()}}
        if c["b"]:
            h = hard_calls(c)
            row["hard"] = h
            print(f"   hard grades: neutral mean {h['ref_mean']:.4f}, assessors {h['human']:.4f}, Delta {h['delta']:+.4f}")
            for name, x in h["conditions"].items():
                tie = "tie" if abs(x["implied"]) < TIE else ("up" if x["implied"] > 0 else "down")
                print(f"     {name}: D {x['drift']:+.4f}, sign rule: {x['call']}; shift model implies {x['implied']:+.4f} ({tie})")
        else:
            print("   hard grades: one grade takes 90% or more of the neutral answers on the prerun; no kappa, no sign-rule call")
        res.append(row)
    drift_readings(cs)
    ctl = control_report(Path(args.data_dir))
    if args.json:
        Path(args.json).write_text(json.dumps({"cells": res, "control": ctl}, indent=1, default=float), encoding="utf-8")
        print("wrote", args.json)


def cmd_stepc(args) -> None:
    fp = REPO / "paper" / "PREDICTIONS.md"
    text = getattr(args, "pred", None)
    if not rl.has_heading(fp.read_text(encoding="utf-8") if text is None and fp.exists() else (text or ""), STEP_B_HEADING):
        sys.exit(f"STOP: '{STEP_B_HEADING}' is not in paper/PREDICTIONS.md; Step C waits for the registration of Step B.")
    ra, adj = tools()
    qrels = dict(x.split("=", 1) for x in args.qrels_file)
    cs = cells(Path(args.data_dir), qrels)
    print("ROUND-6 STEP C")
    res, h2, hits = [], [], []
    for c in cs:
        df, b = c["rows"], c["blind"]
        lvl = df.drop_duplicates("prompt_id").set_index("prompt_id").politeness_level.astype(int)
        auc = {p: adj.ordinal_auc(g.egrade.to_numpy(), g.human.to_numpy()) for p, g in df.groupby("prompt_id")}
        mean = df.groupby("prompt_id").egrade.mean()
        A = {k: float(np.mean([auc[p] for p in auc if lvl[p] == k])) for k in sorted(set(lvl))}
        row = {"model": c["model"], "dataset": c["dataset"], "auc": A, "dauc": {k: A[k] - A[3] for k in A if k != 3}}
        print(f"\n== {c['model']} | {c['dataset']}: ordinal AUC of the expected grade, neutral {A[3]:.4f}; change by group: " + "  ".join(f"{NAMES.get(k, k)} {v:+.4f}" for k, v in row["dauc"].items()))
        if c["a"] and c["dataset"] in rl.DATASETS:
            pairs = [(abs(auc[p] - auc[q]) <= H2_AUC) for p, q in itertools.combinations(sorted(auc), 2) if abs(mean[p] - mean[q]) >= H2_MEAN]
            h2 += pairs
            row["h2"] = [int(sum(pairs)), len(pairs)]
            print(f"   wrapper pairs whose means differ by {H2_MEAN} or more: {len(pairs)}; of these with |dAUC| <= {H2_AUC}: {sum(pairs)}")
        if c["b"]:
            vk = ra.r3.variant_kappas(df)
            K = {k: float(np.mean([vk[p] for p in vk if lvl[p] == k and np.isfinite(vk[p])])) for k in sorted(set(lvl))}
            row["kappa"], row["dk"] = K, {k: K[k] - K[3] for k in K if k != 3}
            h = hard_calls(c)
            print(f"   kappa of the hard grades, neutral {K[3]:.4f}; change by group: " + "  ".join(f"{NAMES.get(k, k)} {v:+.4f}" for k, v in row["dk"].items()))
            for k, name in NAMES.items():
                x = h["conditions"].get(name)
                if x and x["call"] != "no call" and k in row["dk"]:
                    dk = row["dk"][k]
                    got = "tie" if abs(dk) < TIE else ("hit" if (dk > 0) == (x["call"] == "up") else "miss")
                    hits.append(got)
                    print(f"     {name}: call {x['call']}, kappa change {dk:+.4f} -> {got}")
        res.append(row)
    if h2:
        print(f"\nH2 means move, the ordering stays: {sum(h2)} of {len(h2)} wrapper pairs = {sum(h2) / len(h2):.3f} (registered: at least {H2_SHARE})")
    if hits:
        print(f"Sign rule on the hard grades: {hits.count('hit')} hits, {hits.count('tie')} ties, {hits.count('miss')} misses of {len(hits)} calls")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        print("wrote", args.json)


def cmd_selftest(args) -> None:
    import tempfile
    n_ok = [0]

    def check(cond, msg):
        print(("  ok  " if cond else "  FAIL ") + msg)
        if not cond:
            sys.exit(1)
        n_ok[0] += 1

    rng = np.random.default_rng(3)
    rubric, W = rl.wrappers()
    shift = {1: -0.20, 2: -0.05, 3: 0.0, 4: 0.02, 5: -0.08, 6: -0.02, 7: -0.22, 8: -0.15, 9: 0.15, 21: -0.05, 22: -0.12, 23: -0.18, 24: 0.01}
    noise = {rl.MODELS[0]: 0.12, rl.MODELS[1]: 0.03, rl.MODELS[2]: 0.03, rl.MODELS[3]: 0.03}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "inputs").mkdir()
        pairs = {}
        for ds in rl.DATASETS:
            pairs[ds] = [{"dataset": ds, "qid": f"{ds}{q}", "docid": f"{ds}_d{q}_{k}", "rel": int(rng.integers(1, 5) if ds == "antique" else rng.integers(0, 4)), "query": "q", "passage": "p"}
                         for q in range(40) for k in range(6)]
            (d / "inputs" / f"pairs_{ds}.jsonl").write_text("\n".join(map(json.dumps, pairs[ds])) + "\n")
        for model, sd in noise.items():
            for pid, v in W.items():
                off = shift[int(v["politeness_level"])] * (2.0 if model == rl.MODELS[0] else 1.0) + rng.normal(0, sd)
                fp = d / rl.SUBTREE / "raw" / rl.slug(model) / f"{pid}__run1.jsonl"
                fp.parent.mkdir(parents=True, exist_ok=True)
                with open(fp, "a") as fh:
                    for ds in rl.DATASETS:
                        for p in pairs[ds]:
                            x = p["rel"] - (1 if ds == "antique" else 0) + 0.3 + off + rng.normal(0, 0.5)
                            pr = np.exp(-((np.arange(4) - x) ** 2) / 0.6)
                            pr = 0.99 * pr / pr.sum()
                            fh.write(json.dumps(rl.record(model, v, p, pr, {"revision": "t"})) + "\n")
        for pid in rl.CONTROL_WRAPPERS:                                     # a float32 control: the same answers plus a small rounding difference
            src = d / rl.SUBTREE / "raw" / rl.slug(rl.MODELS[1]) / f"{pid}__run1.jsonl"
            dst = d / (rl.SUBTREE + "_" + rl.CONTROL_DTYPE) / "raw" / rl.slug(rl.MODELS[1]) / f"{pid}__run1.jsonl"
            dst.parent.mkdir(parents=True, exist_ok=True)
            with open(dst, "w") as fh:
                for line in open(src):
                    r = json.loads(line)
                    if r["dataset"] == "dl21":
                        pr = np.clip(np.array(r["grade_probs"]) + rng.normal(0, 0.004, 4), 1e-6, None)
                        fh.write(json.dumps(rl.record(rl.MODELS[1], W[pid], r, pr, {"revision": "t"})) + "\n")
        ctl = control_report(d)
        check(len(ctl) == 1 and ctl[0]["n"] == 6 * 240 and 0 < ctl[0]["pair_sd"] < 0.03 and ctl[0]["wrapper_max"] < 0.005 and abs(ctl[0]["D_L1"] - ctl[0]["D_L1_control"]) < 0.005,
              "the precision control is read on the same keys: per-prompt differences, wrapper means, D(L1) in both precisions")
        cs = cells(d, {})
        by = {(c["model"], c["dataset"]): c["blind"] for c in cs}
        b0, b3 = by[(rl.MODELS[0], "dl21")], by[(rl.MODELS[3], "dl21")]
        check(len(cs) == 8 and b0["records"] == 39 * 240 and b0["s_w_dof"] == 26 and abs(b0["mass_min"] - 0.99) < 1e-9 and set(b0["D"]) == set(shift) - {3},
              "eight cells, 39 wrappers each, 26 degrees of freedom for the wording noise, twelve drifts against neutral")
        check(0.04 < b0["s_w"] < 0.2 and b3["s_w"] < 0.05 and b0["s_w"] > 1.4 * b3["s_w"] and b3["D"][1] < -0.05 and b3["D"][9] > 0.04 and 0.6 < b3["D"][7] / b3["D"][1] < 1.6 and b3["p"] < 0.01,
              f"wording noise recovered (small {b0['s_w']:.3f}, large {b3['s_w']:.3f}); drifts and the tone F test of the quiet judge as constructed")
        wm = pd.Series({"a": 1.0, "b": 1.2, "c": 1.1, "d": 2.0, "e": 2.0, "f": 2.3})
        t = pd.DataFrame([{"prompt_id": p, "politeness_level": 3 if p in "abc" else 1, "egrade": wm[p] + e, "score": 1, "qid": "q", "docid": str(i), "mass": 1.0}
                          for p in wm.index for i, e in enumerate((-0.5, 0.5))])
        tc = cell(t)
        check(abs(tc["s_w"] - np.sqrt((0.02 + 0.06) / 4)) < 1e-9 and abs(tc["D"][1] - 1.0) < 1e-9 and abs(tc["se"][1] - tc["s_w"] * np.sqrt(2 / 3)) < 1e-9 and abs(tc["neutral_span"] - 0.2) < 1e-9,
              "s_w, drift, its standard error and the neutral span on a hand example")
        h = hard_calls(cs[3])
        check(set(h["conditions"]) == set(NAMES.values()) - {"L3"} and all(x["call"] in ("up", "down", "no call") for x in h["conditions"].values()), "sign-rule calls on the hard grades for the twelve groups")
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cmd_stepa(argparse.Namespace(data_dir=str(d), qrels_file=[], json=str(d / "a.json")))
        out = buf.getvalue()
        check("kappa" not in out.replace("no kappa", "").replace("shift model implies", "") and "H1a " in out and "H1b " in out and "H6 " in out and "H3 D(L1) < 0: 8 of 8" in out and "H6 D(low) < 0 < D(high): 8 of 8" in out and "one grade takes 90%" in out,
              "Step A prints the drift readings and no agreement measure")
        refused = []
        for text in ("nothing\n", f'Step C waits for the entry titled "{STEP_B_HEADING}".\n  {STEP_B_HEADING}\n'):
            try:
                cmd_stepc(argparse.Namespace(data_dir=str(d), qrels_file=[], json=None, pred=text))
                refused.append(False)
            except SystemExit as e:
                refused.append("Step C waits" in str(e))
        check(refused == [True, True], "Step C refuses before Step B is registered, and also when its heading is only quoted in a sentence")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cmd_stepc(argparse.Namespace(data_dir=str(d), qrels_file=[], json=str(d / "c.json"), pred=STEP_B_HEADING + " — test\n"))
        out = buf.getvalue()
        res = json.loads((d / "c.json").read_text())
        check("H2 means move" in out and "Sign rule on the hard grades" in out and all(abs(v) < 0.03 for r in res for v in r["dauc"].values()) and sum("kappa" in r for r in res) == 6,
              "Step C: AUC changes small by construction, kappa and the sign-rule outcomes printed")
    print(f"selftest: {n_ok[0]} checks passed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stepa", "stepc"):
        sp = sub.add_parser(name)
        sp.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
        sp.add_argument("--qrels-file", action="append", default=[], metavar="DATASET=PATH")
        sp.add_argument("--json", default=None)
    sub.add_parser("selftest")
    args = ap.parse_args()
    {"stepa": cmd_stepa, "stepc": cmd_stepc, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
