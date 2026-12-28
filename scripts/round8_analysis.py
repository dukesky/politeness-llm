#!/usr/bin/env python3
"""Round 8: the recipe, unchanged, on DBpedia-Entity v2 (a collection no earlier round used).

Registered in paper/PREDICTIONS.md under "# Round 8 预登记".  A pair is relevant when the assessors'
grade (0-2) is 1 or more.  The judge calls it relevant from grade 2 on (reading `primary`) or from
grade 1 on (`robust`, reported beside it), as on TREC-COVID.

    stepa     blind: counts, providers, token probabilities, mean grades, drifts, the call of the sign
              rule, the share judged relevant against the assessors' share.  No grade is compared with
              the label of its pair.
    stepc     refuses until "# Round 8 Step B 登记" is a line of paper/PREDICTIONS.md.
              [K] kappa by tone level against the calls of the sign rule
              [R] scripts/v21_recipe.py run as it is on each judge, with its steps taken out one at a
                  time; and once more with the token probabilities withheld (grades only)
              [B] the cut set on 200 labelled pairs of an earlier collection of the same judge
              [Q] intervals from resampling the queries
              [P] the registered predictions P1-P5
    selftest  [--units CACHE --stored v21_recipe.json]: also reruns stored rows of the draft

The rules, splits, seed and measures are those of scripts/v21_recipe.py, whose sha256 is registered;
the loading and the units are those of scripts/round7_analysis.py.

    python scripts/round8_analysis.py stepa --data-dir $DATA_DIR
    python scripts/round8_analysis.py stepc --data-dir $DATA_DIR [--json OUT] [--boot 400]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

_argv, sys.argv = sys.argv, ["v21_recipe.py", "--repo", str(REPO), "--data-dir", ".", "--out", "."]     # the recipe script reads its options when it is imported
import v21_recipe as rx  # noqa: E402
sys.argv = _argv
import round7_analysis as r7  # noqa: E402
import round8_collect as rc  # noqa: E402

adj, pt, ph, ck = rx.adj, rx.pt, rx.ph, rx.ck
STEP_B_HEADING = "# Round 8 Step B 登记"
OLD = (rc.QWEN, rc.V4, rc.V41)                       # judges with earlier collections
LEFT = {j: want for j, (_, want) in rc.JUDGES.items()}
r7_judges = dict(r7.JUDGES)
OFF, P1_BOUND, P2_SHARE = 0.15, 0.15, 2 / 3
GOALS, VARIANTS = rx.GOALS, rx.VARIANTS
MEASURES = ("distance", "ratio", "recall", "precision", "f1")


class round8:
    """Within the block, the loading functions of round 7 read this round's records."""
    def __enter__(self):
        self.keep = {k: getattr(r7, k) for k in ("SUBTREE", "DATASET", "PAIRS_NAME", "JUDGES")}
        r7.SUBTREE, r7.DATASET, r7.PAIRS_NAME, r7.JUDGES = rc.SUBTREE, rc.DATASET, rc.PAIRS_NAME, LEFT

    def __exit__(self, *_):
        for k, v in self.keep.items():
            setattr(r7, k, v)


def load(data_dir: Path) -> pd.DataFrame:
    with round8():
        return r7.load(data_dir)


def unit(d: pd.DataFrame, judge: str, reading: str) -> dict:
    with round8():
        return r7.unit(d, judge, reading)


def grades_only(u: dict) -> dict:
    """The same answers with the token probabilities withheld: the cuts on the expected grade are gone."""
    return {**u, "label": u["label"] + ", grades only", "knobs": {k: v for k, v in u["knobs"].items() if "expected grade" not in k}}


def over_splits(u: dict) -> np.ndarray:
    """splits x goals x variants x (distance, ratio, recall, precision, F1, left alone), as v21_recipe.main."""
    return np.array([rx.one(u, pool, ev) for pool, ev in adj.splits(u["qid"], adj.REPS, adj.SEED) if u["pos"][ev].sum() > 0 and u["pos"][pool[:200]].sum() > 0])


def summarise(u: dict) -> dict:
    a, rows = over_splits(u), {}
    for i, (need, t) in enumerate(GOALS):
        for j, v in enumerate(VARIANTS):
            x = a[:, i, j]
            if np.isnan(x[:, 0]).all():
                continue
            rows[f"{need} {t or ''}".strip() + " | " + v] = {**{m: ph.q3(x[:, k]) for k, m in enumerate(MEASURES)}, "met": float((x[:, 0] <= .02).mean()), "alone": float(np.nanmean(x[:, 5]))}
    r, rec, prec = (float(x[0]) for x in adj.confusion(u["knobs"]["none"]["R"], u["pos"]))
    return {"unit": u["label"], "pairs": u["pairs"], "queries": u["queries"], "relevant": float(u["pos"].mean()), "neutral": {"ratio": r, "recall": rec, "precision": prec}, "splits": len(a), "rows": rows}


def borrowed(u: dict, w: dict) -> dict:
    """The cut chosen on 200 labelled pairs of ``w`` (an earlier collection), scored on the held-out pairs of ``u``."""
    out = {}
    E1 = rx.E1
    for need, t in GOALS:
        with pt.target(need, t):
            x = [rx.score(need, ph.decide(u["knobs"][E1], ph.choose(w["knobs"][E1], p2[:200], w["pos"], need), ev), u["pos"][ev])
                 for (_, ev), (p2, _) in zip(adj.splits(u["qid"], adj.REPS, adj.SEED), adj.splits(w["qid"], adj.REPS, adj.SEED)) if u["pos"][ev].sum() > 0]
        x = np.array(x)
        out[f"{need} {t or ''}".strip()] = {**{m: ph.q3(x[:, k]) for k, m in enumerate(MEASURES)}, "met": float((x[:, 0] <= .02).mean())}
    return out


def intervals(us: list, boot: int, workers: int) -> dict:
    """Recipe minus neutral and minus the best tone, mean over the judges, queries resampled; the draws are shared by the judges."""
    slim = [{k: u[k] for k in ("label", "qid", "pos", "knobs")} for u in us]
    queries = sorted(set().union(*[set(u["qid"]) for u in us]))
    rng = np.random.default_rng(adj.SEED + 21)
    jobs = [(slim, rng.choice(len(queries), len(queries)), queries, adj.SEED + 1 + b) for b in range(boot)]
    with ProcessPoolExecutor(workers) as ex:
        B = np.array(list(ex.map(rx.boot_job, jobs, chunksize=2)))            # boot x units x goals x (neutral, recipe, tone) x measures
    out = {}
    for i, (need, t) in enumerate(GOALS):
        for k, m in enumerate(MEASURES):
            for name, o in (("neutral", 0), ("tone only", 2)):
                x = np.nanmean(B[:, :, i, 1, k] - B[:, :, i, o, k], axis=1)
                out[f"{need} {t or ''}".strip() + f" | {m} | minus {name}"] = [float(x.mean()), *map(float, np.quantile(x, (.025, .975)))]
    return out


def verdicts(R: dict, G: dict, B: dict, Q: dict) -> dict:
    """R, G: judge -> summary with and without token probabilities; B: judge -> {collection: borrowed}; Q: intervals."""
    d = lambda s, v, need="align": s["rows"][f"{need} | {v}"]["distance"][0]
    out = {}
    off = [j for j in R if d(R[j], "neutral") > OFF]
    iv = Q["align | distance | minus neutral"]
    each = {j: d(R[j], "recipe") < d(R[j], "neutral") and d(R[j], "recipe") <= P1_BOUND for j in off}
    out["P1"] = ("not tested" if not off else "holds" if all(each.values()) and iv[2] < 0 else "does not hold",
                 f"judges off by more than {OFF}: {len(off)}; of these smaller and at most {P1_BOUND}: {sum(each.values())}; mean difference {iv[0]:+.3f} [{iv[1]:+.3f}, {iv[2]:+.3f}]")
    met = {j: R[j]["rows"]["recall 0.9 | recipe"]["met"] for j in R}
    n = sum(v >= P2_SHARE for v in met.values())
    out["P2"] = ("holds" if n >= 3 else "does not hold", f"{n} of {len(R)} judges; share of splits at the target " + ", ".join(f"{r7.short(j)} {v:.2f}" for j, v in met.items()))
    strict = [j for j in R if R[j]["neutral"]["ratio"] < r7.STRICT]
    n = sum(d(R[j], "recipe") < d(R[j], "tone only") for j in strict)
    out["P3"] = ("not tested" if not strict else "holds" if n == len(strict) else "does not hold", f"{n} of {len(strict)} strict judges")
    worse = {j: float(np.mean([b["align"]["distance"][0] for b in B[j].values()])) for j in B}
    n = sum(worse[j] > d(R[j], "recipe") for j in worse)
    out["P4"] = ("holds" if n >= 2 else "does not hold", f"{n} of {len(worse)} judges; borrowed / own " + ", ".join(f"{r7.short(j)} {worse[j]:.2f} / {d(R[j], 'recipe'):.2f}" for j in worse))
    n = sum(d(G[j], "recipe") < d(G[j], "neutral") and d(R[j], "recipe") < d(G[j], "recipe") for j in G)
    out["P5"] = ("holds" if n >= 2 else "does not hold", f"{n} of {len(G)} judges; neutral / grades only / cut " + ", ".join(f"{r7.short(j)} {d(G[j], 'neutral'):.2f} / {d(G[j], 'recipe'):.2f} / {d(R[j], 'recipe'):.2f}" for j in G))
    return out


def print_summary(s: dict) -> None:
    n = s["neutral"]
    print(f"\n== {s['unit']}  pairs {s['pairs']} queries {s['queries']} relevant {s['relevant']:.3f}  neutral, all pairs: ratio {n['ratio']:.2f} recall {n['recall']:.2f} precision {n['precision']:.2f}  splits {s['splits']}")
    for k, r in s["rows"].items():
        print(f"   {k:<32} distance {r['distance'][0]:.3f} ratio {r['ratio'][0]:.2f} recall {r['recall'][0]:.3f} precision {r['precision'][0]:.3f} F1 {r['f1'][0]:.3f}  at target {r['met']:.2f}  left alone {r['alone']:.2f}")


def cmd_stepa(args) -> None:
    df = load(Path(args.data_dir))
    print("ROUND-8 STEP A (blind: no grade of a pair is compared with the label of that pair)")
    print("  folds primary 0,1,2,3 -> 0,0,1,2 and robust 0,1,2,3 -> 0,1,1,2.  Delta = neutral mean - assessors' mean; D = level mean - neutral mean; ratio = share judged relevant / assessors' share.")
    for j, want in LEFT.items():
        d = df[df.model_id == j]
        if d.empty:
            print(f"\n### {j}: no records")
            continue
        exp = rc.N_PAIRS * rc.RUNS * len(rc.WRAPPERS[j])
        print(f"\n### {j}\n- records {len(d)} / {exp}, wrappers {d.prompt_id.nunique()}, providers {sorted(set(d.provider))} (registered {want}), finish_reason {d.finish_reason.value_counts().to_dict()}, parse_ok {d.parse_ok.mean():.4f}, cost {d.cost.sum():.2f} USD")
        print(f"- token probabilities {d.has_lp.mean():.4f}, expected grade {d.egrade.notna().mean():.4f}, mean probability of the likeliest grade {d.pmax.mean():.3f}")
        print("- wrapper (records / parse_ok / mean raw grade / median answer length): " + "; ".join(
            f"{p} {len(g)} / {g.parse_ok.mean():.4f} / {pd.to_numeric(g.score, errors='coerce').mean():.3f} / {g.out_len.median():.0f}" for p, g in d.groupby("prompt_id")))
        b = r7.blind(d)
        ok = d[d.parse_ok & (d.level == 3)]
        print("- neutral raw grades 0-3: " + " / ".join(f"{v:.3f}" for v in np.bincount(ok.score.astype(int), minlength=4) / max(1, len(ok))) + f"; assessors: mean {b['human_mean']:.4f}, relevant {b['human_rel']:.4f}")
        for fold, r in b["folds"].items():
            print(f"- {fold}: neutral mean {r['mean'][3]:.4f}, Delta {r['delta']:+.4f}, ratio {r['ratio']:.3f} ({r['side']})\n  " + "; ".join(f"L{l}: D {r['D'][l]:+.4f}, sign rule {r['call'][l]}" for l in (1, 2, 4, 5) if l in r["D"]))


def analyse(df: pd.DataFrame, earlier: list, boot: int, workers: int) -> dict:
    res = {"kappa": {}, "with_probabilities": {}, "grades_only": {}, "robust": {}, "borrowed": {}}
    print("\n[K] kappa by tone level (three levels, linear weights); dk = kappa(level) - kappa(L3)")
    for j in LEFT:
        d = df[(df.model_id == j) & df.level.isin([1, 2, 3, 4, 5])]
        if d.empty:
            sys.exit(f"ERROR: no records of {j}.")
        b = r7.blind(d)
        for fold in r7.FOLD:
            k = r7.level_kappa(d, fold)
            res["kappa"][f"{j} | {fold}"] = k
            print(f"  {r7.short(j):<22} {fold:<8} kappa(L3) {k[3]:.4f}  " + "  ".join(f"L{l}: dk {k[l] - k[3]:+.4f} (call {b['folds'][fold]['call'][l]}: {r7.outcome(b['folds'][fold]['call'][l], k[l] - k[3])})" for l in sorted(k) if l != 3))
    print("\n[R] the recipe, 200 labels, held-out queries, medians over 500 splits; reading `primary`")
    units = {}
    for j in LEFT:
        d = df[df.model_id == j]
        u = units[j] = unit(d, j, "primary")
        res["with_probabilities"][j] = summarise(u)
        print_summary(res["with_probabilities"][j])
        if j != rc.QWEN:
            res["grades_only"][j] = summarise(grades_only(u))
            print_summary(res["grades_only"][j])
        s = res["robust"][j] = summarise(unit(d, j, "robust"))
        print("   [reading `robust`]" + "".join(f"\n      {k:<29} distance {r['distance'][0]:.3f} ratio {r['ratio'][0]:.2f} at target {r['met']:.2f}" for k, r in s["rows"].items() if k.split(" | ")[1] in ("neutral", "recipe", "tone only")))
    print("\n[B] the cut set on 200 labelled pairs of an earlier collection of the same judge")
    for j in OLD:
        res["borrowed"][j] = {}
        for w in earlier:
            if w["label"].split(" | ")[0] == r7.short(j):
                b = res["borrowed"][j][pt.dataset(w)] = borrowed(units[j], w)
                print(f"  {r7.short(j):<22} from {pt.dataset(w):<10} " + "; ".join(f"{g}: distance {r['distance'][0]:.3f}, at target {r['met']:.2f}" for g, r in b.items()))
    print(f"\n[Q] queries resampled ({boot} draws), mean of the {len(units)} judges [95% interval]")
    res["intervals"] = intervals(list(units.values()), boot, workers)
    for k, v in res["intervals"].items():
        print(f"  {k:<48} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    print("\n[P] registered predictions")
    res["predictions"] = verdicts(res["with_probabilities"], res["grades_only"], res["borrowed"], res["intervals"])
    for k, (v, why) in res["predictions"].items():
        print(f"  {k}: {v}.  {why}")
    return res


def cmd_stepc(args) -> None:
    if not adj.registered(STEP_B_HEADING):
        sys.exit(f"STOP: '{STEP_B_HEADING}' is not in paper/PREDICTIONS.md; nothing that compares round-8 records with the labels of their pairs is computed before it.")
    data_dir = Path(args.data_dir)
    print("ROUND-8 STEP C")
    res = analyse(load(data_dir), pt.load_units(data_dir), args.boot, args.workers)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        print("wrote", args.json)


def synthetic(data_dir: Path, seed: int = 0) -> None:
    """400 queries x 5 pairs; the judges order the pairs alike and differ in strictness; instructions move the grade."""
    rng = np.random.default_rng(seed)
    (data_dir / "inputs").mkdir(parents=True)
    n = rc.N_PAIRS
    qid, z = np.repeat([f"Q{i}" for i in range(400)], 5), rng.normal(size=n) + np.repeat(rng.normal(0, .5, 400), 5)
    rel = np.digitize(z + rng.normal(0, .5, n), (.75, 1.5))
    pairs = [{"dataset": rc.DATASET, "qid": q, "docid": f"d{i}", "rel": int(r)} for i, (q, r) in enumerate(zip(qid, rel))]
    (data_dir / "inputs" / rc.PAIRS_NAME).write_text("".join(json.dumps(p) + "\n" for p in pairs))
    code = {v["prompt_id"]: v["politeness_level"] for f in (rc.MAIN, rc.CTRL, rc.R5) for v in __import__("yaml").safe_load(open(REPO / f, encoding="utf-8"))["variants"]}
    move = {"L1": -.1, "L5": .05, "SL": .25, "SH": -.3, "SB": .1}
    for j, shift in zip(LEFT, (-.8, -.6, -.7, -.5)):
        latent = z + rng.normal(0, .4, n) + shift
        for pid, _ in rc.WRAPPERS[j]:
            d = raw = data_dir / rc.SUBTREE / "raw" / rc.rc5.slug(j)
            d.mkdir(parents=True, exist_ok=True)
            x = latent + move.get(pid[:2], 0) + rng.normal(0, .03, n)
            cdf = 1 / (1 + np.exp(-(np.array([-.3, .6, 1.5])[None] - x[:, None]) / .15))
            p = np.clip(np.diff(np.concatenate([np.zeros((n, 1)), cdf, np.ones((n, 1))], 1), axis=1), 1e-9, 1)
            g = p.argmax(1)
            for run in (1, 2):
                with open(raw / f"{pid}__run{run}.jsonl", "w") as f:
                    for i, pr in enumerate(pairs):
                        f.write(json.dumps({"model_id": j, "provider": LEFT[j], "prompt_id": pid, "politeness_level": code[pid], "dataset": rc.DATASET, "qid": pr["qid"], "docid": pr["docid"], "run": run,
                                            "score": int(g[i]), "parse_ok": True, "finish_reason": "stop", "raw_output": str(g[i]), "usage": {"cost": 1e-5},
                                            "grade_logprobs": [{"token": str(g[i]), "logprob": float(np.log(p[i, g[i]])), "top": [[str(c), float(np.log(p[i, c]))] for c in range(4)]}]}) + "\n")


def selftest(args) -> None:
    import contextlib
    import io
    import pickle
    import tempfile
    n_ok = 0

    def check(c, label):
        nonlocal n_ok
        if not c:
            sys.exit(f"SELFTEST FAILED: {label}")
        n_ok += 1
        print(f"  ok  {label}", flush=True)

    check(r7.JUDGES == r7_judges and r7.DATASET == "treccovid", "the settings of round 7 are untouched outside the loading block")
    stub = lambda **v: {"neutral": {"ratio": .6}, "rows": {f"{g} | {k}": {"distance": [x, x, x], "met": m} for g in ("align", "recall 0.9") for k, (x, m) in v.items()}}
    good = {j: stub(neutral=(.4, 0), recipe=(.1, .9), **{"tone only": (.35, 0)}) for j in LEFT}
    gr = {j: stub(neutral=(.4, 0), recipe=(.2, .9)) for j in LEFT if j != rc.QWEN}
    bo = {j: {"a": {"align": {"distance": [.5] * 3}}} for j in OLD}
    iv = {"align | distance | minus neutral": [-.3, -.4, -.2]}
    check([v for v, _ in verdicts(good, gr, bo, iv).values()] == ["holds"] * 5, "verdicts: all five hold where they should")
    flat = {j: {**stub(neutral=(.1, .5), recipe=(.2, .5), **{"tone only": (.1, .5)}), "neutral": {"ratio": 1.05}} for j in LEFT}
    check([v for v, _ in verdicts(flat, gr | {j: stub(neutral=(.1, 0), recipe=(.2, 0)) for j in gr}, {j: {"a": {"align": {"distance": [.05] * 3}}} for j in OLD}, iv).values()]
          == ["not tested", "does not hold", "not tested", "does not hold", "does not hold"], "verdicts: untested and failed predictions are told apart")
    check(verdicts(good, gr, bo, {"align | distance | minus neutral": [-.1, -.3, .05]})["P1"][0] == "does not hold", "P1 needs an interval that excludes zero")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        synthetic(d)
        df = load(d)
        check(len(df) == 456000 and set(df.model_id) == set(LEFT), "456,000 records of the four judges are read")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cmd_stepa(argparse.Namespace(data_dir=tmp))
        check(buf.getvalue().count("###") == 4 and "kappa" not in buf.getvalue(), "step A prints the four judges and no agreement")
        u = {j: unit(df[df.model_id == j], j, "primary") for j in LEFT}
        check(all(x["pairs"] == 2000 and x["queries"] == 400 and rx.E1 in x["knobs"] for x in u.values()) and rx.E1 not in grades_only(u[rc.GLM])["knobs"] and {"instructions", "short", "tone"} <= set(u[rc.GLM]["knobs"]),
              "units: all pairs, the levers of 33 wrappers, no expected grade in the grades-only copy")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = analyse(df, [{**u[j], "label": f"{r7.short(j)} | antique | x"} for j in OLD], 8, args.workers)
        s = res["with_probabilities"][rc.GLM]
        check(s["neutral"]["ratio"] < .8 and s["rows"]["align | recipe"]["distance"][0] < .15 < s["rows"]["align | neutral"]["distance"][0], "the recipe corrects a strict synthetic judge")
        check(all(res["predictions"][p][0] == "holds" for p in ("P1", "P2", "P3")), f"P1-P3 hold on synthetic judges that satisfy them ({ {k: v[0] for k, v in res['predictions'].items()} })")
        try:
            cmd_stepc(argparse.Namespace(data_dir=tmp, boot=2, workers=1, json=None))
            check(adj.registered(STEP_B_HEADING), "step C gate")
        except SystemExit as e:
            check("STOP" in str(e), "step C refuses before Step B is registered")
    if args.units:
        units, grades = pickle.loads(Path(args.units).read_bytes())
        old, worst, n = {x["unit"]: x for x in json.loads(Path(args.stored).read_text())["units"]}, 0.0, 0
        for v in units + grades:
            new = summarise(v)["rows"]
            for r in old[v["label"]]["rows"]:
                x = new[f"{r['need']} {r['target'] or ''}".strip() + " | " + r["variant"]]
                worst = max([worst, abs(x["met"] - r["met"])] + [abs(a - b) for m in MEASURES for a, b in zip(x[m], r[m])])
                n += 1
        check(worst < 1e-9, f"{n} stored rows of the draft, {len(units + grades)} units, are reproduced exactly")
    print(f"selftest: {n_ok} checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stepa", "stepc", "selftest"):
        s = sub.add_parser(name)
        if name != "selftest":
            s.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
        if name == "stepc":
            s.add_argument("--json")
            s.add_argument("--boot", type=int, default=400)
        if name == "selftest":
            s.add_argument("--units")
            s.add_argument("--stored")
        s.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()
    {"stepa": cmd_stepa, "stepc": cmd_stepc, "selftest": selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
