#!/usr/bin/env python3
"""The recipe of section 6.1 run end to end, as a rule with no choice left to the reader, and with one step taken out at a time.

Computed after rounds 5 and 7 were opened, on their records; no new record. The splits, seed and choosing rules are those
of the public scripts (round5_adjust, round5_posthoc, round7_analysis, posthoc_targets), which this file imports and does not change.

The rule, written down before it was run:
  1. n = 200 labelled pairs of one half of the queries; everything is scored on the other half, 500 splits.
  2. Leave the judge alone when, on the labelled pairs, its neutral grades meet the need with .05 to spare:
     |ratio - 1| <= .05; recall >= target + .05; precision >= target + .05.
  3. Token probabilities: set size = the top pairs by expected grade, as large a share as among the labelled pairs;
     recall = calibrate on the labels, then cut the pairs to be scored; precision = the cut chosen on the labels.
  4. Grades only: set size = the best of the neutral wrappers, the instructions and the short commands on the labels;
     recall = the cut on the mean of the neutral calls; precision = the best wrapper on the labels.
Taken out, one at a time: the leave-alone rule; the labels of this collection (the cut is set on 200 labelled pairs of
another collection of the same judge); the cut (tone instead); the calibration (recall); labels (100, 50 instead of 200).

    python v21_recipe.py --repo PUBLIC_REPO --data-dir DATA_DIR --out DIR [--boot 200]
"""
import argparse, json, pickle, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--data-dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--cache"); ap.add_argument("--boot", type=int, default=200); ap.add_argument("--inner", type=int, default=20)
A = ap.parse_args(); sys.path[:0] = [A.repo, A.repo + "/scripts"]; sys.dont_write_bytecode = True
import round5_adjust as adj, round5_posthoc as ph, round7_analysis as r7, posthoc_targets as pt, round5_checks as ck  # noqa: E402

E1, M6, SPARE = pt.E1, "cut M6 (mean of the neutral calls)", 0.05
GOALS = (("align", None), ("recall", .90), ("recall", .80), ("precision", .80))
VARIANTS = ("neutral", "recipe", "always adjust", "tone only", "no calibration", "100 labels", "50 labels")


def neutral(u, idx): return u["knobs"]["none"]["R"][0, idx]


def at_target(u, cal, need, t):
    r, rec, prec = (float(x) for x in adj.confusion(neutral(u, cal), u["pos"][cal]))
    return abs(r - 1) <= SPARE if need == "align" else (rec if need == "recall" else np.nan_to_num(prec)) >= t + SPARE


def wrappers(u, names):
    ids, R = [], []
    for k in names:
        kb = u["knobs"].get(k)
        for i, r in zip(kb["ids"], kb["R"]) if kb else ():
            if i not in ids: ids.append(i); R.append(r)
    return np.array(R)


def adjusted(u, cal, ev, need, calibrate=True):
    pos = u["pos"]
    if E1 in u["knobs"]:
        s = u["knobs"][E1]["score"]
        if need == "align":
            k = int(round(pos[cal].mean() * len(ev))); d = np.zeros(len(ev)); d[np.argsort(-s[ev], kind="stable")[:k]] = 1; return d
        if need == "recall" and calibrate:
            a, b = ph.fit_logistic(s[cal], pos[cal]); p = 1 / (1 + np.exp(-np.clip(a * s[ev] + b, -30, 30)))
            return (s[ev] >= ph.cut_from_probabilities(s[ev], p, need)).astype(float)
        return ph.decide(u["knobs"][E1], ph.choose(u["knobs"][E1], cal, pos, need), ev)
    if need == "recall": return ph.decide(u["knobs"][M6], ph.choose(u["knobs"][M6], cal, pos, need), ev)
    R = wrappers(u, ("placebo", "instructions", "short") if need == "align" else [k for k, v in u["knobs"].items() if v["kind"] == "set" and k != "none"])
    return R[adj.pick_setting(R[:, cal], pos[cal], need), ev]


def one(u, pool, ev, goals=GOALS, variants=VARIANTS):
    """goals x variants x (distance, ratio, recall, precision, F1, left alone)"""
    pos, out = u["pos"], np.full((len(goals), len(variants), 6), np.nan)
    for i, (need, t) in enumerate(goals):
        with pt.target(need, t):
            for j, v in enumerate(variants):
                n = {"100 labels": 100, "50 labels": 50}.get(v, 200); cal = pool[:n]
                if pos[cal].sum() <= 0: continue
                alone = at_target(u, cal, need, t)
                if v == "neutral": d = neutral(u, ev)
                elif v == "tone only":
                    if "tone" not in u["knobs"]: continue
                    d = ph.decide(u["knobs"]["tone"], ph.choose(u["knobs"]["tone"], cal, pos, need), ev)
                elif v != "always adjust" and alone: d = neutral(u, ev)
                else: d = adjusted(u, cal, ev, need, v != "no calibration")
                out[i, j] = score(need, d, pos[ev]) + (float(alone),)
    return out


def score(need, d, p):
    r, rec, prec = (float(x) for x in adj.confusion(d, p)); f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return ph.miss_of(need, r, rec, prec), r, rec, prec, f1


def boot_job(job):
    us, draw, queries, seed = job; out = []
    for u in us:
        parts = [np.flatnonzero(u["qid"] == queries[q]) for q in draw]
        v = ck.restrict(u, np.concatenate(parts), np.concatenate([np.full(len(p), queries[q]) for q, p in zip(draw, parts)]))
        with np.errstate(invalid="ignore"):
            out.append(np.nanmean([one(v, pool, ev, GOALS, ("neutral", "recipe", "tone only")) for pool, ev in adj.splits(v["qid"], A.inner, seed) if v["pos"][ev].sum() > 0], axis=0))
    return np.array(out)


def main():
    cache = Path(A.cache) if A.cache else None
    if cache and cache.exists(): units, grades = pickle.loads(cache.read_bytes())
    else:
        units = pt.load_units(Path(A.data_dir)); al, _ = adj.units_r5(Path(A.data_dir), {})
        grades = [u for u in al if E1 not in u["knobs"] and "0-100" not in u["label"] and f", {adj.ASIDE} " not in u["label"]]
        if cache: cache.write_bytes(pickle.dumps((units, grades)))
    res = {"units": [], "borrowed": [], "intervals": {}}
    q = ph.q3; ds = pt.dataset
    for u in units + grades:
        a = np.array([one(u, pool, ev) for pool, ev in adj.splits(u["qid"], adj.REPS, adj.SEED) if u["pos"][ev].sum() > 0 and u["pos"][pool[:200]].sum() > 0])
        print(f"\n== {u['label']}  pairs {u['pairs']} queries {u['queries']} relevant {int(u['pos'].sum())}  {'probabilities' if E1 in u['knobs'] else 'grades only'}")
        e = {"unit": u["label"], "dataset": ds(u), "prob": E1 in u["knobs"], "pairs": u["pairs"], "relevant": int(u["pos"].sum()), "rows": []}
        for i, (need, t) in enumerate(GOALS):
            for j, v in enumerate(VARIANTS):
                x = a[:, i, j]
                if np.isnan(x[:, 0]).all(): continue
                b = a[:, i, 0]
                r = {"need": need, "target": t, "variant": v, **{m: q(x[:, k]) for k, m in enumerate(("distance", "ratio", "recall", "precision", "f1"))},
                     "mean": [float(np.nanmean(x[:, k])) for k in range(5)], "met": float((x[:, 0] <= .02).mean()), "alone": float(np.nanmean(x[:, 5])),
                     "closer": float((x[:, 0] < b[:, 0] - 1e-12).mean()), "farther": float((x[:, 0] > b[:, 0] + 1e-12).mean())}
                e["rows"].append(r)
                print(f"   {need:<9} {t or '':<4} {v:<15} distance {r['distance'][0]:.3f} ratio {r['ratio'][0]:.2f} recall {r['recall'][0]:.3f} precision {r['precision'][0]:.3f} F1 {r['f1'][0]:.3f}  met {r['met']:.2f} alone {r['alone']:.2f}  closer {r['closer']:.2f} farther {r['farther']:.2f}")
        res["units"].append(e)
    print("\n[borrowed] the cut set on 200 labelled pairs of another collection of the same judge")
    by = defaultdict(list)
    for u in units: by[u["label"].split(" | ")[0]].append(u)
    for judge, us in by.items():
        for u in us:
            for w in us:
                if u is w: continue
                acc = defaultdict(list)
                for (pool, ev), (p2, _) in zip(adj.splits(u["qid"], adj.REPS, adj.SEED), adj.splits(w["qid"], adj.REPS, adj.SEED)):
                    for need, t in GOALS:
                        with pt.target(need, t): acc[(need, t)].append(score(need, ph.decide(u["knobs"][E1], ph.choose(w["knobs"][E1], p2[:200], w["pos"], need), ev), u["pos"][ev]))
                for (need, t), x in acc.items():
                    x = np.array(x); r = {"judge": judge, "to": ds(u), "from": ds(w), "need": need, "target": t, **{m: q(x[:, k]) for k, m in enumerate(("distance", "ratio", "recall", "precision", "f1"))}, "met": float((x[:, 0] <= .02).mean())}
                    res["borrowed"].append(r); print(f"   {judge:<20} {ds(w):>9} -> {ds(u):<9} {need:<9} {t or '':<4} distance {r['distance'][0]:.3f} recall {r['recall'][0]:.3f} precision {r['precision'][0]:.3f} F1 {r['f1'][0]:.3f} met {r['met']:.2f}")
    if A.boot:
        print("\n[Q] queries resampled: recipe minus neutral (and minus tone only), mean [95% interval]")
        col = defaultdict(list)
        for u in units: col[ds(u) + ", probabilities"].append(u)
        for u in grades: col[ds(u) + ", grades only"].append(u)
        for name, us in col.items():
            slim = [{k: u[k] for k in ("label", "qid", "pos")} | {"knobs": u["knobs"]} for u in us]
            queries = sorted(set().union(*[set(u["qid"]) for u in us])); rng = np.random.default_rng(adj.SEED + 21)
            jobs = [(slim, rng.choice(len(queries), len(queries)), queries, adj.SEED + 1 + b) for b in range(A.boot)]
            with ProcessPoolExecutor(8) as ex: B = np.array(list(ex.map(boot_job, jobs, chunksize=2)))      # boot x units x goals x variants x measures
            for i, (need, t) in enumerate(GOALS):
                for k, m in enumerate(("distance", "ratio", "recall", "precision", "f1")):
                    for other, o in (("neutral", 0), ("tone only", 2)):
                        x = (B[:, :, i, 1, k] - B[:, :, i, o, k]); m_ = np.nanmean(x, axis=1); iv = [float(m_.mean()), *map(float, np.quantile(m_, (.025, .975)))]
                        res["intervals"][f"{name} | {need} {t or ''} | {m} | minus {other}"] = iv
                        print(f"   {name:<26} {need:<9} {t or '':<4} {m:<9} minus {other:<9} {iv[0]:+.3f} [{iv[1]:+.3f}, {iv[2]:+.3f}]  mean of {len(us)} judges")
    Path(A.out, "v21_recipe.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__": main()
