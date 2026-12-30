#!/usr/bin/env python3
"""Round 10: a judge fills the holes of a pool, four more cases (scripts/round10_pairs.py), four judges.

The pool keeps its human labels, the holes get labels from a judge; the reading is the error of the gap
new - old systems against all-human labels, in NDCG@10 and in P@10.  How the holes are labelled:

  not relevant, left out     no judge
  labels only                the human labels of the labelled holes, the other holes left out
  as fixed, looser           the neutral judge; on TREC-COVID its grades 0,1,2,3 read as 0,0,1,2 or as 0,1,1,2
                             (on DL21 both sides use 0-3 and there is one reading, as fixed)
  recipe                     boundaries on the expected grade such that as many labelled pairs lie above each
                             as the assessors put there; labelled pairs drawn from the holes, a fifth of them,
                             200 at most; left alone if the neutral judge is within 0.05 at every boundary
  recipe, labels kept        the same, and the labelled pairs keep their human label
  recipe, labels out         the same, and the labelled pairs are left out of every list, for judge and assessors
  recipe, pool labels        200 labelled pairs drawn from the pool, as in round 9

500 draws of the labelled pairs; a unit is a judge on a case, 16 in all.  The whole TREC-COVID part is
repeated without the systems whose kind is open to doubt (DOUBTFUL), report only.

    python scripts/round10_analysis.py stepa --data-dir $DATA_DIR
    python scripts/round10_analysis.py stepc --data-dir $DATA_DIR [--json OUT]
    python scripts/round10_analysis.py selftest
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
import round9_analysis as r9  # noqa: E402
import round10_collect as rc  # noqa: E402
import round10_pairs as rp  # noqa: E402

STEP_B_HEADING = "# Round 10 Step B 登记"
FOLD, SPARE, SEED = r9.r7.FOLD, r9.rx.SPARE, 20261230
DRAWS, BOOT, SHOWN = 500, 2000, 100
CASES = ("dl21", "treccovid2", "treccovid3", "treccovid4")
# runs whose description names other systems, says "ML" or "AI" without a method, or uses a neural model in one field only
DOUBTFUL = {"treccovid2": ("ielab-rbp-meta", "allFiltering", "ES_Covid", "ES_Covid_ML", "savantx_nist_run_1"), "treccovid3": ("CORD-19-LTR", "cord19.vespa.ai-bm25")}
READINGS = ("as fixed", "looser")
RECIPES = ("recipe", "recipe, labels kept", "recipe, labels out", "recipe, pool labels")
METRICS = ("ndcg", "p10")
# records already on disk: judge -> [(subtree, collection there)]; the TREC-COVID ones count for the pairs that are not asked again
STORED = {**{j: [(a, "dl21"), ("round7", "treccovid"), ("round9/holes", "treccovid5")] for j, a in ((rc.rc.QWEN, "round5"), (rc.rc.V4, "round5_cohere"), (rc.rc.V41, "round5_cohere"))},
          rc.rc.GLM: [("round9/main_alibaba", "dl21"), ("round9/main_alibaba", "treccovid"), ("round9/holes_alibaba", "treccovid5")]}
short = lambda j: j.split("/")[-1]


# ───────────────────────────── records and cases ─────────────────────────────

def read_records(fp: Path, ds: str) -> list:
    out = []
    if fp.exists():
        with open(fp, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("dataset") == ds and r.get("prompt_id") == rc.WRAPPER and int(r.get("run") or 0) == 1:
                    out.append(r9.r7.record_row(r))
    return out


def keys(fp: Path) -> set:
    with open(fp, encoding="utf-8") as f:
        return {(str(p["qid"]), str(p["docid"])) for p in map(json.loads, f)}


def load(data_dir: Path) -> pd.DataFrame:
    """The new records and, for the pairs that are not asked again, the stored ones."""
    rows = []
    graded = keys(data_dir / "inputs" / rp.PAIRS_NAME) - keys(data_dir / "inputs" / rp.ASK_NAME)
    for j in rc.JUDGES:
        f = Path("raw") / rc.rc5.slug(j) / f"{rc.WRAPPER}__run1.jsonl"
        for ds in ("dl21", rp.DATASET):
            rows += [{**r, "new": True} for r in read_records(data_dir / rc.SUBTREE / f, ds)]
        for sub, ds in STORED[j]:
            rows += [{**r, "new": False, "dataset": "dl21" if ds == "dl21" else rp.DATASET} for r in read_records(data_dir / sub / f, ds) if ds == "dl21" or (r["qid"], r["docid"]) in graded]
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("ERROR: no records.")
    return df.drop_duplicates(["model_id", "dataset", "qid", "docid"], keep="first")


def human(data_dir: Path) -> dict:
    out = {}
    for name, ds in [(f, "dl21") for f in rp.DL21_FILES] + [(rp.PAIRS_NAME, rp.DATASET)]:
        with open(data_dir / "inputs" / name, encoding="utf-8") as f:
            out.update({(ds, str(p["qid"]), str(p["docid"])): int(p["rel"]) for p in map(json.loads, f)})
    return out


class Case:
    def __init__(self, name: str, runs: dict, H: dict):
        self.name, self.ds = name, "dl21" if name == "dl21" else rp.DATASET
        self.top, self.need = (3, 2) if name == "dl21" else (2, 1)
        self.pairs = sorted({(q, d) for r in runs.values() for q, v in r["top"].items() for d in v})
        self.h = np.array([H[(self.ds, *p)] for p in self.pairs], dtype=float)
        self.L = r9.Lists(runs, self.pairs)
        self.new, self.old = np.flatnonzero(~self.L.old), np.flatnonzero(self.L.old)
        self.pool = self.L.member[self.old].any(0)
        self.hole = ~self.pool
        self.P, self.HO = np.flatnonzero(self.pool), np.flatnonzero(self.hole)
        self.n = rp.n_labels(len(self.HO))
        self.readings = READINGS[:1] if name == "dl21" else READINGS

    def tables(self, label: np.ndarray) -> dict:
        """metric -> systems x topics; a pair without a label (nan) is skipped and the list closes up."""
        g = np.append((label >= self.need).astype(float), 0.0)[self.L.idx]
        seen = np.append(~np.isnan(label), False)[self.L.idx]
        return {"ndcg": self.L.ndcg(label), "p10": np.where(seen, g, 0).sum(2) / np.maximum(1, seen.sum(2))}

    def gap(self, t: np.ndarray) -> np.ndarray:
        return t[self.new].mean(0) - t[self.old].mean(0)


def judge_of(df: pd.DataFrame, j: str, c: Case) -> dict:
    """The neutral grades in each reading and the expected grade, on the pairs of a case.  An answer without a grade
    counts as grade 0; a grade without probabilities stands for its expected grade."""
    d = df[(df.model_id == j) & (df.dataset == c.ds)]
    s = {(q, k): (g, e) for q, k, ok, g, e in zip(d.qid, d.docid, d.parse_ok, d.score, d.egrade) if ok}
    raw = np.array([s.get(p, (0, 0.0))[0] for p in c.pairs], dtype=int)
    e = np.array([s.get(p, (0, 0.0))[1] for p in c.pairs], dtype=float)
    asked = set(zip(d.qid, d.docid))
    fold = lambda f: raw.astype(float) if c.name == "dl21" else np.array(FOLD[f], dtype=float)[raw]
    return {"grades": {r: fold(f) for r, f in zip(c.readings, ("primary", "robust"))}, "e": np.where(np.isnan(e), raw, e),
            "not_asked": sum(p not in asked for p in c.pairs), "no_grade": sum(p in asked and p not in s for p in c.pairs), "no_probs": int(np.isnan(e).sum())}


# ───────────────────────────── the recipe ─────────────────────────────

def boundaries(e: np.ndarray, h: np.ndarray, top: int) -> np.ndarray:
    """One boundary per grade 1..top: the cut that leaves the number of labelled pairs above it closest to the
    number the assessors put at that grade or higher (ties: the cut nearest to grade - 0.5)."""
    v = np.unique(e)
    cand = np.r_[v[0] - 1, (v[1:] + v[:-1]) / 2, v[-1] + 1]
    n = len(e) - np.searchsorted(np.sort(e), cand)
    return np.maximum.accumulate([cand[np.argmin(np.abs(n - (h >= g).sum()) + 1e-6 * np.abs(cand - g + .5))] for g in range(1, top + 1)])


def aligned(g: np.ndarray, h: np.ndarray, top: int) -> bool:
    return all(abs((g >= k).sum() / max(1, (h >= k).sum()) - 1) <= SPARE for k in range(1, top + 1))


def recipe(j: dict, c: Case, cal: np.ndarray) -> tuple:
    """(label of every pair, True if the judge is left alone)"""
    g0 = j["grades"]["as fixed"]
    if aligned(g0[cal], c.h[cal], c.top):
        return g0, True
    return (j["e"][:, None] >= boundaries(j["e"][cal], c.h[cal], c.top)[None, :]).sum(1).astype(float), False


def conclusions(t: np.ndarray, c: Case) -> np.ndarray:
    """For each new and old system: 1 or -1 when a paired t test over topics tells them apart at .05, else 0."""
    from scipy.stats import t as student
    d = t[c.new][:, None, :] - t[c.old][None, :, :]
    n = d.shape[2]
    se = d.std(2, ddof=1) / np.sqrt(n)
    m = d.mean(2)
    return np.where(np.abs(m) > student.ppf(.975, n - 1) * se, np.sign(m), 0)


def unit(c: Case, j: dict, draws: int, seed: int) -> dict:
    """fill -> metric -> error of the gap, draws x topics (one row for a fill without a draw)"""
    rng = np.random.default_rng(seed)
    T = c.tables(c.h)
    truth, same = {m: c.gap(T[m]) for m in METRICS}, conclusions(T["ndcg"], c)
    err, size, agree, alone = {}, {}, {}, {"recipe": 0, "recipe, pool labels": 0}

    def add(fill, label, base=None, k=0):
        t = c.tables(label)
        x = np.array([c.gap(t[m]) - (truth if base is None else base)[m] for m in METRICS])
        err.setdefault(fill, []).append(x)
        ok = ~np.isnan(label[c.HO])
        size.setdefault(fill, []).append((label[c.HO][ok] >= c.need).sum() / max(1, (c.h[c.HO][ok] >= c.need).sum()) if ok.any() else np.nan)
        if k < SHOWN:
            agree.setdefault(fill, []).append(float((conclusions(t["ndcg"], c) == same).mean()))

    add("not relevant", np.where(c.hole, 0.0, c.h))
    add("left out", np.where(c.hole, np.nan, c.h))
    for r in c.readings:
        add(r, np.where(c.hole, j["grades"][r], c.h))
    for k in range(draws):
        a, b = rng.permutation(c.HO)[:c.n], rng.permutation(c.P)[:rp.MAX_LABELS]
        x = np.where(c.hole, np.nan, c.h)
        x[a] = c.h[a]
        add("labels only", x, k=k)
        g, left = recipe(j, c, a)
        alone["recipe"] += left
        lab = np.where(c.hole, g, c.h)
        add("recipe", lab, k=k)
        kept, out, ref = lab.copy(), lab.copy(), c.h.copy()
        kept[a], out[a], ref[a] = c.h[a], np.nan, np.nan
        add("recipe, labels kept", kept, k=k)
        R = c.tables(ref)
        add("recipe, labels out", out, {m: c.gap(R[m]) for m in METRICS}, k=k)
        g, left = recipe(j, c, b)
        alone["recipe, pool labels"] += left
        add("recipe, pool labels", np.where(c.hole, g, c.h), k=k)
    return {"err": {f: {m: np.array([x[i] for x in v]) for i, m in enumerate(METRICS)} for f, v in err.items()}, "size": {f: float(np.median(v)) for f, v in size.items()},
            "agree": {f: float(np.mean(v)) for f, v in agree.items()}, "alone": {f: v / draws for f, v in alone.items()}, "truth": {m: float(truth[m].mean()) for m in METRICS}}


def weights(cases: dict, boot: int, seed: int) -> dict:
    """case -> topics x boot.  The TREC-COVID rounds share topics, so these are resampled together."""
    rng, out = np.random.default_rng(seed), {}
    for ds in ("dl21", rp.DATASET):
        cs = [c for c in cases.values() if c.ds == ds]
        if not cs:
            continue
        ids = sorted({q for c in cs for q in c.L.topics}, key=int)
        W = np.stack([np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids)) for _ in range(boot)], 1).astype(float)
        for c in cs:
            w = W[[ids.index(q) for q in c.L.topics]]
            out[c.name] = w / np.maximum(1, w.sum(0))
    return out


def analyse(data_dir: Path, draws: int = DRAWS, boot: int = BOOT, drop: dict | None = None) -> dict:
    df, H = load(data_dir), human(data_dir)
    runs = json.loads((data_dir / "inputs" / rp.RUNS_NAME).read_text(encoding="utf-8"))
    cases = {n: Case(n, {k: v for k, v in runs[n].items() if k not in (drop or {}).get(n, ())}, H) for n in CASES if not drop or n in drop}
    W, res, boots = weights(cases, boot, SEED), {}, {}
    med = lambda x: float(np.median(np.abs(x.mean(1))))
    for ci, c in enumerate(cases.values()):
        for ji, j in enumerate(rc.JUDGES):
            J = judge_of(df, j, c)
            if J["not_asked"]:
                sys.exit(f"STOP: {short(j)} on {c.name}: no record for {J['not_asked']} pairs.")
            u = unit(c, J, draws, SEED + 10 * ci + ji)
            key = f"{short(j)} | {c.name}"
            r = res[key] = {"judge": j, "case": c.name, "systems": [len(c.old), len(c.new)], "pool": len(c.P), "holes": len(c.HO), "labels": c.n, "relevant_pool": float((c.h[c.P] >= c.need).mean()), "relevant_holes": float((c.h[c.HO] >= c.need).mean()),
                            "truth": u["truth"], "alone": u["alone"], **{k: J[k] for k in ("not_asked", "no_grade", "no_probs")}, "fills": {}, "better": {}}
            for f, e in u["err"].items():
                r["fills"][f] = {"size": u["size"][f], "agree": u["agree"][f]}
                for m in METRICS:
                    g = e[m] @ W[c.name]
                    r["fills"][f][m] = {"error": float(np.median(e[m].mean(1))), "abs": med(e[m]), "ci": [float(np.quantile(np.median(g, 0), q)) for q in (.025, .975)]}
                    if f in ("recipe", *c.readings):
                        boots[key, f, m] = np.median(np.abs(g), 0)
            for m in METRICS:
                r["better"][m] = min(c.readings, key=lambda f: r["fills"][f][m]["abs"])
    return {"units": res, "diff": {m: interval(res, boots, m) for m in METRICS}, "verdicts": None}


def interval(res: dict, boots: dict, m: str) -> list:
    """Mean over units of |error| of the recipe minus |error| of the better reading, with a 95% interval over topics."""
    x = np.mean([boots[k, "recipe", m] - boots[k, r["better"][m], m] for k, r in res.items()], axis=0)
    return [float(np.mean([r["fills"]["recipe"][m]["abs"] - r["fills"][r["better"][m]][m]["abs"] for r in res.values()])), float(np.quantile(x, .025)), float(np.quantile(x, .975))]


def verdicts(A: dict) -> dict:
    U = A["units"]
    a = lambda r, f, m: r["fills"][f][m]["abs"]
    out = {}
    for name, m in (("C1", "ndcg"), ("C2", "p10")):
        n = sum(a(r, "recipe", m) < a(r, r["better"][m], m) for r in U.values())
        d = A["diff"][m]
        out[name] = ("holds" if n >= 12 and d[2] < 0 else "does not hold", f"{m}: recipe below the better reading in {n} of {len(U)} units; mean difference {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]")
    covid = [r for r in U.values() if r["case"] != "dl21"]
    n = sum(a(r, "recipe", "ndcg") < a(r, "recipe, pool labels", "ndcg") for r in covid)
    out["C3"] = ("holds" if n >= 9 else "does not hold", f"ndcg: labels from the holes below labels from the pool in {n} of {len(covid)} TREC-COVID units")
    n = sum(a(r, "recipe", "ndcg") < min(a(r, f, "ndcg") for f in ("not relevant", "left out", "labels only")) for r in U.values())
    out["C4"] = ("holds" if n >= 14 else "does not hold", f"ndcg: recipe below the three ways without a judge in {n} of {len(U)} units")
    for name, f in (("C1 with the labelled pairs left out", "recipe, labels out"), ("C1 with the labelled pairs kept human", "recipe, labels kept")):
        n = sum(a(r, f, "ndcg") < a(r, r["better"]["ndcg"], "ndcg") for r in U.values())
        out[name] = ("report only", f"{n} of {len(U)} units")
    return out


# ───────────────────────────── commands ─────────────────────────────

def cmd_stepa(args) -> None:
    data_dir = Path(args.data_dir)
    df, H = load(data_dir), human(data_dir)
    print("ROUND-10 STEP A (blind: no grade of a pair is compared with the label of that pair)")
    want = {(ds, j): n for ds, n in (("dl21", 1876), (rp.DATASET, 7781)) for j in rc.JUDGES}
    for (ds, j), n in want.items():
        d = df[(df.model_id == j) & (df.dataset == ds)]
        h = np.array([v for k, v in H.items() if k[0] == ds])
        s = pd.to_numeric(d[d.parse_ok.astype(bool)].score).to_numpy()
        need = 2 if ds == "dl21" else 1
        print(f"\n### {j} | {ds}\n- records {len(d)} / {n} (round 10: {int(d.new.sum())}), providers {sorted(set(d.provider))}, cost of the new ones {d[d.new].cost.sum():.2f} USD, a grade in {d.parse_ok.mean():.4f}, an expected grade in {d.egrade.notna().mean():.4f}")
        if not len(s):
            continue
        print(f"- grades 0-3: {' / '.join(f'{(s == g).mean():.3f}' for g in range(4))}; mean {s.mean():.4f}; assessors' mean {h.mean():.4f}; share judged relevant (grade 2 or 3) / assessors' share {(s >= 2).mean() / (h >= need).mean():.3f}"
              + ("" if ds == "dl21" else f"; with grade 1 as relevant {(s >= 1).mean() / (h >= need).mean():.3f}"))


def cmd_stepc(args) -> None:
    pred = (REPO / "paper" / "PREDICTIONS.md").read_text(encoding="utf-8")
    if not rc.rc5.has_heading(pred, STEP_B_HEADING):
        sys.exit(f"STOP: '{STEP_B_HEADING}' is not in paper/PREDICTIONS.md.")
    recs = rc.scan(Path(args.data_dir))
    miss = [(c["judge"], c["dataset"]) for c in rc.chunks(Path(args.data_dir)) if rc.have(recs, c) < c["calls"]]
    if miss:
        sys.exit(f"STOP: incomplete {miss}.")
    A = analyse(Path(args.data_dir))
    A["verdicts"] = verdicts(A)
    report(A)
    A["without_doubtful"] = analyse(Path(args.data_dir), drop=DOUBTFUL)
    doubtful(A)
    if args.json:
        Path(args.json).write_text(json.dumps(A, indent=1), encoding="utf-8")
        print("wrote", args.json)


def report(A: dict) -> None:
    print("ROUND-10 STEP C  error of the gap new - old when a judge labels the holes")
    for k, r in A["units"].items():
        t = r["truth"]
        print(f"\n== {k}  systems old {r['systems'][0]}, new {r['systems'][1]}; pool {r['pool']} (relevant {r['relevant_pool']:.2f}), holes {r['holes']} ({r['relevant_holes']:.2f}), labels {r['labels']}; true gap NDCG {t['ndcg']:+.4f}, P@10 {t['p10']:+.4f}"
              f"\n   pairs not asked {r['not_asked']}, without a grade {r['no_grade']}, without probabilities {r['no_probs']}; left alone in {r['alone']['recipe']:.2f} of the draws (pool labels {r['alone']['recipe, pool labels']:.2f}); better reading: NDCG {r['better']['ndcg']}, P@10 {r['better']['p10']}")
        for f, x in r["fills"].items():
            one = lambda m: f"{x[m]['error']:+.4f} [{x[m]['ci'][0]:+.4f}, {x[m]['ci'][1]:+.4f}] |{x[m]['abs']:.4f}|"
            print(f"     {f:<22} NDCG {one('ndcg')}  P@10 {one('p10')}  relevant holes / assessors' {x['size']:.2f}  same conclusions {x['agree']:.2f}")
    print("\n[P] registered predictions")
    for k, (v, why) in A["verdicts"].items():
        print(f"  {k}: {v}.  {why}")


def doubtful(A: dict) -> None:
    B = A["without_doubtful"]
    print("\n[D] without the systems of doubtful kind (report only)")
    for k, r in B["units"].items():
        x = lambda f, m: r["fills"][f][m]["abs"]
        print(f"  {k:<34} systems {r['systems'][0]} / {r['systems'][1]}, holes {r['holes']}, labels {r['labels']}  " + "  ".join(f"{m}: recipe {x('recipe', m):.4f}, better reading ({r['better'][m]}) {x(r['better'][m], m):.4f}" for m in METRICS))


# ───────────────────────────── self-test ─────────────────────────────

def synthetic(d: Path, shift: dict, seed: int = 0) -> None:
    """Judges whose expected grade is the assessors' latent grade plus noise and a shift."""
    rng = np.random.default_rng(seed)
    (d / "inputs").mkdir(parents=True)
    cases, rel = {}, {}
    for name in CASES:
        ds, topics = ("dl21", range(100, 120)) if name == "dl21" else (rp.DATASET, range(1, 21))
        docs = {str(q): [f"{name}-{q}-{i}" for i in range(40)] for q in topics}
        lat = {(q, x): rng.normal(1.3, 1.0) for q, v in docs.items() for x in v}
        rel.update({(ds, *k): (float(v), int(np.clip(round(v), 0, 3)) if ds == "dl21" else int(np.clip(round(v - .5), 0, 2))) for k, v in lat.items()})
        cases[name] = {}
        for i in range(8):
            sk, off = (.5, 0) if i < 5 else (1.5, 12)
            cases[name][f"s{i}"] = {"kind": "old" if i < 5 else "new", "top": {q: sorted(v[off:off + 25], key=lambda x: -(sk * lat[q, x] + rng.normal(0, 1.5)))[:10] for q, v in docs.items()}}
    (d / "inputs" / rp.RUNS_NAME).write_text(json.dumps(cases))
    used = {(("dl21" if n == "dl21" else rp.DATASET), q, x) for n, c in cases.items() for r in c.values() for q, v in r["top"].items() for x in v}
    hold = sorted(used)
    line = lambda k: json.dumps({"dataset": k[0], "qid": k[1], "docid": k[2], "rel": rel[k][1]}) + "\n"
    dl = [k for k in hold if k[0] == "dl21"]
    (d / "inputs" / rp.DL21_FILES[0]).write_text("".join(map(line, dl[::2])))
    (d / "inputs" / rp.TOPUP).write_text("".join(map(line, dl[1::2])))
    (d / "inputs" / rp.PAIRS_NAME).write_text("".join(line(k) for k in hold if k[0] != "dl21"))
    cov = [k for k in hold if k[0] != "dl21"]
    early, later = set(cov[::9]), set(cov[1::9])
    (d / "inputs" / rp.ASK_NAME).write_text("".join(line(k) for k in cov if k not in early | later))
    where = {**{k: 0 for k in dl[::2]}, **{k: 1 for k in early}, **{k: 2 for k in later}}
    for j in rc.JUDGES:
        for k in hold:
            x = rel[k][0] + shift.get(k[0], 0) + rng.normal(0, .5)
            p = np.exp(-2 * (np.arange(4) - x) ** 2)
            p /= p.sum()
            g = int(p.argmax())
            r = {"model_id": j, "provider": rc.rc.JUDGES[j][1], "prompt_id": rc.WRAPPER, "politeness_level": 3, "dataset": k[0], "qid": k[1], "docid": k[2], "run": 1, "score": g, "parse_ok": True, "finish_reason": "stop", "raw_output": str(g),
                 "grade_logprobs": [{"token": str(g), "logprob": float(np.log(p[g])), "top": [[str(i), float(np.log(max(p[i], 1e-12)))] for i in range(4)]}], "usage": {"cost": 0.0}}
            sub, ds = STORED[j][where[k]] if k in where else (rc.SUBTREE, k[0])
            r["dataset"] = ds
            fp = d / sub / "raw" / rc.rc5.slug(j) / f"{rc.WRAPPER}__run1.jsonl"
            fp.parent.mkdir(parents=True, exist_ok=True)
            with open(fp, "a") as f:
                f.write(json.dumps(r) + "\n")


def selftest() -> None:
    import contextlib
    import io
    import tempfile
    n = 0

    def check(c, label):
        nonlocal n
        if not c:
            sys.exit(f"SELFTEST FAILED: {label}")
        n += 1
        print(f"  ok  {label}")

    e, h = np.array([.1, .2, .9, 1.4, 2.6, 2.9]), np.array([0, 0, 0, 0, 1, 2])
    b = boundaries(e, h, 2)
    check([(e >= x).sum() for x in b] == [2, 1] and list(boundaries(e, np.zeros(6), 2) > 2.9) == [True, True], "boundaries leave as many pairs above as the assessors; none relevant puts them above all")
    check(list((np.array([1., 1, 1, 2]) >= boundaries(np.array([1., 1, 1, 2]), np.array([0, 0, 1, 1]), 1)[0])) == [False] * 3 + [True], "tied values stay together, on the side that is closer")
    check(aligned(np.array([0, 1, 2]), np.array([2, 0, 1]), 2) and not aligned(np.array([1, 1, 1, 2]), np.array([1, 1, 2, 2]), 2), "left alone only when every boundary is met")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "a"
        synthetic(d, {"dl21": .7, rp.DATASET: -.6})
        df, H = load(d), human(d)
        runs = json.loads((d / "inputs" / rp.RUNS_NAME).read_text())
        c = Case("treccovid2", runs["treccovid2"], H)
        J = judge_of(df, rc.JUDGES[0], c)
        check((J["not_asked"], J["no_grade"], J["no_probs"]) == (0, 0, 0) and J["grades"]["looser"].sum() > J["grades"]["as fixed"].sum() and judge_of(df, rc.JUDGES[1], Case("dl21", runs["dl21"], H))["not_asked"] == 0, "records found: round 10 and the stored ones together; two readings on TREC-COVID")
        gone = d / "round7" / "raw" / rc.rc5.slug(rc.JUDGES[0]) / f"{rc.WRAPPER}__run1.jsonl"
        text = gone.read_text()
        gone.write_text("")
        try:
            analyse(d, 2, 5)
            check(False, "missing records stop the analysis")
        except SystemExit as x:
            check("no record for" in str(x), "missing records stop the analysis, they are not read as grade 0")
        gone.write_text(text)
        t = c.tables(c.h)
        q, s = 3, int(c.new[0])
        at = {p: i for i, p in enumerate(c.pairs)}
        docs = runs["treccovid2"][c.L.names[s]]["top"][c.L.topics[q]]
        lab = c.h.copy()
        lab[at[c.L.topics[q], docs[0]]] = np.nan
        x = [c.h[at[c.L.topics[q], k]] for k in docs]
        ideal = lambda drop: sorted((c.h[i] for i, p in enumerate(c.pairs) if p[0] == c.L.topics[q] and p[1] != drop), reverse=True)[:10]
        dcg = lambda v: sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(v))
        u = c.tables(lab)
        check(abs(t["ndcg"][s, q] - dcg(x) / dcg(ideal(None))) < 1e-12 and abs(u["ndcg"][s, q] - dcg(x[1:]) / dcg(ideal(docs[0]))) < 1e-12 and abs(t["p10"][s, q] - np.mean([g >= 1 for g in x])) < 1e-12 and abs(u["p10"][s, q] - np.mean([g >= 1 for g in x[1:]])) < 1e-12,
              "NDCG@10 and P@10 by hand, with all labels and with one left out")
        from scipy.stats import ttest_rel
        k = conclusions(t["ndcg"], c)
        want = [[0 if ttest_rel(t["ndcg"][a], t["ndcg"][o]).pvalue >= .05 else np.sign((t["ndcg"][a] - t["ndcg"][o]).mean()) for o in c.old] for a in c.new]
        check((k == np.array(want)).all(), "conclusions agree with scipy's paired t test")
        perfect = {"grades": {r: c.h.copy() for r in READINGS}, "e": c.h.copy()}
        r = unit(c, perfect, 5, 0)
        check(all(np.abs(r["err"][f][m]).max() < 1e-12 for f in (*READINGS, *RECIPES) for m in METRICS) and r["alone"]["recipe"] == 1 and np.abs(r["err"]["not relevant"]["ndcg"]).max() > 0, "a judge that agrees with the assessors is left alone and makes no error")
        A = analyse(d, 40, 100)
        A["verdicts"] = verdicts(A)
        U = A["units"]
        check(len(U) == 16 and all(r["labels"] == rp.n_labels(r["holes"]) for r in U.values()) and set(U["glm-5.2 | dl21"]["fills"]) == {"not relevant", "left out", "labels only", "as fixed", *RECIPES}, "16 units, one reading on DL21")
        check(all(r["fills"]["as fixed"]["size"] > 1 for r in U.values() if r["case"] == "dl21") and all(r["fills"]["as fixed"]["size"] < 1 for r in U.values() if r["case"] != "dl21") and all(abs(r["fills"]["recipe"]["size"] - 1) < .12 for r in U.values()), "a lenient and a strict judge, both brought to the assessors' count")
        check(A["verdicts"]["C1"][0] == "holds" and A["verdicts"]["C4"][0] == "holds", "shifted judges: the recipe wins")
        B = json.loads(json.dumps(A))
        for r in list(B["units"].values())[:5]:
            r["fills"]["recipe"]["ndcg"]["abs"] = 1.0
        C = json.loads(json.dumps(A))
        C["diff"]["ndcg"][2] = .001
        check(verdicts(B)["C1"][0] == verdicts(B)["C4"][0] == verdicts(C)["C1"][0] == "does not hold", "C1 needs 12 units and an interval below zero, C4 14 units")
        W = weights({x: Case(x, runs[x], H) for x in CASES}, 7, 0)
        check((W["treccovid2"] == W["treccovid4"]).all() and np.allclose(W["dl21"].sum(0), 1), "the rounds of TREC-COVID are resampled together")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            report(A)
            cmd_stepa(argparse.Namespace(data_dir=str(d)))
            A["without_doubtful"] = analyse(d, 5, 20, {"treccovid2": ("s0", "s7")})
            doubtful(A)
        check([r["systems"] for r in A["without_doubtful"]["units"].values()] == [[4, 2]] * 4 and "[D]" in buf.getvalue(), "the repeat without some systems drops them and their documents")
        check(buf.getvalue().count("\n== ") == 16 and buf.getvalue().count("### ") == 8 and "C2:" in buf.getvalue(), "both reports print")
        pred = REPO / "paper" / "PREDICTIONS.md"
        if not rc.rc5.has_heading(pred.read_text(encoding="utf-8"), STEP_B_HEADING):
            try:
                cmd_stepc(argparse.Namespace(data_dir=str(d), json=None))
                check(False, "Step C refuses")
            except SystemExit as x:
                check(STEP_B_HEADING in str(x), "Step C refuses before Step B is registered")
    print(f"selftest: {n} checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stepa", "stepc"):
        s = sub.add_parser(name)
        s.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
        if name == "stepc":
            s.add_argument("--json", default=None)
    sub.add_parser("selftest")
    args = ap.parse_args()
    {"stepa": cmd_stepa, "stepc": cmd_stepc, "selftest": lambda _: selftest()}[args.cmd](args)


if __name__ == "__main__":
    main()
