"""Round 9: plan and drive the collection.  Four parts, each in its own subtree of $DATA_DIR/round9.

    main   a larger judge with token probabilities, of a family not used before
           (z-ai/glm-5.2); all pairs of dl21, dl22, antique, treccovid;
           seven tone wrappers (L1_a L2_a L3_a L3_b L3_c L4_a L5_a)
    holes  the pairs of scripts/round9_pairs.py (TREC-COVID round 5): the three low-cost judges with
           token probabilities, the same seven wrappers; the larger judge, L3_a only
    p100   gpt-5.6-sol and claude-opus-5 answer on 0-100 (L3_a_p100, a wrapper of round 5), on the
           frozen 40% pairs of dl22, antique, treccovid, product23, and claude-opus-5 also on dl21
    flag6  gpt-6-sol, once with L3_a (grades 0-3) and once with L3_a_p100, on the frozen 40% pairs
           of the five collections

The two larger judges first registered (mistralai/mistral-large-4-0, x-ai/grok-4.3) failed the trial:
one cannot run without reasoning, the other returns no token probabilities.  The ten trial records of
the second stay on disk, count toward the cap and are not used.  z-ai/glm-5.2 takes the place of both.
Its first provider, StreamLake, often returns the alternatives of the token before the grade in place of
those of the grade; it is collected at Alibaba, in subtrees of its own (main_alibaba, holes_alibaba).
The ten StreamLake trial records stay on disk, count toward the cap and are not used.

One run of each.  No wrapper is new; the rubric and the experiment key are unchanged.  The parts are
kept apart on disk because 115 pairs of `holes` are also pairs of treccovid and the key has no field
for the collection.

Nothing is sent unless paper/PREDICTIONS.md carries the registration: its heading and, after it, the
sha256 of the wrapper files, of scripts/v21_recipe.py, config/models.yaml and src/collect.py, of every
pair file on disk and of the ranked lists.  The recorded cost (usage.cost) plus the next chunk plus a reserve stays under the cap; the
cap can be lowered, never raised.

    python scripts/round9_collect.py plan  --data-dir $DATA_DIR
    python scripts/round9_collect.py dry   --data-dir $DATA_DIR      # 5 calls per judge and part, then `check`
    python scripts/round9_collect.py check --data-dir $DATA_DIR      # providers, probabilities, prices; no grade is compared with a label
    python scripts/round9_collect.py drive --data-dir $DATA_DIR [--parts holes] [--judges glm] [--cap 80]
    python scripts/round9_collect.py selftest
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

import round5_collect as rc5  # noqa: E402
import round9_pairs as rp  # noqa: E402
from round5_analysis import fine_value  # noqa: E402
from round7_collect import has_probs, sha256  # noqa: E402

REG_HEADING = "# Round 9 预登记"
MAIN, R5B, RECIPE = rc5.MAIN_FILE, rc5.R5B_FILE, "scripts/v21_recipe.py"
FROZEN = (MAIN, R5B, RECIPE, "config/models.yaml", "src/collect.py")
CAP_MAX = 80.0              # approved ceiling (2026-12-28); --cap may lower it, never raise it
RESERVE = 3.0               # USD kept free for chunks of other judges in flight (one process per judge is allowed)
LOGPROBS, MIN_SHARE = 5, 0.99          # share of the graded answers that carry token probabilities
MIN_ANSWERED = 0.95
MAX_COMPLETION = 20         # mean completion tokens; more means the judge reasons before it answers
MAX_PRICE = 1.15            # recorded cost over the cost of the same tokens at the registered prices; more means another endpoint

QWEN, V4, V41, GPT, OPUS = rc5.QWEN, rc5.V4, rc5.V41, rc5.GPT, rc5.OPUS
GLM, GPT6 = "z-ai/glm-5.2", "openai/gpt-6-sol"
DROPPED = ("mistralai/mistral-large-4-0", "x-ai/grok-4.3")     # failed the trial
FIRST = " (first provider)"
LARGE, CHEAP, FLAG = (GLM,), (QWEN, V4, V41), (GPT, OPUS)
# judge -> (provider passed to the collector or None for the one of config/models.yaml, provider expected in the records)
JUDGES = {GLM: (None, "Alibaba"), GPT6: (None, "OpenAI"), QWEN: (None, "Alibaba"), V4: ("Cohere", "Cohere"), V41: ("Cohere", "Cohere"), GPT: (None, "OpenAI"), OPUS: (None, "Anthropic")}
WRAPPERS = ("L3_a", "L1_a", "L5_a", "L3_b", "L3_c", "L2_a", "L4_a")
NEUTRAL, P100 = "L3_a", "L3_a_p100"
FULL, SUB = ("dl21", "dl22", "antique", "treccovid"), ("dl21", "dl22", "antique", "treccovid", "product23")
SUBSAMPLED = ("p100", "flag6")      # parts on the frozen 40% pairs
file_of = lambda pid: R5B if pid == P100 else MAIN
SECOND = {GLM: "_alibaba"}          # judges moved to a second provider -> suffix of their subtrees
subtree = lambda part, judge: f"round9/{part}{SECOND.get(judge, '')}"
# part -> [(judge, collections, wrappers, wrapper file or None for the file of each wrapper, log-probabilities)]
PARTS = {
    "holes": [(j, (rp.DATASET,), WRAPPERS, MAIN, LOGPROBS) for j in CHEAP] + [(j, (rp.DATASET,), (NEUTRAL,), MAIN, LOGPROBS) for j in LARGE],
    "main": [(j, FULL, WRAPPERS, MAIN, LOGPROBS) for j in LARGE],
    "p100": [(GPT, SUB[1:], (P100,), R5B, 0), (OPUS, SUB, (P100,), R5B, 0)],
    "flag6": [(GPT6, SUB, (NEUTRAL, P100), None, 0)],
}
N_PAIRS = {"pairs_dl21.jsonl": 1551, "pairs_dl22.jsonl": 2146, "pairs_antique.jsonl": 1985, "pairs_treccovid.jsonl": 2000, rp.PAIRS_NAME: 3461,
           "pairs_dl21_flagship40.jsonl": 622, "pairs_dl22_flagship40.jsonl": 859, "pairs_antique_flagship40.jsonl": 795, "pairs_treccovid_flagship40.jsonl": 800, "pairs_product23_flagship40.jsonl": 886}

# USD per million tokens (input, output), completion tokens per call, prompt tokens relative to the
# DeepSeek tokenizer (measured for qwen3.7-plus, assumed for the others); prompt tokens by collection.
# Prices: public list, 2026-12-28, glm-5.2 and gpt-6-sol 2026-12-29 (the entry of gpt-5.6-sol in config/models.yaml holds an older, lower one).
PRICE = {V4: (0.07, 0.14, 7, 1.0), V41: (0.195, 0.66, 7, 1.0), QWEN: (0.40, 1.60, 6, 1.09), GLM: (0.966, 3.036, 8, 1.1), GPT6: (2.0, 10.0, 10, 1.1), GPT: (5.0, 30.0, 10, 1.1), OPUS: (5.0, 25.0, 12, 1.45)}
TOKENS = {"dl21": 215, "dl22": 215, "antique": 205, "treccovid": 437, "product23": 440, rp.DATASET: 440}


def usd(judge: str, prompt: float, completion: float) -> float:
    return (prompt * PRICE[judge][0] + completion * PRICE[judge][1]) / 1e6


def unit_usd(judge: str, ds: str) -> float:
    return usd(judge, TOKENS[ds] * PRICE[judge][3], PRICE[judge][2])


def pairs_name(part: str, ds: str) -> str:
    return f"pairs_{ds}_flagship40.jsonl" if part in SUBSAMPLED else f"pairs_{ds}.jsonl"


def chunks(data_dir: Path, parts=None, judges=None) -> list:
    """The neutral wrapper of every collection first, so a stop before the end leaves whole wrappers."""
    out = []
    for part, rows in PARTS.items():
        if parts and part not in parts:
            continue
        for i in range(len(WRAPPERS)):
            for judge, dss, wrappers, file, logprobs in rows:
                if i >= len(wrappers) or (judges and not any(x in judge for x in judges)):
                    continue
                for ds in dss:
                    pf = data_dir / "inputs" / pairs_name(part, ds)
                    calls = rc5.n_lines(pf)
                    out.append({"part": part, "judge": judge, "dataset": ds, "prompt_id": wrappers[i], "file": file or file_of(wrappers[i]), "provider": JUDGES[judge][0], "logprobs": logprobs,
                                "subtree": subtree(part, judge), "pairs": str(pf), "calls": calls, "usd": calls * unit_usd(judge, ds)})
    return out


def files(data_dir: Path, part: str) -> list:
    """[(file, True if the judge's records in this subtree are the ones used)] of a part."""
    moved = {rc5.slug(j): j for j in SECOND}
    first = [(fp, fp.parent.name not in moved) for fp in sorted((data_dir / "round9" / part / "raw").glob("*/*__run*.jsonl"))]
    return first + [(fp, True) for s, j in moved.items() for fp in sorted((data_dir / subtree(part, j) / "raw" / s).glob("*__run*.jsonl"))]


def scan(data_dir: Path) -> dict:
    """(part, judge) -> counts; `by` counts records by (collection, wrapper).  Records of a judge at its
    first provider are kept under (part, judge + FIRST): they count toward the cap only."""
    out = {}
    for part in PARTS:
        for fp, used in files(data_dir, part):
            pid = fp.name.split("__run")[0]
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    a = out.setdefault((part, str(r.get("model_id")) + ("" if used else FIRST)), {"records": 0, "cost": 0.0, "listed": 0.0, "providers": set(), "answered": 0, "with_probs": 0, "prompt": 0, "completion": 0, "reasoning": 0, "by": {}})
                    u = r.get("usage") or {}
                    pt, ct = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
                    a["records"] += 1
                    a["cost"] += float(u.get("cost") or 0.0)
                    a["listed"] += usd(r["model_id"], pt, ct) if r.get("model_id") in PRICE else 0.0
                    a["providers"].add(str(r.get("provider")))
                    a["answered"] += fine_value(r.get("raw_output"), "p100") is not None if pid == P100 else bool(r.get("parse_ok"))
                    a["with_probs"] += has_probs(r)
                    a["prompt"] += pt
                    a["completion"] += ct
                    a["reasoning"] += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                    k = (str(r.get("dataset")), pid)
                    a["by"][k] = a["by"].get(k, 0) + 1
    return out


def spent(recs: dict) -> float:
    return float(sum(a["cost"] for a in recs.values()))


def planned() -> dict:
    return {(part, row[0]): row for part, rows in PARTS.items() for row in rows}


def faults(recs: dict, parts=None, judges=None, need_records: bool = False) -> list:
    out = []
    for (part, judge), (_, dss, wrappers, _, logprobs) in planned().items():
        if (parts and part not in parts) or (judges and not any(j in judge for j in judges)):
            continue
        a, name, want = recs.get((part, judge)), f"{part} {judge}", JUDGES[judge][1]
        if not a:
            if need_records:
                out.append(f"{name}: no records on disk (run `dry` first)")
            continue
        n = a["records"]
        idle = [f for f in {file_of(w) for w in wrappers} if not any(file_of(k[1]) == f for k in a["by"])]
        if need_records and idle:
            out.append(f"{name}: no records with the wrappers of {idle} (run `dry` first)")
        if a["providers"] != {want}:
            out.append(f"{name}: providers on disk {sorted(a['providers'])}, registered {want}")
        if logprobs and a["with_probs"] < MIN_SHARE * a["answered"]:
            out.append(f"{name}: token probabilities in {a['with_probs']} of {a['answered']} graded answers")
        if a["answered"] < MIN_ANSWERED * n:
            out.append(f"{name}: a score in {a['answered']} of {n} answers")
        if a["completion"] > MAX_COMPLETION * n or a["reasoning"] > 0:
            out.append(f"{name}: {a['completion'] / n:.0f} completion tokens per call, {a['reasoning']} reasoning tokens")
        if a["cost"] <= 0:
            out.append(f"{name}: the records carry no cost, so the cap cannot be kept")
        elif a["cost"] > MAX_PRICE * a["listed"]:
            out.append(f"{name}: charged {a['cost'] / a['listed']:.2f} times the registered prices")
        odd = {k for k in a["by"] if k[0] not in dss or k[1] not in wrappers}
        if odd:
            out.append(f"{name}: records outside the plan {sorted(odd)[:3]}")
    return out + [f"{k}: not in the plan" for k in recs if k not in planned() and k[1] not in DROPPED and not k[1].endswith(FIRST)]


def registered(data_dir: Path, pred: str | None = None) -> str:
    """Empty if the registration is in place, else what is missing."""
    pred = (REPO / "paper" / "PREDICTIONS.md").read_text(encoding="utf-8") if pred is None else pred
    if not rc5.has_heading(pred, REG_HEADING):
        return f"'{REG_HEADING}' is not in paper/PREDICTIONS.md"
    reg = pred[pred.index("\n" + REG_HEADING) if "\n" + REG_HEADING in pred else 0:]
    inp = data_dir / "inputs"
    for name, n in N_PAIRS.items():
        if not (inp / name).exists() or rc5.n_lines(inp / name) != n:
            return f"{inp / name} is missing or does not hold {n} pairs"
    if not (inp / rp.RUNS_NAME).exists():
        return f"{inp / rp.RUNS_NAME} is missing"
    for name, p in [(f, REPO / f) for f in FROZEN] + [(f, inp / f) for f in (*N_PAIRS, rp.RUNS_NAME)]:
        if sha256(p) not in reg:
            return f"the sha256 of {name} ({sha256(p)[:12]}…) is not in the registration"
    return ""


def per_call(c: dict, a: dict | None) -> float:
    """The estimate, scaled by what this judge's records cost against the estimate of the same calls;
    never below the estimate while the records are few."""
    unit = unit_usd(c["judge"], c["dataset"])
    if not a or not a["records"]:
        return unit
    est = sum(n * unit_usd(c["judge"], ds) for (ds, _), n in a["by"].items() if ds in TOKENS)
    f = a["cost"] / est if est else 1.0
    return unit * (f if a["records"] >= 1000 else max(1.0, f))


def have(recs: dict, c: dict) -> int:
    return recs.get((c["part"], c["judge"]), {"by": {}})["by"].get((c["dataset"], c["prompt_id"]), 0)


def estimate_left(data_dir: Path, recs: dict) -> float:
    return sum(per_call(c, recs.get((c["part"], c["judge"]))) * max(0, c["calls"] - have(recs, c)) for c in chunks(data_dir))


def print_check(recs: dict) -> None:
    for (part, judge), (_, dss, wrappers, _, logprobs) in planned().items():
        a = recs.get((part, judge))
        if not a:
            print(f"  {part:<6} {judge:<30} no records")
            continue
        n = a["records"]
        print(f"  {part:<6} {judge:<30} records {n:>6}  collection x wrapper {len(a['by'])}/{len(dss) * len(wrappers)}  providers {sorted(a['providers'])} (registered {JUDGES[judge][1]})  a score in {a['answered'] / n:.4f}"
              f"  token probabilities {a['with_probs'] / n:.4f}  tokens {a['prompt'] / n:.0f} + {a['completion'] / n:.1f} (reasoning {a['reasoning']})  cost {a['cost']:.4f} USD ({a['cost'] / n:.2e} per call, {a['cost'] / max(a['listed'], 1e-12):.2f} of the registered prices)")
    print(f"  recorded cost of the round-9 records: {spent(recs):.2f} USD of {CAP_MAX:.2f}")


def cmd_plan(args) -> None:
    data_dir = Path(args.data_dir)
    ch, recs = chunks(data_dir), scan(data_dir)
    print("ROUND-9 PLAN  one run of each wrapper")
    for (part, judge), row in planned().items():
        sel = [c for c in ch if (c["part"], c["judge"]) == (part, judge)]
        print(f"  {part:<6} {judge:<30} {JUDGES[judge][1]:<10} collections {len(row[1])} wrappers {len(row[2])}  calls {sum(c['calls'] for c in sel):>6}  est. {sum(c['usd'] for c in sel):>6.2f} USD")
    print(f"  total calls {sum(c['calls'] for c in ch)}, est. {sum(c['usd'] for c in ch):.2f} USD; cap {CAP_MAX:.2f}, reserve {RESERVE:.2f}")
    print(f"  on disk: {sum(a['records'] for a in recs.values())} records, recorded cost {spent(recs):.2f} USD; left about {estimate_left(data_dir, recs):.2f} USD")
    miss = registered(data_dir)
    print("  registration: " + ("in place" if not miss else f"NOT in place ({miss}); dry and drive will refuse"))


def cmd_check(args) -> None:
    recs = scan(Path(args.data_dir))
    print("ROUND-9 CHECK  (providers, token probabilities, prices; no grade is compared with a label)")
    print_check(recs)
    bad = faults(recs, need_records=True)
    if bad:
        sys.exit("STOP: " + "; ".join(bad) + ". Do not start the collection; report.")
    print("  ok: every judge has records in every part, from its registered provider and at its registered prices")


def run_chunk(c: dict, data_dir: Path, dry_run: bool) -> None:
    r = subprocess.run(rc5.collect_cmd(c, data_dir, dry_run) + ["--runs", "1"], cwd=REPO)
    if r.returncode != 0:
        sys.exit(f"STOP: src.collect exited with {r.returncode}.")


def cmd_dry(args) -> None:
    data_dir = Path(args.data_dir)
    miss = registered(data_dir)
    if miss:
        sys.exit(f"STOP: {miss}. Round 9 is registered before any call.")
    if spent(scan(data_dir)) + 0.5 > CAP_MAX:
        sys.exit("STOP before the cap.")
    seen = set()
    for c in chunks(data_dir):
        if (c["part"], c["judge"], c["file"]) not in seen:
            seen.add((c["part"], c["judge"], c["file"]))
            print(f"dry-run: {c['part']} {c['judge']} {c['dataset']} {c['prompt_id']}, 5 pairs", flush=True)
            run_chunk(c, data_dir, True)
    cmd_check(args)


def cmd_drive(args) -> None:
    if args.cap > CAP_MAX:
        sys.exit(f"ERROR: --cap {args.cap} is above the approved ceiling ({CAP_MAX}).")
    data_dir = Path(args.data_dir)
    miss = registered(data_dir)
    if miss:
        sys.exit(f"STOP: {miss}. Round 9 is registered before any call.")
    split = lambda s: [x.strip() for x in s.split(",")] if s else None
    ps, js = split(args.parts), split(args.judges)
    if ps and set(ps) - set(PARTS):
        sys.exit(f"ERROR: unknown part; parts are {list(PARTS)}.")
    ch = chunks(data_dir, ps, js)
    if not ch:
        sys.exit("ERROR: nothing selected.")
    recs = scan(data_dir)
    if spent(recs) + estimate_left(data_dir, recs) + RESERVE > CAP_MAX:
        sys.exit("STOP: the estimate of the whole round does not fit under the ceiling. Report; the scope is not cut here.")
    print(f"ROUND-9 DRIVE  cap {args.cap:.2f} USD (reserve {RESERVE:.2f})  chunks {len(ch)}")
    for i, c in enumerate(ch, 1):
        recs = scan(data_dir)
        bad = faults(recs, ps, js, need_records=True)
        if bad:
            sys.exit("STOP: " + "; ".join(bad) + ". Nothing was sent for this chunk.")
        n = have(recs, c)
        left, sp = max(0, c["calls"] - n), spent(recs)
        est = left * per_call(c, recs[c["part"], c["judge"]])
        head = f"[{i}/{len(ch)}] {c['part']} {c['judge']} {c['dataset']} {c['prompt_id']}: {n}/{c['calls']} on disk, spent {sp:.2f}"
        if left == 0:
            print(head + "  complete, skipped")
            continue
        if sp + est + RESERVE > args.cap:
            sys.exit(head + f"\nSTOP before the cap: spent {sp:.2f} + {est:.2f} + reserve {RESERVE:.2f} > {args.cap:.2f} USD. Nothing was sent for this chunk. Report; the scope is not cut here.")
        print(head + f"  collecting {left} (about {est:.2f} USD)", flush=True)
        run_chunk(c, data_dir, False)
    recs = scan(data_dir)
    print_check(recs)
    bad = faults(recs, ps, js)
    if bad:
        sys.exit("STOP: " + "; ".join(bad))
    missing = [(c["part"], c["judge"], c["dataset"], c["prompt_id"]) for c in ch if have(recs, c) < c["calls"]]
    print(f"{len(missing)} chunk(s) incomplete (run the same command again): {missing[:20]}" if missing else "all selected chunks complete")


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

    ids = {f: [v["prompt_id"] for v in yaml.safe_load(open(REPO / f, encoding="utf-8"))["variants"]] for f in (MAIN, R5B)}
    check(all([q for q in ids[f] if p in q] == [p] for p, f in [(w, MAIN) for w in WRAPPERS] + [(P100, R5B)]), "each wrapper id selects exactly one wrapper of its file")
    models = {m["model_id"]: m for m in yaml.safe_load(open(REPO / "config" / "models.yaml", encoding="utf-8"))["models"]}
    check(all([k for k in models if j in k] == [j] for j in JUDGES) and all(models[j]["reasoning_mode"] == "disabled" for j in LARGE) and models[GPT6]["reasoning_effort"] == "none"
          and models[GPT6]["provider_ignore"] == ["openai/flex", "openai/fast"] and models[GLM]["provider_order"] == ["alibaba/fp8"] and not set(DROPPED) & set(models) and "openai/fast" in models[GPT]["provider_ignore"] and all((models[j]["price_per_m_input"], models[j]["price_per_m_output"]) == PRICE[j][:2] for j in (*LARGE, GPT6)),
          "the seven judges are in config/models.yaml, each id selects one model, the other endpoints are excluded")
    src = (REPO / "src" / "collect.py").read_text(encoding="utf-8")
    check('"--runs"' in src and "args.runs or model.get" in src, "the collector takes the number of runs")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "inputs").mkdir()
        for name, n in N_PAIRS.items():
            (d / "inputs" / name).write_text(f'{{"f": "{name}"}}\n' * n)
        (d / "inputs" / rp.RUNS_NAME).write_text("{}")
        ch = chunks(d)
        by = lambda p: sum(c["calls"] for c in ch if c["part"] == p)
        check((by("main"), by("holes"), by("p100"), by("flag6")) == (7 * 7682, 3461 * 22, 3340 + 3962, 2 * 3962), f"calls: main {by('main')}, holes {by('holes')}, p100 {by('p100')}, flag6 {by('flag6')}")
        tot = sum(c["usd"] for c in ch)
        check(tot + RESERVE < CAP_MAX, f"the estimate ({tot:.2f} USD) and the reserve fit under {CAP_MAX:.0f} USD")
        arg = lambda x, k: x[x.index(k) + 1] if k in x else None
        cmd = {(c["part"], c["judge"], c["dataset"], c["prompt_id"]): rc5.collect_cmd(c, d, False) for c in ch}
        a, b, e = cmd["p100", OPUS, "dl21", P100], cmd["holes", V4, rp.DATASET, "L1_a"], cmd["main", GLM, "antique", "L5_a"]
        check(arg(a, "--prompts-file") == R5B and "--logprobs" not in a and arg(a, "--pairs").endswith("pairs_dl21_flagship40.jsonl") and arg(a, "--data-dir") == str(d / "round9" / "p100")
              and arg(b, "--provider") == "Cohere" and arg(b, "--logprobs") == "5" and arg(e, "--pairs").endswith("pairs_antique.jsonl") and "--provider" not in e and arg(e, "--data-dir") == str(d / "round9" / "main_alibaba"), "commands: wrapper files, pair files, providers, subtrees")
        a, b = cmd["flag6", GPT6, "dl22", NEUTRAL], cmd["flag6", GPT6, "dl22", P100]
        check("--prompts-file" not in a and arg(b, "--prompts-file") == R5B and "--logprobs" not in a + b and all(arg(x, "--pairs").endswith("pairs_dl22_flagship40.jsonl") and arg(x, "--data-dir") == str(d / "round9" / "flag6") for x in (a, b)), "flag6: each wrapper from its own file, on the 40% pairs, in its own subtree")
        check(("p100", GPT, "dl21", P100) not in cmd, "gpt-5.6-sol is not asked again on dl21")
        lp = [{"token": "2", "logprob": -0.1, "top": [["2", -0.1], ["1", -2.4]]}]

        def put(part, j, n=5, prov=None, ds=None, pid=None, glp=lp, price=1.0, ct=8, reason=0):
            row = planned()[part, j]
            pid, ds = pid or row[2][0], ds or row[1][0]
            r = {"model_id": j, "dataset": ds, "provider": prov or JUDGES[j][1], "parse_ok": pid != P100, "raw_output": '{"score": 72}', "grade_logprobs": glp if row[4] else None,
                 "usage": {"cost": price * usd(j, 300, ct), "prompt_tokens": 300, "completion_tokens": ct, "completion_tokens_details": {"reasoning_tokens": reason}}}
            p = d / subtree(part, j) / "raw" / rc5.slug(j) / f"{pid}__run1.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text((json.dumps(r) + "\n") * n + "{torn")

        def trial():
            for k in planned():
                put(*k)
            put("flag6", GPT6, pid=P100)

        for k in planned():
            put(*k)
        check(f"flag6 {GPT6}: no records with the wrappers of ['{R5B}']" in " ".join(faults(scan(d), need_records=True)), "a judge with two wrapper files needs a trial of each")
        trial()
        recs = scan(d)
        check(len(recs) == 8 and recs["flag6", GPT6]["answered"] == 10 and not faults(recs, need_records=True) and recs["p100", GPT]["answered"] == 5, "trial records of the eight judge-part pairs pass; a 0-100 answer counts as answered; a torn last line is skipped")
        old = d / "round9" / "main" / "raw" / rc5.slug(DROPPED[1]) / "L3_a__run1.jsonl"
        old.parent.mkdir(parents=True)
        old.write_text(json.dumps({"model_id": DROPPED[1], "dataset": "dl21", "provider": "xAI", "parse_ok": True, "usage": {"cost": 0.5}}) + "\n")
        more = scan(d)
        check(not faults(more, need_records=True) and abs(spent(more) - spent(recs) - 0.5) < 1e-9, "trial records of a dropped judge count toward the cap and are no fault")
        first = d / "round9" / "main" / "raw" / rc5.slug(GLM) / "L3_a__run1.jsonl"
        first.parent.mkdir(parents=True)
        first.write_text(json.dumps({"model_id": GLM, "dataset": "dl21", "provider": "StreamLake", "parse_ok": True, "usage": {"cost": 0.25}}) + "\n")
        both = scan(d)
        check(not faults(both, need_records=True) and abs(spent(both) - spent(more) - 0.25) < 1e-9 and both["main", GLM] == more["main", GLM], "records of a judge at its first provider count toward the cap only")
        check(tot * .97 < estimate_left(d, recs) < tot * 1.6, "what is left is never priced below the estimate while the records are few")
        put("flag6", GPT6, price=2.0)
        put("flag6", GPT6, price=2.0, pid=P100)
        put("holes", GLM, reason=40)
        put("main", GLM, glp=None)
        put("holes", V4, prov="Baidu")
        put("p100", OPUS, ds="dbpedia")
        bad = " ".join(faults(scan(d)))
        check(all(x in bad for x in ("charged 2.00 times", "200 reasoning tokens", f"main {GLM}: token probabilities in 0 of 5", "Baidu", "outside the plan")) and V41 not in bad, "another endpoint's price, reasoning, missing probabilities, another provider and an unplanned collection are faults")
        check("no records" in " ".join(faults({}, need_records=True)), "a judge without trial records is refused by drive")
        shas = "\n".join([sha256(REPO / f) for f in FROZEN] + [sha256(d / "inputs" / f) for f in (*N_PAIRS, rp.RUNS_NAME)])
        check(registered(d, f"x\n{REG_HEADING} — y\n{shas}\n") == "" and REG_HEADING in registered(d, f'as in "{REG_HEADING}"\n{shas}') and MAIN in registered(d, f"{shas}\n{REG_HEADING}\n")
              and rp.RUNS_NAME in registered(d, f"x\n{REG_HEADING}\n" + shas.rsplit("\n", 1)[0]), "the gate: the heading on a line of its own and the hashes after it")

        def refuses(**kw):
            try:
                cmd_drive(argparse.Namespace(**{"data_dir": str(d), "cap": CAP_MAX, "parts": None, "judges": None, **kw}))
                return ""
            except SystemExit as e:
                return str(e)

        check("approved ceiling" in refuses(cap=80.01), "drive refuses a cap above the approved 80 USD")
        keep = registered
        globals()["registered"] = lambda *_: ""
        try:
            trial()
            check("STOP before the cap" in refuses(cap=3.05, parts="holes"), "drive stops before the cap is crossed and sends nothing for that chunk")
            check("unknown part" in refuses(parts="hole"), "an unknown part is refused")
            put("main", GLM, price=1.1, ct=20)
            put("p100", OPUS, n=2000, price=20.0)
            check("whole round does not fit" in refuses(), "drive refuses the round when the recorded cost would break the ceiling")
        finally:
            globals()["registered"] = keep
    print(f"selftest: {n_ok} checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "dry", "check", "drive"):
        sp = sub.add_parser(name)
        sp.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
        if name == "drive":
            sp.add_argument("--cap", type=float, default=CAP_MAX, help="USD; the run stops before it is crossed (default and ceiling: the approved 80)")
            sp.add_argument("--parts", default=None, help="comma-separated: holes, main, p100, flag6")
            sp.add_argument("--judges", default=None, help="comma-separated substrings of model ids (one process per judge may run side by side)")
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "selftest":
        return selftest()
    os.chdir(REPO)
    {"plan": cmd_plan, "dry": cmd_dry, "check": cmd_check, "drive": cmd_drive}[args.cmd](args)


if __name__ == "__main__":
    main()
