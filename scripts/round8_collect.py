"""Round 8: plan and drive the collection on DBpedia-Entity v2, a collection no earlier round used.

Four judges with the log-probabilities of the grade token:

    deepseek/deepseek-v4-flash, deepseek/deepseek-v4.1-flash   at Cohere (as in rounds 5 and 7)
    tencent/hy4-flash                                         at Fireworks (regular endpoint); a judge family not used before
    qwen/qwen3.7-plus                                         at Alibaba (as in rounds 5 and 7)

The first three get 33 wrappers: the fifteen tone wrappers, the six instructions (SL, SH) and the
twelve short commands (TI, NX, SB, SX).  qwen3.7-plus gets the fifteen tone wrappers.  2,000 pairs x
2 runs: 456,000 calls.  No wrapper is new; the rubric and the experiment key are unchanged.
Records go to $DATA_DIR/round8.

Nothing is sent unless paper/PREDICTIONS.md carries the registration: its heading and, after it, the
sha256 of each wrapper file, of scripts/v21_recipe.py and of the pair file on disk.  The recorded
cost (usage.cost of the records on disk) plus the next chunk plus a reserve stays under the cap; the
cap can be lowered, never raised.

    python scripts/round8_collect.py plan  --data-dir $DATA_DIR
    python scripts/round8_collect.py dry   --data-dir $DATA_DIR      # 5 calls per judge, then `check`
    python scripts/round8_collect.py check --data-dir $DATA_DIR      # providers, token probabilities, cost; no grade is compared with a label
    python scripts/round8_collect.py drive --data-dir $DATA_DIR [--judges qwen] [--cap 40]
    python scripts/round8_collect.py selftest
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import round5_collect as rc5  # noqa: E402
from round7_collect import has_probs, sha256  # noqa: E402

REG_HEADING = "# Round 8 预登记"
MAIN, CTRL, R5 = rc5.MAIN_FILE, rc5.CTRL_FILE, rc5.R5_FILE
RECIPE = "scripts/v21_recipe.py"
SUBTREE, DATASET, PAIRS_NAME, N_PAIRS = "round8", "dbpedia", "pairs_dbpedia.jsonl", 2000
CAP_MAX = 40.0              # approved ceiling (2026-12-28); --cap may lower it, never raise it
RESERVE = 1.5               # USD kept free for chunks of other judges in flight (one process per judge is allowed)
LOGPROBS, RUNS = 5, 2
MIN_LOGPROB_SHARE = 0.99
MAX_COMPLETION = 20         # mean completion tokens in the trial; more means the judge reasons before it answers
DRY_WRAPPER = "L3_a"

QWEN, V4, V41, HY4 = rc5.QWEN, rc5.V4, rc5.V41, "tencent/hy4-flash"
# judge -> (provider passed to the collector or None for the one of config/models.yaml, provider expected in the records)
JUDGES = {V4: ("Cohere", "Cohere"), V41: ("Cohere", "Cohere"), HY4: (None, "Fireworks"), QWEN: (None, "Alibaba")}
TONE = [(f"L{l}_{k}", MAIN) for l in (3, 1, 5, 2, 4) for k in "abc"]   # the neutral level first: a stop before the end leaves whole levels
OTHER = [(f"{c}_{k}", CTRL) for c in ("SL", "SH", "TI") for k in "abc"] + [(f"{c}_{k}", R5) for c in ("NX", "SB", "SX") for k in "abc"]
WRAPPERS = {j: TONE if j == QWEN else TONE + OTHER for j in JUDGES}

# Estimate: 440 prompt tokens per call, the mean of the TREC-COVID records (its abstracts are longer
# than those of DBpedia); USD per million tokens (input, output), completion tokens per call, and the
# prompt tokens relative to the DeepSeek tokenizer (measured for qwen3.7-plus, assumed for hy4-flash).
TOKENS = 440.0
PRICE = {V4: (0.07, 0.14, 7, 1.0), V41: (0.195, 0.66, 7, 1.0), QWEN: (0.40, 1.60, 8, 1.086), HY4: (0.07, 0.281, 8, 1.0)}


def unit_usd(judge: str) -> float:
    pin, pout, ct, tok = PRICE[judge]
    return (TOKENS * tok * pin + ct * pout) / 1e6


def chunks(data_dir: Path, judges=None) -> list:
    pf = data_dir / "inputs" / PAIRS_NAME
    calls = rc5.n_lines(pf) * RUNS
    sel = [j for j in JUDGES if not judges or any(x in j for x in judges)]
    return [{"judge": j, "prompt_id": w[0], "file": w[1], "provider": JUDGES[j][0], "logprobs": LOGPROBS, "subtree": SUBTREE, "pairs": str(pf), "calls": calls, "usd": calls * unit_usd(j)}
            for i in range(len(TONE + OTHER)) for j in sel for w in WRAPPERS[j][i:i + 1]]


def scan(data_dir: Path) -> dict:
    out = {}
    for fp in sorted((data_dir / SUBTREE / "raw").glob("*/*__run*.jsonl")):
        pid = fp.name.split("__run")[0]
        with open(fp, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                a = out.setdefault(r.get("model_id"), {"records": 0, "cost": 0.0, "providers": set(), "with_probs": 0, "parse_ok": 0, "prompt_tokens": 0, "completion_tokens": 0, "by_wrapper": {}, "datasets": set()})
                u = r.get("usage") or {}
                a["records"] += 1
                a["cost"] += float(u.get("cost") or 0.0)
                a["providers"].add(str(r.get("provider")))
                a["with_probs"] += has_probs(r)
                a["parse_ok"] += bool(r.get("parse_ok"))
                a["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
                a["completion_tokens"] += int(u.get("completion_tokens") or 0)
                a["by_wrapper"][pid] = a["by_wrapper"].get(pid, 0) + 1
                a["datasets"].add(str(r.get("dataset")))
    return out


def spent(recs: dict) -> float:
    return float(sum(a["cost"] for a in recs.values()))


def faults(recs: dict, judges=None, need_records: bool = False) -> list:
    out = []
    for judge, (_, want) in JUDGES.items():
        if judges and not any(j in judge for j in judges):
            continue
        a = recs.get(judge)
        if not a:
            if need_records:
                out.append(f"{judge}: no records on disk (run `dry` first)")
            continue
        n = a["records"]
        if a["providers"] != {want}:
            out.append(f"{judge}: providers on disk {sorted(a['providers'])}, registered {want}")
        if a["with_probs"] < MIN_LOGPROB_SHARE * n:
            out.append(f"{judge}: token probabilities in {a['with_probs']} of {n} records")
        if a["completion_tokens"] > MAX_COMPLETION * n:
            out.append(f"{judge}: {a['completion_tokens'] / n:.0f} completion tokens per call")
        if a["cost"] <= 0:
            out.append(f"{judge}: the records carry no cost, so the cap cannot be kept")
        if a["datasets"] != {DATASET}:
            out.append(f"{judge}: collections on disk {sorted(a['datasets'])}")
    return out + [f"{j}: not a judge of this round" for j in recs if j not in JUDGES]


def registered(data_dir: Path, pred: str | None = None) -> str:
    """Empty if the registration is in place, else what is missing."""
    pred = (REPO / "paper" / "PREDICTIONS.md").read_text(encoding="utf-8") if pred is None else pred
    if not rc5.has_heading(pred, REG_HEADING):
        return f"'{REG_HEADING}' is not in paper/PREDICTIONS.md"
    reg = pred[pred.index("\n" + REG_HEADING) if "\n" + REG_HEADING in pred else 0:]
    pf = data_dir / "inputs" / PAIRS_NAME
    if not pf.exists() or rc5.n_lines(pf) != N_PAIRS:
        return f"{pf} is missing or does not hold {N_PAIRS} pairs"
    for name, p in [(f, REPO / f) for f in (MAIN, CTRL, R5, RECIPE)] + [(PAIRS_NAME, pf)]:
        if sha256(p) not in reg:
            return f"the sha256 of {name} ({sha256(p)[:12]}…) is not in the registration"
    return ""


def estimate_left(data_dir: Path, recs: dict, judges=None) -> float:
    """USD for the calls not on disk, at the recorded cost per call where a judge has records."""
    t = 0.0
    for c in chunks(data_dir, judges):
        a = recs.get(c["judge"])
        t += per_call(c["judge"], a) * max(0, c["calls"] - (a["by_wrapper"].get(c["prompt_id"], 0) if a else 0))
    return t


def per_call(judge: str, a: dict | None) -> float:
    """The higher of the estimate and the record once there are few records, the record once there are many."""
    if not a:
        return unit_usd(judge)
    rec = a["cost"] / a["records"]
    return rec if a["records"] >= 1000 else max(rec, unit_usd(judge))


def print_check(recs: dict) -> None:
    for judge, (_, want) in JUDGES.items():
        a = recs.get(judge)
        if not a:
            print(f"  {judge:<30} no records")
            continue
        n = a["records"]
        print(f"  {judge:<30} records {n:>6}  wrappers {len(a['by_wrapper']):>2}/{len(WRAPPERS[judge])}  providers {sorted(a['providers'])} (registered {want})  token probabilities {a['with_probs'] / n:.4f}"
              f"  parse_ok {a['parse_ok'] / n:.4f}  tokens {a['prompt_tokens'] / n:.0f} + {a['completion_tokens'] / n:.1f}  cost {a['cost']:.4f} USD ({a['cost'] / n:.2e} per call, estimate {unit_usd(judge):.2e})")
    print(f"  recorded cost of the round-8 records: {spent(recs):.2f} USD of {CAP_MAX:.2f}")


def cmd_plan(args) -> None:
    data_dir = Path(args.data_dir)
    ch, recs = chunks(data_dir), scan(data_dir)
    print(f"ROUND-8 PLAN  {DATASET}, {rc5.n_lines(data_dir / 'inputs' / PAIRS_NAME)} pairs, {RUNS} runs, log-probabilities top {LOGPROBS} -> {SUBTREE}/")
    for judge, (_, want) in JUDGES.items():
        sel = [c for c in ch if c["judge"] == judge]
        print(f"  {judge:<30} {want:<10} wrappers {len(sel):>3}  calls {sum(c['calls'] for c in sel):>7}  est. {sum(c['usd'] for c in sel):>6.2f} USD")
    print(f"  total calls {sum(c['calls'] for c in ch)}, est. {sum(c['usd'] for c in ch):.2f} USD; cap {CAP_MAX:.2f}, reserve {RESERVE:.2f}")
    print(f"  on disk: {sum(a['records'] for a in recs.values())} records, recorded cost {spent(recs):.2f} USD; left about {estimate_left(data_dir, recs):.2f} USD")
    miss = registered(data_dir)
    print("  registration: " + ("in place" if not miss else f"NOT in place ({miss}); dry and drive will refuse"))


def cmd_check(args) -> None:
    data_dir = Path(args.data_dir)
    recs = scan(data_dir)
    print("ROUND-8 CHECK  (providers, token probabilities, cost; no grade is compared with a label)")
    print_check(recs)
    bad = faults(recs, need_records=True)
    if bad:
        sys.exit("STOP: " + "; ".join(bad) + ". Do not start the collection; report.")
    print("  ok: every judge has records, from its registered provider, with token probabilities")


def run_chunk(c: dict, data_dir: Path, dry_run: bool) -> None:
    r = subprocess.run(rc5.collect_cmd(c, data_dir, dry_run), cwd=REPO)
    if r.returncode != 0:
        sys.exit(f"STOP: src.collect exited with {r.returncode}.")


def cmd_dry(args) -> None:
    data_dir = Path(args.data_dir)
    miss = registered(data_dir)
    if miss:
        sys.exit(f"STOP: {miss}. Round 8 is registered before any call.")
    if spent(scan(data_dir)) + 0.5 > CAP_MAX:
        sys.exit("STOP before the cap.")
    for c in chunks(data_dir):
        if c["prompt_id"] == DRY_WRAPPER:
            print(f"dry-run: {c['judge']} {DRY_WRAPPER}, 5 pairs, 1 run", flush=True)
            run_chunk(c, data_dir, True)
    cmd_check(args)


def cmd_drive(args) -> None:
    if args.cap > CAP_MAX:
        sys.exit(f"ERROR: --cap {args.cap} is above the approved ceiling ({CAP_MAX}).")
    data_dir = Path(args.data_dir)
    miss = registered(data_dir)
    if miss:
        sys.exit(f"STOP: {miss}. Round 8 is registered before any call.")
    js = [j.strip() for j in args.judges.split(",")] if args.judges else None
    ch = chunks(data_dir, js)
    if not ch:
        sys.exit("ERROR: nothing selected.")
    recs = scan(data_dir)
    if spent(recs) + estimate_left(data_dir, recs) + RESERVE > CAP_MAX:
        sys.exit("STOP: the estimate of the whole round does not fit under the ceiling. Report; the scope is not cut here.")
    print(f"ROUND-8 DRIVE  cap {args.cap:.2f} USD (reserve {RESERVE:.2f})  chunks {len(ch)}")
    for i, c in enumerate(ch, 1):
        recs = scan(data_dir)
        bad = faults(recs, js, need_records=True)
        if bad:
            sys.exit("STOP: " + "; ".join(bad) + ". Nothing was sent for this chunk.")
        a = recs[c["judge"]]
        have = a["by_wrapper"].get(c["prompt_id"], 0)
        left, sp = max(0, c["calls"] - have), spent(recs)
        est = left * per_call(c["judge"], a)
        head = f"[{i}/{len(ch)}] {c['judge']} {c['prompt_id']}: {have}/{c['calls']} on disk, spent {sp:.2f}"
        if left == 0:
            print(head + "  complete, skipped")
            continue
        if sp + est + RESERVE > args.cap:
            sys.exit(head + f"\nSTOP before the cap: spent {sp:.2f} + {est:.2f} + reserve {RESERVE:.2f} > {args.cap:.2f} USD. Nothing was sent for this chunk. Report; the scope is not cut here.")
        print(head + f"  collecting {left} (about {est:.2f} USD)", flush=True)
        run_chunk(c, data_dir, False)
    recs = scan(data_dir)
    print_check(recs)
    bad = faults(recs, js)
    if bad:
        sys.exit("STOP: " + "; ".join(bad))
    missing = [(c["judge"], c["prompt_id"]) for c in ch if recs.get(c["judge"], {}).get("by_wrapper", {}).get(c["prompt_id"], 0) < c["calls"]]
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

    ids = {f: [v["prompt_id"] for v in yaml.safe_load(open(REPO / f, encoding="utf-8"))["variants"]] for f in (MAIN, CTRL, R5)}
    check(all(p in ids[f] for p, f in TONE + OTHER) and len({p for p, _ in TONE + OTHER}) == 33 and sorted(p for p, _ in TONE) == sorted(ids[MAIN]), "33 wrappers, all in the files of earlier rounds, the fifteen tone wrappers among them")
    # the collector selects wrappers by substring: each id must select itself only
    check(all([q for q in ids[f] if p in q] == [p] for p, f in OTHER) and all([q for q in ids[MAIN] if p in q] == [p] for p, _ in TONE), "each wrapper id selects exactly one wrapper of its file")
    cfg = yaml.safe_load(open(REPO / "config" / "models.yaml", encoding="utf-8"))
    models = {m["model_id"]: m for m in cfg["models"]}
    check(all([k for k in models if j in k] == [j] and models[j].get("n_runs", cfg["defaults"]["n_runs"]) == RUNS and models[j].get("reasoning_mode") == "disabled" for j in JUDGES),
          "the four judges are in config/models.yaml, two runs, reasoning disabled, each id selecting one model")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "inputs").mkdir()
        pf = d / "inputs" / PAIRS_NAME
        pf.write_text("{}\n" * N_PAIRS)
        ch = chunks(d)
        tot = sum(c["usd"] for c in ch)
        check(len(ch) == 114 and sum(c["calls"] for c in ch) == 456000 and [c["prompt_id"] for c in ch[:4]] == ["L3_a"] * 4, "plan: 456,000 calls, the neutral level of every judge first")
        check(tot + RESERVE < CAP_MAX, f"the estimate at TREC-COVID's length ({tot:.2f} USD) and the reserve fit under {CAP_MAX:.0f} USD")
        cmds = {(c["judge"], c["prompt_id"]): rc5.collect_cmd(c, d, False) for c in ch}
        arg = lambda x, k: x[x.index(k) + 1] if k in x else None
        check(arg(cmds[(V4, "SL_a")], "--prompts-file") == CTRL and arg(cmds[(HY4, "SX_c")], "--prompts-file") == R5 and "--prompts-file" not in cmds[(V41, "L1_a")]
              and arg(cmds[(V4, "L1_a")], "--provider") == "Cohere" and "--provider" not in cmds[(HY4, "L1_a")] and arg(cmds[(QWEN, "L5_c")], "--data-dir") == str(d / SUBTREE)
              and all(arg(x, "--logprobs") == "5" for x in cmds.values()), "commands: wrapper files, providers, log-probabilities, the round8 subtree")
        lp = [{"token": "2", "logprob": -0.1, "top": [["2", -0.1], ["1", -2.4]]}]
        rec = lambda j, prov, glp=lp, ds=DATASET, cost=1e-4, ct=7: json.dumps({"model_id": j, "dataset": ds, "provider": prov, "parse_ok": True, "grade_logprobs": glp, "usage": {"cost": cost, "prompt_tokens": 300, "completion_tokens": ct}})
        raw = d / SUBTREE / "raw"

        def put(j, text, name="L3_a"):
            (raw / rc5.slug(j)).mkdir(parents=True, exist_ok=True)
            (raw / rc5.slug(j) / f"{name}__run1.jsonl").write_text(text)

        for j, (_, want) in JUDGES.items():
            put(j, "\n".join([rec(j, want)] * 5) + "\n{torn")
        recs = scan(d)
        check(not faults(recs, need_records=True) and abs(spent(recs) - 0.002) < 1e-12, "trial records pass; the cost is that of the records; a torn last line is skipped")
        check(per_call(V4, recs[V4]) == max(1e-4, unit_usd(V4)) and abs(estimate_left(d, recs) - sum(max(1e-4, unit_usd(c["judge"])) * (c["calls"] - 5 * (c["prompt_id"] == "L3_a")) for c in ch)) < 1e-6,
              "what is left is priced at the higher of record and estimate while the records are few")
        put(HY4, "\n".join([rec(HY4, "Fireworks", ct=400)] * 5))
        put(QWEN, "\n".join([rec(QWEN, "Alibaba", None)] * 5))
        put(V4, "\n".join([rec(V4, "Baidu", cost=0)] * 5))
        bad = " ".join(faults(scan(d)))
        check("400 completion tokens" in bad and f"{QWEN}: token probabilities in 0 of 5" in bad and "Baidu" in bad and "no cost" in bad and V41 not in bad, "a reasoning judge, missing token probabilities, another provider and missing cost are faults")
        check("no records" in " ".join(faults({}, need_records=True)), "a judge without trial records is refused by drive")
        shas = "\n".join([sha256(REPO / f) for f in (MAIN, CTRL, R5, RECIPE)] + [sha256(pf)])
        check(registered(d, f"x\n{REG_HEADING} — y\n{shas}\n") == "" and REG_HEADING in registered(d, f'as in "{REG_HEADING}"\n{shas}') and MAIN in registered(d, f"{shas}\n{REG_HEADING}\n")
              and PAIRS_NAME in registered(d, f"x\n{REG_HEADING}\n" + shas.rsplit("\n", 1)[0]), "the gate: the heading on a line of its own and the five hashes after it")

        def refuses(**kw):
            try:
                cmd_drive(argparse.Namespace(**{"data_dir": str(d), "cap": CAP_MAX, "judges": None, **kw}))
                return ""
            except SystemExit as e:
                return str(e)

        check("approved ceiling" in refuses(cap=40.01), "drive refuses a cap above the approved 40 USD")
        keep = registered
        globals()["registered"] = lambda *_: ""
        try:
            for j, (_, want) in JUDGES.items():
                put(j, "\n".join([rec(j, want, cost=3e-6)] * 5))
            check("STOP before the cap" in refuses(cap=1.6), "drive stops before the cap is crossed and sends nothing for that chunk")
            put(V41, "\n".join([rec(V41, "Cohere", cost=4e-4)] * 5))
            check("whole round does not fit" in refuses(), "drive refuses the round when the recorded price would break the ceiling")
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
            sp.add_argument("--cap", type=float, default=CAP_MAX, help="USD; the run stops before it is crossed (default and ceiling: the approved 40)")
            sp.add_argument("--judges", default=None, help="comma-separated substrings of model ids (one process per judge may run side by side)")
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "selftest":
        return selftest()
    os.chdir(REPO)
    {"plan": cmd_plan, "dry": cmd_dry, "check": cmd_check, "drive": cmd_drive}[args.cmd](args)


if __name__ == "__main__":
    main()
