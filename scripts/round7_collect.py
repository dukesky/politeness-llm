"""Round 7: plan and drive the supplementary collection on TREC-COVID.

Three judges that return token log-probabilities, as in round 5, on the frozen TREC-COVID pairs
of round 3, with the fifteen tone wrappers of config/prompts.yaml and the log-probabilities of
the grade token:

    qwen/qwen3.7-plus              at its provider of config/models.yaml (Alibaba)
    deepseek/deepseek-v4-flash     at Cohere (as block B2 of round 5)
    deepseek/deepseek-v4.1-flash   at Cohere (as block B2 of round 5)

2,000 pairs x 15 wrappers x 2 runs x 3 judges = 180,000 calls.  No wrapper is new, the rubric and
the experiment key are unchanged, config/ is not touched.  Records go to $DATA_DIR/round7 (a new
subtree: the round-3 records of this collection in the main table are not touched, and no judge
has records from two providers in one subtree).

Nothing is sent unless paper/PREDICTIONS.md carries the registration (its heading, the sha256 of
config/prompts.yaml and the sha256 of the pair file, which must also be the sha256 of the file on
disk).  The recorded cost (usage.cost of the records on disk) plus the next chunk plus a reserve
stays under the cap; the cap can be lowered, never raised.

    python scripts/round7_collect.py plan  --data-dir $DATA_DIR
    python scripts/round7_collect.py dry   --data-dir $DATA_DIR      # 5 calls per judge, then `check`
    python scripts/round7_collect.py check --data-dir $DATA_DIR      # providers, token probabilities, cost; no grade is compared with a label
    python scripts/round7_collect.py drive --data-dir $DATA_DIR [--judges qwen] [--cap 25]
    python scripts/round7_collect.py selftest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import round5_collect as rc5  # noqa: E402

REG_HEADING = "# Round 7 预登记"
MAIN_FILE = rc5.MAIN_FILE
SUBTREE = "round7"
DATASET = "treccovid"
PAIRS_NAME = "pairs_treccovid.jsonl"
PAIRS_SHA = "cd8af97807419420450d9e8313aa06a2f417387c72b1edb0dac6fa9c36826a56"   # as registered in round 3
CAP_MAX = 25.0              # approved ceiling (2026-12-23); --cap may lower it, never raise it
RESERVE = 1.5               # USD kept free for chunks of other judges in flight (one process per judge is allowed)
LOGPROBS = 5
RUNS = 2
MIN_LOGPROB_SHARE = 0.99
DRY_WRAPPER = "L3_a"

QWEN, V4, V41 = rc5.QWEN, rc5.V4, rc5.V41
# judge -> (provider passed to the collector or None for the one of config/models.yaml, provider expected in the records)
JUDGES = {QWEN: (None, "Alibaba"), V4: ("Cohere", "Cohere"), V41: ("Cohere", "Cohere")}
ORDER = [f"L{l}_{k}" for l in (3, 1, 5, 2, 4) for k in "abc"]          # the neutral level first: a stop before the end leaves whole levels

# Cost per call.  Prompt tokens per level: the round-3 records of this pair file (DeepSeek judges,
# main table); the tokenizer of qwen3.7-plus gave 1.086 times as many on DL21 in round 5.
# Prices in USD per million tokens (input, output) and completion tokens per call: Cohere as
# recorded in round 5; qwen3.7-plus at its list price of config/models.yaml (its recorded cost in
# round 5 was about one tenth lower).
PROMPT_TOKENS = {1: 435.0, 2: 427.0, 3: 440.6, 4: 440.6, 5: 475.0}
PRICE = {V4: (0.07, 0.14, 7, 1.0), V41: (0.195, 0.66, 7, 1.0), QWEN: (0.40, 1.60, 8, 1.086)}


def unit_usd(judge: str, pid: str) -> float:
    pin, pout, ct, tok = PRICE[judge]
    return (PROMPT_TOKENS[int(pid[1])] * tok * pin + ct * pout) / 1e6


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def chunks(data_dir: Path, judges=None) -> list:
    pf = data_dir / "inputs" / PAIRS_NAME
    calls = rc5.n_lines(pf) * RUNS
    out = []
    for pid in ORDER:
        for judge, (provider, _) in JUDGES.items():
            if judges and not any(j in judge for j in judges):
                continue
            out.append({"block": "T", "judge": judge, "dataset": DATASET, "prompt_id": pid, "file": MAIN_FILE, "provider": provider, "logprobs": LOGPROBS,
                        "subtree": SUBTREE, "pairs": str(pf), "calls": calls, "usd": calls * unit_usd(judge, pid)})
    return out


def has_probs(r: dict) -> bool:
    """The record carries the log-probabilities of its grade token with at least one alternative grade."""
    glp = r.get("grade_logprobs")
    if not glp:
        return False
    return sum(str(t).strip() in ("0", "1", "2", "3") for t, _ in (glp[-1].get("top") or [])) >= 2


def scan(data_dir: Path) -> dict:
    """judge -> {records, cost, providers, with_probs, parse_ok, prompt_tokens, by_wrapper: {prompt_id: records}, datasets}."""
    out = {}
    root = data_dir / SUBTREE / "raw"
    for fp in sorted(root.glob("*/*__run*.jsonl")) if root.exists() else []:
        pid = fp.name.split("__run")[0]
        with open(fp, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                a = out.setdefault(r.get("model_id"), {"records": 0, "cost": 0.0, "providers": set(), "with_probs": 0, "parse_ok": 0, "prompt_tokens": 0, "by_wrapper": {}, "datasets": set()})
                u = r.get("usage") or {}
                a["records"] += 1
                a["cost"] += float(u.get("cost") or 0.0)
                a["providers"].add(str(r.get("provider")))
                a["with_probs"] += has_probs(r)
                a["parse_ok"] += bool(r.get("parse_ok"))
                a["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
                a["by_wrapper"][pid] = a["by_wrapper"].get(pid, 0) + 1
                a["datasets"].add(str(r.get("dataset")))
    return out


def spent(recs: dict) -> float:
    return float(sum(a["cost"] for a in recs.values()))


def faults(recs: dict, judges=None, need_records: bool = False) -> list:
    """What is wrong with the records on disk: a provider that is not the registered one, records
    without token probabilities, a collection other than TREC-COVID."""
    out = []
    for judge, (_, want) in JUDGES.items():
        if judges and not any(j in judge for j in judges):
            continue
        a = recs.get(judge)
        if not a:
            if need_records:
                out.append(f"{judge}: no records on disk (run `dry` first)")
            continue
        if a["providers"] != {want}:
            out.append(f"{judge}: providers on disk {sorted(a['providers'])}, registered {want}")
        if a["with_probs"] < MIN_LOGPROB_SHARE * a["records"]:
            out.append(f"{judge}: token probabilities in {a['with_probs']} of {a['records']} records")
        if a["datasets"] != {DATASET}:
            out.append(f"{judge}: collections on disk {sorted(a['datasets'])}")
    out += [f"{j}: not a judge of this round" for j in recs if j not in JUDGES]
    return out


def registered(data_dir: Path | None = None, pred: str | None = None) -> str:
    """Empty if the registration is in place, else what is missing."""
    pred = (REPO / "paper" / "PREDICTIONS.md").read_text(encoding="utf-8") if pred is None else pred
    if not rc5.has_heading(pred, REG_HEADING):
        return f"'{REG_HEADING}' is not in paper/PREDICTIONS.md"
    sha = sha256(REPO / MAIN_FILE)
    if sha not in pred[pred.index(REG_HEADING):]:
        return f"the sha256 of {MAIN_FILE} ({sha[:12]}…) is not in the registration"
    if PAIRS_SHA not in pred[pred.index(REG_HEADING):]:
        return f"the sha256 of {PAIRS_NAME} is not in the registration"
    if data_dir is not None:
        pf = data_dir / "inputs" / PAIRS_NAME
        if not pf.exists() or sha256(pf) != PAIRS_SHA:
            return f"{pf} is missing or is not the registered file ({PAIRS_SHA[:12]}…)"
    return ""


def print_check(recs: dict) -> None:
    for judge, (_, want) in JUDGES.items():
        a = recs.get(judge)
        if not a:
            print(f"  {judge:<30} no records")
            continue
        n = a["records"]
        print(f"  {judge:<30} records {n:>6}  wrappers {len(a['by_wrapper']):>2}  providers {sorted(a['providers'])} (registered {want})  token probabilities {a['with_probs'] / n:.4f}"
              f"  parse_ok {a['parse_ok'] / n:.4f}  prompt tokens {a['prompt_tokens'] / n:.0f}  cost {a['cost']:.4f} USD ({a['cost'] / n:.2e} per call)")
    print(f"  recorded cost of the round-7 records: {spent(recs):.2f} USD of {CAP_MAX:.2f}")


def cmd_plan(args) -> None:
    data_dir = Path(args.data_dir)
    ch = chunks(data_dir)
    print(f"ROUND-7 PLAN  TREC-COVID, {rc5.n_lines(data_dir / 'inputs' / PAIRS_NAME)} pairs, {len(ORDER)} wrappers of {MAIN_FILE}, {RUNS} runs, log-probabilities top {LOGPROBS} -> {SUBTREE}/")
    print(f"  {'judge':<30} {'provider':<10} {'wrappers':>8} {'calls':>8} {'est. USD':>9}")
    for judge, (_, want) in JUDGES.items():
        sel = [c for c in ch if c["judge"] == judge]
        print(f"  {judge:<30} {want:<10} {len(sel):>8} {sum(c['calls'] for c in sel):>8} {sum(c['usd'] for c in sel):>9.2f}")
    tot = sum(c["usd"] for c in ch)
    print(f"  {'total':<30} {'':<10} {len(ch):>8} {sum(c['calls'] for c in ch):>8} {tot:>9.2f}   cap {CAP_MAX:.2f}, reserve {RESERVE:.2f}")
    if tot + RESERVE > CAP_MAX:
        print("  THE ESTIMATE DOES NOT FIT UNDER THE CAP: stop and report; the scope is not cut here.")
    recs = scan(data_dir)
    print(f"  on disk: {sum(a['records'] for a in recs.values())} records, recorded cost {spent(recs):.2f} USD")
    miss = registered(data_dir)
    print("  registration: " + ("in place" if not miss else f"NOT in place ({miss}); dry and drive will refuse"))


def cmd_check(args) -> None:
    recs = scan(Path(args.data_dir))
    print("ROUND-7 CHECK  (providers, token probabilities, cost; no grade is compared with a label)")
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
        sys.exit(f"STOP: {miss}. Round 7 is registered before any call.")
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
        sys.exit(f"STOP: {miss}. Round 7 is registered before any call.")
    js = [j.strip() for j in args.judges.split(",")] if args.judges else None
    ch = chunks(data_dir, js)
    if not ch:
        sys.exit("ERROR: nothing selected.")
    if sum(c["usd"] for c in chunks(data_dir)) + RESERVE > CAP_MAX:
        sys.exit("STOP: the estimate of the whole round does not fit under the ceiling. Report; the scope is not cut here.")
    print(f"ROUND-7 DRIVE  cap {args.cap:.2f} USD (reserve {RESERVE:.2f})  chunks {len(ch)}")
    for i, c in enumerate(ch, 1):
        recs = scan(data_dir)
        bad = faults(recs, js, need_records=True)
        if bad:
            sys.exit("STOP: " + "; ".join(bad) + ". Nothing was sent for this chunk.")
        have = recs.get(c["judge"], {}).get("by_wrapper", {}).get(c["prompt_id"], 0)
        left = max(0, c["calls"] - have)
        est = c["usd"] * left / c["calls"]
        sp = spent(recs)
        head = f"[{i}/{len(ch)}] {c['judge']} {c['prompt_id']}: {have}/{c['calls']} on disk, spent {sp:.2f}"
        if left == 0:
            print(head + "  complete, skipped")
            continue
        if sp + est + RESERVE > args.cap:
            print(head + f"  next chunk about {est:.2f}")
            sys.exit(f"STOP before the cap: spent {sp:.2f} + {est:.2f} + reserve {RESERVE:.2f} > {args.cap:.2f} USD. Nothing was sent for this chunk. Report; the scope is not cut here.")
        print(head + f"  collecting {left} (about {est:.2f} USD)", flush=True)
        run_chunk(c, data_dir, False)
    recs = scan(data_dir)
    print_check(recs)
    bad = faults(recs, js)
    if bad:
        sys.exit("STOP: " + "; ".join(bad))
    missing = [(c["judge"], c["prompt_id"]) for c in ch if recs.get(c["judge"], {}).get("by_wrapper", {}).get(c["prompt_id"], 0) < c["calls"]]
    if missing:
        print(f"{len(missing)} chunk(s) incomplete (run the same command again):")
        for m in missing[:20]:
            print("   ", *m)
    else:
        print("all selected chunks complete")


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

    main_p = yaml.safe_load(open(REPO / MAIN_FILE, encoding="utf-8"))
    ids = [v["prompt_id"] for v in main_p["variants"]]
    check(sorted(ORDER) == sorted(ids) and len(ORDER) == 15 and ORDER[:3] == ["L3_a", "L3_b", "L3_c"], "the fifteen wrappers of config/prompts.yaml, none new, the neutral level first")
    models = {m["model_id"]: m for m in yaml.safe_load(open(REPO / "config" / "models.yaml", encoding="utf-8"))["models"]}
    cfg = yaml.safe_load(open(REPO / "config" / "models.yaml", encoding="utf-8"))["defaults"]
    check(all(j in models and models[j].get("n_runs", cfg["n_runs"]) == RUNS for j in JUDGES) and models[QWEN]["provider_order"] == ["Alibaba"],
          "the three judges are in config/models.yaml with two runs; qwen3.7-plus is pinned to Alibaba there")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "inputs").mkdir()
        (d / "inputs" / PAIRS_NAME).write_text("\n".join("{}" for _ in range(2000)) + "\n")
        ch = chunks(d)
        tot = sum(c["usd"] for c in ch)
        check(len(ch) == 45 and sum(c["calls"] for c in ch) == 180000 and all(c["calls"] == 4000 for c in ch), "plan: 3 judges x 15 wrappers x 2,000 pairs x 2 runs = 180,000 calls")
        check(tot + RESERVE < CAP_MAX and 15 < tot < 22, f"the estimate ({tot:.2f} USD) and the reserve fit under the ceiling of {CAP_MAX:.0f} USD")
        arg = lambda cmd, k: cmd[cmd.index(k) + 1] if k in cmd else None
        cmds = {c["judge"]: rc5.collect_cmd(c, d, True) for c in ch if c["prompt_id"] == DRY_WRAPPER}
        check(arg(cmds[V4], "--provider") == arg(cmds[V41], "--provider") == "Cohere" and "--provider" not in cmds[QWEN]
              and all(arg(x, "--logprobs") == "5" and arg(x, "--data-dir") == str(d / SUBTREE) and "--prompts-file" not in x and arg(x, "--prompts") == DRY_WRAPPER
                      and arg(x, "--pairs").endswith(PAIRS_NAME) and x[-1] == "--dry-run" for x in cmds.values()),
              "commands: Cohere for the two DeepSeek judges, the provider of config/models.yaml for qwen3.7-plus, log-probabilities, the round7 subtree, the main wrapper file")
        check([c["judge"] for c in chunks(d, ["qwen"])] == [QWEN] * 15, "--judges selects by substring")
        lp = [{"token": "2", "logprob": -0.1, "top": [["2", -0.1], ["1", -2.4], [" ", -9.0]]}]
        rec = lambda j, prov, glp=lp, ds=DATASET: json.dumps({"model_id": j, "dataset": ds, "provider": prov, "parse_ok": True, "grade_logprobs": glp, "usage": {"cost": 0.001, "prompt_tokens": 440}})
        raw = d / SUBTREE / "raw"
        for j, (_, want) in JUDGES.items():
            (raw / rc5.slug(j)).mkdir(parents=True)
            (raw / rc5.slug(j) / "L3_a__run1.jsonl").write_text("\n".join(rec(j, want) for _ in range(5)) + "\n{torn")
        recs = scan(d)
        check(not faults(recs, need_records=True) and abs(spent(recs) - 0.015) < 1e-12 and recs[V4]["by_wrapper"] == {"L3_a": 5} and recs[QWEN]["with_probs"] == 5,
              "records of a dry-run pass the check; cost is the usage.cost of the records; a torn last line is skipped")
        (raw / rc5.slug(V4) / "L1_a__run1.jsonl").write_text(rec(V4, "Baidu") + "\n")
        (raw / rc5.slug(QWEN) / "L1_a__run1.jsonl").write_text("\n".join(rec(QWEN, "Alibaba", None) for _ in range(3)) + "\n")
        bad = " ".join(faults(scan(d)))
        check("Baidu" in bad and "token probabilities in 5 of 8" in bad and V41 not in bad, "a record from another provider and records without token probabilities are faults")
        (raw / rc5.slug(V4) / "L1_a__run1.jsonl").unlink()
        (raw / rc5.slug(QWEN) / "L1_a__run1.jsonl").unlink()
        check("no records" in " ".join(faults({}, need_records=True)) and not faults({}) and not has_probs({"grade_logprobs": [{"token": "2", "top": [["2", -0.1]]}]}),
              "a judge without dry-run records is refused by drive; a grade token without an alternative grade does not count as token probabilities")

        def refuses(fn, **kw):
            a = argparse.Namespace(**{"data_dir": str(d), "cap": CAP_MAX, "judges": None, **kw})
            try:
                fn(a)
                return ""
            except SystemExit as e:
                return str(e)

        sha_main = sha256(REPO / MAIN_FILE)
        full = f"{REG_HEADING} — x\n{sha_main}\n{PAIRS_SHA}\n"
        check(registered(None, full) == "" and REG_HEADING in registered(None, f'as said under "{REG_HEADING}"\n{sha_main} {PAIRS_SHA}\n')
              and "prompts.yaml" in registered(None, f"{sha_main}\n{REG_HEADING}\n{PAIRS_SHA}\n") and PAIRS_NAME in registered(None, f"{REG_HEADING}\n{sha_main}\n")
              and "not the registered file" in registered(d, full),
              "the gate: the heading on a line of its own, the two hashes after it, and the pair file on disk being the registered one")
        keep = globals()["registered"]
        globals()["registered"] = lambda data_dir=None, pred=None: ""
        try:
            check("approved ceiling" in refuses(cmd_drive, cap=25.01), "drive refuses a cap above the approved 25 USD")
            (raw / rc5.slug(V41) / "L3_a__run1.jsonl").write_text("\n".join(json.dumps({"model_id": V41, "dataset": DATASET, "provider": "Cohere", "parse_ok": True, "grade_logprobs": lp,
                                                                                    "usage": {"cost": 4.6}}) for _ in range(5)) + "\n")
            msg = refuses(cmd_drive)
            check("STOP before the cap" in msg and "scope is not cut" in msg, "drive stops before the cap is crossed and sends nothing for that chunk")
        finally:
            globals()["registered"] = keep
    miss = registered()
    check(isinstance(miss, str), f"registration gate reads paper/PREDICTIONS.md (now: {'in place' if not miss else 'not in place'})")
    print(f"selftest: {n_ok} checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "dry", "check", "drive"):
        sp = sub.add_parser(name)
        sp.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
        if name == "drive":
            sp.add_argument("--cap", type=float, default=CAP_MAX, help="USD; the run stops before it is crossed (default and ceiling: the approved 25)")
            sp.add_argument("--judges", default=None, help="comma-separated substrings of model ids (one process per judge may run side by side)")
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "selftest":
        selftest()
        return
    os.chdir(REPO)
    {"plan": cmd_plan, "dry": cmd_dry, "check": cmd_check, "drive": cmd_drive}[args.cmd](args)


if __name__ == "__main__":
    main()
