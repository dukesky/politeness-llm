#!/usr/bin/env python3
"""Round 10: plan and drive the collection.  One neutral wrapper (L3_a), one run, four judges with token
probabilities, on the pairs of scripts/round10_pairs.py (three rounds of TREC-COVID, without the pairs graded before) and on the 325 DL21
pairs that only the ranked lists of the thirteen systems bring (pairs_dl21_runs_topup.jsonl).  Records go
to $DATA_DIR/round10.  Judges, providers and registered prices are those of scripts/round9_collect.py.

Nothing is sent unless paper/PREDICTIONS.md carries the registration: its heading and, after it, the
sha256 of the frozen files.  The recorded cost plus the next chunk plus a reserve stays under the cap.

    python scripts/round10_collect.py plan  --data-dir $DATA_DIR
    python scripts/round10_collect.py dry   --data-dir $DATA_DIR      # 5 calls per judge, then `check`
    python scripts/round10_collect.py check --data-dir $DATA_DIR      # providers, probabilities, prices; no grade is compared with a label
    python scripts/round10_collect.py drive --data-dir $DATA_DIR [--judges glm] [--cap 20]
    python scripts/round10_collect.py selftest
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
import round9_collect as rc  # noqa: E402
import round10_pairs as rp  # noqa: E402

rc5, sha256 = rc.rc5, rc.sha256
REG_HEADING, SUBTREE = "# Round 10 预登记", "round10"
CAP_MAX, RESERVE = 20.0, 1.5          # approved ceiling (2026-12-29); --cap may lower it, never raise it
JUDGES, WRAPPER, LOGPROBS = (rc.QWEN, rc.V4, rc.V41, rc.GLM), rc.NEUTRAL, rc.LOGPROBS
FILES = {rp.TOPUP: ("dl21", 325, 215), rp.ASK_NAME: (rp.DATASET, 7503, 440)}          # pair file -> (collection, pairs, prompt tokens)
FROZEN = (rc.MAIN, "config/models.yaml", "src/collect.py", *(f"scripts/{x}.py" for x in ("round10_pairs", "round10_collect", "round10_analysis", "round9_pairs", "round9_collect", "round9_analysis", "round8_analysis", "round7_analysis", "v21_recipe")))
FROZEN_INPUTS = (*rp.DL21_FILES, rp.PAIRS_NAME, rp.ASK_NAME, rp.RUNS_NAME)
unit_usd = lambda j, tokens: rc.usd(j, tokens * rc.PRICE[j][3], rc.PRICE[j][2])


def own_token(r: dict) -> bool:
    """The alternatives recorded for the grade token are its own: they hold the grade that was answered."""
    g = (r.get("grade_logprobs") or [None])[-1]
    return bool(g) and str(g.get("token", "")).strip() == str(r.get("score")) and str(r.get("score")) in {str(t).strip() for t, _ in g.get("top") or []}


def chunks(data_dir: Path, judges=None) -> list:
    return [{"judge": j, "dataset": ds, "prompt_id": WRAPPER, "file": rc.MAIN, "provider": rc.JUDGES[j][0], "logprobs": LOGPROBS, "subtree": SUBTREE,
             "pairs": str(data_dir / "inputs" / name), "calls": n, "unit": unit_usd(j, tok)}
            for name, (ds, n, tok) in FILES.items() for j in JUDGES if not judges or any(x in j for x in judges)]


def scan(data_dir: Path) -> dict:
    out = {}
    for fp in sorted((data_dir / SUBTREE / "raw").glob("*/*__run*.jsonl")):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                a = out.setdefault(str(r.get("model_id")), {"records": 0, "cost": 0.0, "listed": 0.0, "providers": set(), "answered": 0, "with_probs": 0, "own": 0, "completion": 0, "reasoning": 0, "by": {}})
                u = r.get("usage") or {}
                pt, ct = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
                a["records"] += 1
                a["cost"] += float(u.get("cost") or 0.0)
                a["listed"] += rc.usd(r["model_id"], pt, ct) if r.get("model_id") in rc.PRICE else 0.0
                a["providers"].add(str(r.get("provider")))
                a["answered"] += bool(r.get("parse_ok"))
                a["with_probs"] += rc.has_probs(r)
                a["own"] += bool(r.get("parse_ok")) and own_token(r)
                a["completion"] += ct
                a["reasoning"] += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                k = (str(r.get("dataset")), str(r.get("prompt_id")), int(r.get("run") or 0))
                a["by"][k] = a["by"].get(k, 0) + 1
    return out


spent = lambda recs: float(sum(a["cost"] for a in recs.values()))
have = lambda recs, c: recs.get(c["judge"], {"by": {}})["by"].get((c["dataset"], WRAPPER, 1), 0)


def faults(recs: dict, judges=None, need_records: bool = False) -> list:
    out, plan = [], {(ds, WRAPPER, 1) for ds, _, _ in FILES.values()}
    for j in JUDGES:
        if judges and not any(x in j for x in judges):
            continue
        a, want = recs.get(j), rc.JUDGES[j][1]
        if not a:
            if need_records:
                out.append(f"{j}: no records on disk (run `dry` first)")
            continue
        n = a["records"]
        if a["providers"] != {want}:
            out.append(f"{j}: providers on disk {sorted(a['providers'])}, registered {want}")
        if a["with_probs"] < rc.MIN_SHARE * a["answered"]:
            out.append(f"{j}: token probabilities in {a['with_probs']} of {a['answered']} graded answers")
        if a["own"] < rc.MIN_SHARE * a["answered"]:
            out.append(f"{j}: the grade is among its own alternatives in {a['own']} of {a['answered']} graded answers")
        if a["answered"] < rc.MIN_ANSWERED * n:
            out.append(f"{j}: a grade in {a['answered']} of {n} answers")
        if a["completion"] > rc.MAX_COMPLETION * n or a["reasoning"] > 0:
            out.append(f"{j}: {a['completion'] / n:.0f} completion tokens per call, {a['reasoning']} reasoning tokens")
        if a["cost"] <= 0:
            out.append(f"{j}: the records carry no cost, so the cap cannot be kept")
        elif a["cost"] > rc.MAX_PRICE * a["listed"]:
            out.append(f"{j}: charged {a['cost'] / a['listed']:.2f} times the registered prices")
        if set(a["by"]) - plan:
            out.append(f"{j}: records outside the plan {sorted(set(a['by']) - plan)[:3]}")
    return out + [f"{j}: not in the plan" for j in recs if j not in JUDGES]


def registered(data_dir: Path, pred: str | None = None) -> str:
    """Empty if the registration is in place, else what is missing."""
    pred = (REPO / "paper" / "PREDICTIONS.md").read_text(encoding="utf-8") if pred is None else pred
    if not rc5.has_heading(pred, REG_HEADING):
        return f"'{REG_HEADING}' is not in paper/PREDICTIONS.md"
    reg = pred[pred.index("\n" + REG_HEADING) if "\n" + REG_HEADING in pred else 0:]
    for name, p in [(f, REPO / f) for f in FROZEN] + [(f, data_dir / "inputs" / f) for f in FROZEN_INPUTS]:
        if not p.exists():
            return f"{p} is missing"
        if sha256(p) not in reg:
            return f"the sha256 of {name} ({sha256(p)[:12]}…) is not in the registration"
    for name, (_, n, _) in FILES.items():
        if rc5.n_lines(data_dir / "inputs" / name) != n:
            return f"{name} does not hold {n} pairs"
    return ""


def left_usd(c: dict, recs: dict) -> float:
    """What is left of a chunk, scaled by the recorded over the registered price; never scaled down."""
    a = recs.get(c["judge"])
    f = max(1.0, a["cost"] / a["listed"]) if a and a["listed"] else 1.0
    return max(0, c["calls"] - have(recs, c)) * c["unit"] * f


def print_check(recs: dict) -> None:
    for j in JUDGES:
        a = recs.get(j)
        if not a:
            print(f"  {j:<30} no records")
            continue
        n = a["records"]
        print(f"  {j:<30} records {n:>6}  providers {sorted(a['providers'])} (registered {rc.JUDGES[j][1]})  a grade in {a['answered'] / n:.4f}  token probabilities {a['with_probs'] / n:.4f}  grade among its own alternatives {a['own'] / n:.4f}"
              f"  completion tokens {a['completion'] / n:.1f} (reasoning {a['reasoning']})  cost {a['cost']:.4f} USD ({a['cost'] / max(a['listed'], 1e-12):.2f} of the registered prices)")
    print(f"  recorded cost of the round-10 records: {spent(recs):.2f} USD of {CAP_MAX:.2f}")


def cmd_plan(args) -> None:
    data_dir = Path(args.data_dir)
    ch, recs = chunks(data_dir), scan(data_dir)
    for c in ch:
        print(f"  {c['judge']:<30} {rc.JUDGES[c['judge']][1]:<9} {c['dataset']:<13} {WRAPPER}  calls {c['calls']:>5}  est. {c['calls'] * c['unit']:.2f} USD  on disk {have(recs, c)}")
    print(f"  total calls {sum(c['calls'] for c in ch)}, est. {sum(c['calls'] * c['unit'] for c in ch):.2f} USD; cap {CAP_MAX:.2f}, reserve {RESERVE:.2f}; recorded {spent(recs):.2f}")
    miss = registered(data_dir)
    print("  registration: " + ("in place" if not miss else f"NOT in place ({miss}); dry and drive will refuse"))


def cmd_check(args) -> None:
    recs = scan(Path(args.data_dir))
    print("ROUND-10 CHECK  (providers, token probabilities, prices; no grade is compared with a label)")
    print_check(recs)
    bad = faults(recs, need_records=True)
    if bad:
        sys.exit("STOP: " + "; ".join(bad) + ". Do not start the collection; report.")
    print("  ok")


def run_chunk(c: dict, data_dir: Path, dry_run: bool) -> None:
    r = subprocess.run(rc5.collect_cmd(c, data_dir, dry_run) + ["--runs", "1"], cwd=REPO)
    if r.returncode != 0:
        sys.exit(f"STOP: src.collect exited with {r.returncode}.")


def gate(data_dir: Path) -> dict:
    miss = registered(data_dir)
    if miss:
        sys.exit(f"STOP: {miss}. Round 10 is registered before any call.")
    recs = scan(data_dir)
    if spent(recs) + sum(left_usd(c, recs) for c in chunks(data_dir)) + RESERVE > CAP_MAX:
        sys.exit("STOP: the estimate of the whole round does not fit under the ceiling. Report; the scope is not cut here.")
    return recs


def cmd_dry(args) -> None:
    data_dir = Path(args.data_dir)
    gate(data_dir)
    for c in chunks(data_dir)[:len(JUDGES)]:
        print(f"dry-run: {c['judge']} {c['dataset']} {WRAPPER}, 5 pairs", flush=True)
        run_chunk(c, data_dir, True)
    cmd_check(args)


def cmd_drive(args) -> None:
    if args.cap > CAP_MAX:
        sys.exit(f"ERROR: --cap {args.cap} is above the approved ceiling ({CAP_MAX}).")
    data_dir, js = Path(args.data_dir), [x.strip() for x in args.judges.split(",")] if args.judges else None
    gate(data_dir)
    ch = chunks(data_dir, js)
    if not ch:
        sys.exit("ERROR: nothing selected.")
    for i, c in enumerate(ch, 1):
        recs = scan(data_dir)
        bad = faults(recs, js, need_records=True)
        if bad:
            sys.exit("STOP: " + "; ".join(bad) + ". Nothing was sent for this chunk.")
        head, est = f"[{i}/{len(ch)}] {c['judge']} {c['dataset']}: {have(recs, c)}/{c['calls']} on disk, spent {spent(recs):.2f}", left_usd(c, recs)
        if have(recs, c) >= c["calls"]:
            print(head + "  complete, skipped")
            continue
        if spent(recs) + est + RESERVE > args.cap:
            sys.exit(head + f"\nSTOP before the cap: {est:.2f} + reserve {RESERVE:.2f} would pass {args.cap:.2f} USD. Nothing was sent for this chunk. Report.")
        print(head + f"  collecting (about {est:.2f} USD)", flush=True)
        run_chunk(c, data_dir, False)
    recs = scan(data_dir)
    print_check(recs)
    bad = faults(recs, js)
    if bad:
        sys.exit("STOP: " + "; ".join(bad))
    missing = [(c["judge"], c["dataset"]) for c in ch if have(recs, c) < c["calls"]]
    print(f"incomplete (run the same command again): {missing}" if missing else "all selected chunks complete")


def selftest() -> None:
    import tempfile
    n_ok = 0

    def check(cond, label):
        nonlocal n_ok
        if not cond:
            sys.exit(f"SELFTEST FAILED: {label}")
        n_ok += 1
        print(f"  ok  {label}")

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "inputs").mkdir()
        for name in FROZEN_INPUTS:
            (d / "inputs" / name).write_text(f'{{"f": "{name}"}}\n' * FILES.get(name, (0, 1, 0))[1])
        ch = chunks(d)
        tot = sum(c["calls"] * c["unit"] for c in ch)
        check(len(ch) == 8 and sum(c["calls"] for c in ch) == 4 * (325 + 7503) and tot + RESERVE < CAP_MAX, f"8 chunks, 31,312 calls, {tot:.2f} USD, under the cap with the reserve")
        arg = lambda x, k: x[x.index(k) + 1] if k in x else None
        cmd = {(c["judge"], c["dataset"]): rc5.collect_cmd(c, d, False) for c in ch}
        a, b = cmd[rc.V4, "dl21"], cmd[rc.GLM, rp.DATASET]
        check(arg(a, "--provider") == "Cohere" and arg(a, "--pairs").endswith(rp.TOPUP) and arg(a, "--prompts") == "L3_a" and arg(a, "--logprobs") == "5" and "--prompts-file" not in a
              and "--provider" not in b and arg(b, "--pairs").endswith(rp.ASK_NAME) and arg(b, "--data-dir") == str(d / "round10"), "commands: wrapper, provider, pairs, probabilities, subtree")

        def put(j, n=5, prov=None, ds="dl21", glp=True, tok="2", price=1.0, reason=0, pid="L3_a"):
            r = {"model_id": j, "dataset": ds, "prompt_id": pid, "run": 1, "provider": prov or rc.JUDGES[j][1], "parse_ok": True, "score": 2, "grade_logprobs": [{"token": "2", "logprob": -.1, "top": [[tok, -.1], ["1", -2.4]]}] if glp else None,
                 "usage": {"cost": price * rc.usd(j, 300, 8), "prompt_tokens": 300, "completion_tokens": 8, "completion_tokens_details": {"reasoning_tokens": reason}}}
            p = d / SUBTREE / "raw" / rc5.slug(j) / f"{pid}__run1.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text((json.dumps(r) + "\n") * n + "{torn")

        check(len(faults({}, need_records=True)) == 4, "a judge without trial records is refused")
        for j in JUDGES:
            put(j)
        recs = scan(d)
        check(not faults(recs, need_records=True) and all(a["records"] == 5 for a in recs.values()), "the trial records of the four judges pass; a torn last line is skipped")
        check(abs(sum(left_usd(c, recs) for c in ch) - tot + sum(5 * c["unit"] for c in ch[:4])) < 1e-9, "what is on disk is not priced again")
        for kw, word in (({"prov": "X"}, "providers"), ({"glp": False}, "token probabilities"), ({"tok": "0"}, "own alternatives"), ({"price": 1.3}, "1.30 times"), ({"reason": 9}, "reasoning"), ({"ds": "dl22"}, "outside"), ({"pid": "L1_a"}, "outside")):
            put(rc.V4, **kw)
            check(any(word in x for x in faults(scan(d))), f"fault found: {kw}")
            (d / SUBTREE / "raw" / rc5.slug(rc.V4) / "L1_a__run1.jsonl").unlink(missing_ok=True)
        put(rc.V4)
        shas = "\n".join([sha256(REPO / f) for f in FROZEN] + [sha256(d / "inputs" / f) for f in FROZEN_INPUTS])
        check(registered(d, f"x\n{REG_HEADING} — y\n{shas}") == "" and "is not in paper" in registered(d, shas) and "sha256" in registered(d, f"{shas}\n{REG_HEADING}\n"), "the gate: heading and hashes after it")
        for cap, word in ((CAP_MAX + 1, "above the approved"), (CAP_MAX, "STOP")):
            try:
                cmd_drive(argparse.Namespace(data_dir=str(d), cap=cap, judges=None))
                check(False, "drive refuses")
            except SystemExit as e:
                check(word in str(e), f"drive refuses: {word}")
    print(f"selftest: {n_ok} checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "dry", "check", "drive"):
        sp = sub.add_parser(name)
        sp.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
        if name == "drive":
            sp.add_argument("--cap", type=float, default=CAP_MAX)
            sp.add_argument("--judges", default=None, help="comma-separated substrings of model ids")
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "selftest":
        return selftest()
    os.chdir(REPO)
    {"plan": cmd_plan, "dry": cmd_dry, "check": cmd_check, "drive": cmd_drive}[args.cmd](args)


if __name__ == "__main__":
    main()
