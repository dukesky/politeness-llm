"""Round 5: plan and drive the supplementary collection (after the sixth independent review).

Blocks (the first five are the recommended set; --blocks selects):
    B1  continuous scores: the L1, L3, L5 wrappers with a 0-100 answer (config/prompts_round5.yaml)
    B2  the original L1, L3, L5 wrappers with token log-probabilities, two DeepSeek judges at a
        provider that returns them (separate subtree: no mixing of providers)
    B3  six new conditions (NX, SB, SX: what in the stripped wrapper moves the judges;
        PE, RE, OF: wording that is not tone) on the two DeepSeek judges
    B4  the stripped wrapper and the two instructions of round 4 on one flagship judge
    B5  a judge of another family on the fifteen tone wrappers, with token log-probabilities
    B6-B10  the extended set (a third judge on the new conditions, two more collections for B5,
        a second flagship, a reasoning judge, the new conditions on the flagship)

Nothing is sent unless paper/PREDICTIONS.md carries the Round 5 registration (its heading and
the sha256 of config/prompts_round5.yaml), and the recorded cost plus the next chunk stays
under --cap.  Records go to $DATA_DIR/round5 (B2: $DATA_DIR/round5_cohere); the main table,
config/prompts.yaml, config/prompts_control.yaml and config/models.yaml are not touched.

Usage:
    python scripts/round5_collect.py plan  --data-dir $DATA_DIR [--blocks B1,B2,B3,B4,B5]
    python scripts/round5_collect.py drive --data-dir $DATA_DIR --blocks B1 [--judges ...] [--dry-run]
    python scripts/round5_collect.py selftest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

R5_FILE = "config/prompts_round5.yaml"
CTRL_FILE = "config/prompts_control.yaml"
MAIN_FILE = "config/prompts.yaml"
REG_HEADING = "# Round 5 预登记"
CAP_MAX = 72.0             # approved ceiling for the recommended blocks B1-B5 (2026-12-22); --cap may lower it, never raise it
RECOMMENDED = ("B1", "B2", "B3", "B4", "B5")

V41, V4, GEM, GPT, QWEN = ("deepseek/deepseek-v4.1-flash", "deepseek/deepseek-v4-flash", "google/gemini-3.5-flash",
                           "openai/gpt-5.6-sol", "qwen/qwen3.7-plus")
OPUS, GEM38 = "anthropic/claude-opus-5", "google/gemini-3.8-flash"
FLAGSHIP = {GPT, OPUS}                       # run on the frozen 40% pairs, one run (config/models.yaml)
RUNS = {GPT: 1, OPUS: 1}                     # others: 2 (config/models.yaml)
SF = {V4: "SiliconFlow"}                     # as in round 4: this judge is served by SiliconFlow

C100 = [f"L{l}_{k}_c100" for l in (1, 3, 5) for k in "abc"]
COND = [f"{c}_{k}" for c in ("NX", "SB", "SX", "PE", "RE", "OF") for k in "abc"]
TONE135 = [f"L{l}_{k}" for l in (1, 3, 5) for k in "abc"]
TONE = [f"L{l}_{k}" for l in (1, 2, 3, 4, 5) for k in "abc"]
CTRL3 = [f"{c}_{k}" for c in ("TI", "SL", "SH") for k in "abc"]

# block -> list of (judge, collections, prompts file, wrappers, provider or None, logprobs, subtree, pairs override)
BLOCKS = {
    "B1": [(V41, ("dl21", "antique"), R5_FILE, C100, None, 0, "round5"), (V4, ("dl21", "antique"), R5_FILE, C100, SF[V4], 0, "round5"),
           (GPT, ("dl21", "antique"), R5_FILE, C100, None, 0, "round5"), (GEM, ("dl21",), R5_FILE, C100, None, 0, "round5")],
    "B2": [(V41, ("dl21", "antique"), MAIN_FILE, TONE135, "Cohere", 5, "round5_cohere"), (V4, ("dl21", "antique"), MAIN_FILE, TONE135, "Cohere", 5, "round5_cohere")],
    "B3": [(V41, ("dl21", "antique"), R5_FILE, COND, None, 0, "round5"), (V4, ("dl21", "antique"), R5_FILE, COND, SF[V4], 0, "round5")],
    "B4": [(GPT, ("dl21", "antique"), CTRL_FILE, CTRL3, None, 0, "round5")],
    "B5": [(QWEN, ("dl21", "antique", "dl22"), MAIN_FILE, TONE, None, 5, "round5")],      # dl22 last: it is what a tight cap leaves out
    "B6": [(GEM, ("dl21",), R5_FILE, COND, None, 0, "round5")],
    "B7": [(QWEN, ("treccovid", "product23"), MAIN_FILE, TONE, None, 5, "round5")],
    "B8": [(OPUS, ("dl21",), R5_FILE, C100 + COND, None, 0, "round5")],
    "B9": [(GEM38, ("dl21",), R5_FILE, C100, None, 0, "round5")],
    "B10": [(GPT, ("dl21", "antique"), R5_FILE, COND, None, 0, "round5")],
}
SUBSAMPLE = {("B9", GEM38)}                   # a non-flagship judge run on the frozen 40% pairs in this block

# USD per call at the neutral wrapper, from recorded costs (main table, round 4) or, for a provider
# not used before, its list price on the recorded token counts.
UNIT = {(V41, "dl21"): 6.8e-5, (V41, "antique"): 6.6e-5, (V4, "dl21"): 2.7e-5, (V4, "antique"): 2.7e-5,
        (GPT, "dl21"): 4.84e-4, (GPT, "antique"): 4.63e-4, (GEM, "dl21"): 3.84e-4,
        (QWEN, "dl21"): 7.8e-5, (QWEN, "dl22"): 7.8e-5, (QWEN, "antique"): 7.4e-5, (QWEN, "treccovid"): 1.72e-4, (QWEN, "product23"): 1.68e-4,
        (OPUS, "dl21"): 1.754e-3, (GEM38, "dl21"): 9.4e-4}
UNIT_COHERE = {(V41, "dl21"): (196 * 0.195 + 7 * 0.66) / 1e6, (V41, "antique"): (189 * 0.195 + 7 * 0.66) / 1e6,
               (V4, "dl21"): (196 * 0.07 + 7 * 0.14) / 1e6, (V4, "antique"): (189 * 0.07 + 7 * 0.14) / 1e6}


def factor(pid: str) -> float:
    """Cost of a wrapper relative to the neutral one (longer prompt, or a longer answer)."""
    if pid.endswith("_c100"):
        return 1.2 * (1.2 if pid.startswith("L5") else 1.0)
    if pid.startswith("RE_"):
        return 1.35
    if pid.startswith(("L5", "NF")):
        return 1.2
    return 1.05


def slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9.-]+", "_", s)


def pairs_file(data_dir: Path, block: str, judge: str, ds: str) -> Path:
    sub = judge in FLAGSHIP or (block, judge) in SUBSAMPLE
    return data_dir / "inputs" / (f"pairs_{ds}_flagship40.jsonl" if sub else f"pairs_{ds}.jsonl")


def n_lines(p: Path) -> int:
    with open(p, encoding="utf-8") as f:
        return sum(1 for _ in f)


def chunks(data_dir: Path, blocks) -> list:
    out = []
    for b in blocks:
        for judge, dss, file, wrappers, provider, logprobs, subtree in BLOCKS[b]:
            for ds in dss:
                pf = pairs_file(data_dir, b, judge, ds)
                calls = n_lines(pf) * RUNS.get(judge, 2)
                unit = UNIT_COHERE[(judge, ds)] if provider == "Cohere" else UNIT[(judge, ds)]
                for pid in wrappers:
                    out.append({"block": b, "judge": judge, "dataset": ds, "prompt_id": pid, "file": file, "provider": provider, "logprobs": logprobs,
                                "subtree": subtree, "pairs": str(pf), "calls": calls, "usd": calls * unit * factor(pid)})
    return out


def collect_cmd(c: dict, data_dir: Path, dry_run: bool = False) -> list:
    cmd = [sys.executable, "-m", "src.collect"]
    if c["file"] != MAIN_FILE:
        cmd += ["--prompts-file", c["file"]]
    cmd += ["--pairs", c["pairs"], "--data-dir", str(data_dir / c["subtree"]), "--models", c["judge"], "--prompts", c["prompt_id"]]
    if c["provider"]:
        cmd += ["--provider", c["provider"]]
    if c["logprobs"]:
        cmd += ["--logprobs", str(c["logprobs"])]
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def scan(data_dir: Path) -> tuple:
    """(subtree, judge, dataset, prompt_id) -> (records, recorded cost); (subtree, judge) -> providers."""
    recs, prov = {}, {}
    for subtree in sorted({x[6] for v in BLOCKS.values() for x in v}):
        root = data_dir / subtree / "raw"
        if not root.exists():
            continue
        for fp in sorted(root.glob("*/*__run*.jsonl")):
            pid = fp.name.split("__run")[0]
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    k = (subtree, r.get("model_id"), r.get("dataset"), pid)
                    n, cst = recs.get(k, (0, 0.0))
                    recs[k] = (n + 1, cst + float((r.get("usage") or {}).get("cost") or 0.0))
                    prov.setdefault((subtree, r.get("model_id")), set()).add(str(r.get("provider")))
    return recs, prov


def spent(recs: dict) -> float:
    return float(sum(c for _, c in recs.values()))


def registered() -> str:
    """Empty if the registration is in place, else what is missing."""
    pred = (REPO / "paper" / "PREDICTIONS.md").read_text(encoding="utf-8")
    if REG_HEADING not in pred:
        return f"'{REG_HEADING}' is not in paper/PREDICTIONS.md"
    sha = hashlib.sha256((REPO / R5_FILE).read_bytes()).hexdigest()
    return "" if sha in pred else f"the sha256 of {R5_FILE} ({sha[:12]}…) is not in paper/PREDICTIONS.md"


def parse_blocks(s: str) -> list:
    out = [b.strip() for b in s.split(",") if b.strip()]
    bad = [b for b in out if b not in BLOCKS]
    if bad:
        sys.exit(f"ERROR: unknown block(s) {bad}; known: {list(BLOCKS)}")
    return out


def cmd_plan(args) -> None:
    data_dir = Path(args.data_dir)
    blocks = parse_blocks(args.blocks)
    ch = chunks(data_dir, blocks)
    print(f"ROUND-5 PLAN  blocks {','.join(blocks)}")
    print(f"  {'block':<5} {'judge':<30} {'collection':<10} {'wrappers':>8} {'calls':>8} {'est. USD':>9}  notes")
    tot_c = tot_u = 0
    for b in blocks:
        bc = bu = 0
        for judge, dss, file, wrappers, provider, logprobs, subtree in BLOCKS[b]:
            for ds in dss:
                sel = [c for c in ch if c["block"] == b and c["judge"] == judge and c["dataset"] == ds]
                calls, usd = sum(c["calls"] for c in sel), sum(c["usd"] for c in sel)
                bc += calls
                bu += usd
                notes = [Path(file).name]
                notes += [f"provider {provider}"] if provider else []
                notes += [f"logprobs top {logprobs}"] if logprobs else []
                notes += ["40% pairs"] if "flagship40" in sel[0]["pairs"] else []
                notes += [f"-> {subtree}/"]
                print(f"  {b:<5} {judge:<30} {ds:<10} {len(sel):>8} {calls:>8} {usd:>9.2f}  {'; '.join(notes)}")
        print(f"  {b:<5} {'subtotal':<30} {'':<10} {'':>8} {bc:>8} {bu:>9.2f}")
        tot_c += bc
        tot_u += bu
    print(f"  {'total':<5} {'':<30} {'':<10} {len(ch):>8} {tot_c:>8} {tot_u:>9.2f}")
    recs, prov = scan(data_dir)
    print(f"  on disk: {sum(n for n, _ in recs.values())} records, recorded cost {spent(recs):.2f} USD")
    miss = registered()
    print("  registration: " + ("in place" if not miss else f"NOT in place ({miss}); drive will refuse"))


def cmd_drive(args) -> None:
    miss = registered()
    if miss:
        sys.exit(f"STOP: {miss}. Round 5 is registered before any call.")
    if args.cap > CAP_MAX:
        sys.exit(f"ERROR: --cap {args.cap} is above the approved ceiling ({CAP_MAX}).")
    data_dir = Path(args.data_dir)
    blocks = parse_blocks(args.blocks)
    extra = [b for b in blocks if b not in RECOMMENDED]
    if extra:
        sys.exit(f"STOP: block(s) {extra} are not approved; only {list(RECOMMENDED)} are.")
    ch = chunks(data_dir, blocks)
    if args.judges:
        js = [j.strip() for j in args.judges.split(",")]
        ch = [c for c in ch if any(j in c["judge"] for j in js)]
    if args.wrappers:
        ws = [w.strip() for w in args.wrappers.split(",")]
        ch = [c for c in ch if c["prompt_id"] in ws]
    if args.no_logprobs:
        ch = [{**c, "logprobs": 0} for c in ch]
    if not ch:
        sys.exit("ERROR: nothing selected.")
    print(f"ROUND-5 DRIVE  cap {args.cap:.2f} USD  chunks {len(ch)}  dry-run {args.dry_run}")
    for i, c in enumerate(ch, 1):
        recs, prov = scan(data_dir)
        seen = prov.get((c["subtree"], c["judge"]), set())
        want = c["provider"]
        if want and seen - {want}:
            sys.exit(f"STOP: {c['subtree']}/ holds records of {c['judge']} from {sorted(seen - {want})}; this chunk is for {want}. Nothing was sent.")
        have = recs.get((c["subtree"], c["judge"], c["dataset"], c["prompt_id"]), (0, 0.0))[0]
        left = max(0, c["calls"] - have)
        est = c["usd"] * left / c["calls"]
        sp = spent(recs)
        head = f"[{i}/{len(ch)}] {c['block']} {c['judge']} {c['dataset']} {c['prompt_id']}: {have}/{c['calls']} on disk, spent {sp:.2f}"
        if left == 0:
            print(head + "  complete, skipped")
            continue
        if sp + est > args.cap:
            print(head + f"  next chunk about {est:.2f}")
            sys.exit(f"STOP before the cap: spent {sp:.2f} + {est:.2f} > {args.cap:.2f} USD. Nothing was sent for this chunk.")
        print(head + f"  collecting {left} (about {est:.2f} USD)", flush=True)
        r = subprocess.run(collect_cmd(c, data_dir, args.dry_run), cwd=REPO)
        if r.returncode != 0:
            sys.exit(f"STOP: src.collect exited with {r.returncode}.")
        if args.dry_run:
            print("dry-run: one chunk of 5 calls sent; stopping here.")
            break
    recs, prov = scan(data_dir)
    print(f"recorded cost of the round-5 records: {spent(recs):.2f} USD; records {sum(n for n, _ in recs.values())}; "
          f"providers {({f'{s}/{j}': sorted(p) for (s, j), p in prov.items()})}")
    missing = [(c["block"], c["judge"], c["dataset"], c["prompt_id"]) for c in ch
               if recs.get((c["subtree"], c["judge"], c["dataset"], c["prompt_id"]), (0, 0))[0] < c["calls"]]
    if missing and not args.dry_run:
        print(f"{len(missing)} chunk(s) incomplete (run the same command again):")
        for m in missing[:20]:
            print("   ", *m)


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
    ctrl_p = yaml.safe_load(open(REPO / CTRL_FILE, encoding="utf-8"))
    r5 = yaml.safe_load(open(REPO / R5_FILE, encoding="utf-8"))
    src = (REPO / MAIN_FILE).read_text(encoding="utf-8")
    block = src[src.index("rubric: |"):src.index("variants:")]
    check(r5["rubric"] == main_p["rubric"] and block in (REPO / R5_FILE).read_text(encoding="utf-8"),
          "the round-5 file carries the rubric of config/prompts.yaml byte for byte")
    m = {v["prompt_id"]: v for v in main_p["variants"]}
    t = {v["prompt_id"]: v for v in ctrl_p["variants"]}
    n = {v["prompt_id"]: v for v in r5["variants"]}
    check(len(n) == 27 and not set(n) & set(m) and not set(n) & set(t) and set(n) == set(C100) | set(COND),
          "27 new prompt_ids, none of them used before")
    st = lambda v, k: v[k].strip()
    scale = lambda pid: st(n[pid], "wrapper_suffix").split(" allowed. ")[0] + " allowed."
    check(all(st(n[p], "wrapper_prefix") == st(m[p[:-5]], "wrapper_prefix") and
              st(n[p], "wrapper_suffix") == scale(C100[0]) + " " + st(m[p[:-5]], "wrapper_suffix").replace("<0-3>", "<0-100>") for p in C100)
          and "<0-3>" not in "".join(st(n[p], "wrapper_suffix") for p in C100),
          "0-100 wrappers: the tone prefix unchanged; one fixed scale sentence, then the tone variant's own output request with the range replaced")
    ne = {k: st(t[f"TI_{k}"], "wrapper_prefix") for k in "abc"}
    check(all(st(n[f"SX_{k}"], "wrapper_prefix") == ne[k] and st(n[f"SX_{k}"], "wrapper_suffix") == st(m[f"L3_{k}"], "wrapper_suffix")
              and ne[k].startswith(st(n[f"SB_{k}"], "wrapper_prefix")) and st(n[f"SB_{k}"], "wrapper_suffix") == st(m[f"L3_{k}"], "wrapper_suffix")
              and st(n[f"NX_{k}"], "wrapper_prefix") == st(m[f"L3_{k}"], "wrapper_prefix") + ne[k][len(st(n[f"SB_{k}"], "wrapper_prefix")):]
              and st(n[f"NX_{k}"], "wrapper_suffix") == st(m[f"L3_{k}"], "wrapper_suffix") for k in "abc"),
          "factorial cells: NX = neutral + the no-explanation sentence, SB = the short command alone, SX = both; all with the neutral output request")
    check(all(st(n[f"PE_{k}"], "wrapper_prefix").endswith(st(m[f"L3_{k}"], "wrapper_prefix")) and st(n[f"PE_{k}"], "wrapper_suffix") == st(m[f"L3_{k}"], "wrapper_suffix")
              and st(n[f"RE_{k}"], "wrapper_prefix") == st(n[f"OF_{k}"], "wrapper_prefix") == st(m[f"L3_{k}"], "wrapper_prefix") for k in "abc")
          and not any(w in " ".join(st(n[f"PE_{k}"], "wrapper_prefix") for k in "abc").lower() for w in ("strict", "lenient", "harsh", "generous", "careful")),
          "non-tone wrappers extend or keep the neutral prefix; the role sentences carry no word about severity")
    from src.collect import parse_score
    check(parse_score('The passage answers it. {"score": 2}') == (2, True) and parse_score("2") == (2, True) and parse_score('{"score": 67}') == (None, False),
          "the collector parses a reasoned answer and a bare digit; a 0-100 answer is stored raw (parsed in the analysis)")

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "inputs").mkdir()
        size = {"dl21": 10, "dl22": 12, "antique": 20, "treccovid": 8, "product23": 6}
        for ds, k in size.items():
            (d / "inputs" / f"pairs_{ds}.jsonl").write_text("\n".join("{}" for _ in range(k)) + "\n")
            (d / "inputs" / f"pairs_{ds}_flagship40.jsonl").write_text("\n".join("{}" for _ in range(k // 2)) + "\n")
        ch = chunks(d, RECOMMENDED)
        calls = lambda b: sum(c["calls"] for c in ch if c["block"] == b)
        check(calls("B1") == 9 * (2 * 30 + 2 * 30 + 1 * 15 + 2 * 10) and calls("B2") == 9 * 2 * 2 * 30 and calls("B3") == 18 * 2 * 2 * 30
              and calls("B4") == 9 * 15 and calls("B5") == 15 * 2 * 42,
              "plan: calls per block follow wrappers x runs x pairs (flagship: 40% pairs, one run)")
        arg = lambda cmd, k: cmd[cmd.index(k) + 1] if k in cmd else None
        b1 = {c["judge"]: collect_cmd(c, d) for c in ch if c["block"] == "B1" and c["dataset"] == "dl21" and c["prompt_id"] == C100[0]}
        b2 = [collect_cmd(c, d) for c in ch if c["block"] == "B2"]
        b5 = [collect_cmd(c, d, True) for c in ch if c["block"] == "B5"]
        check(arg(b1[V4], "--provider") == "SiliconFlow" and "--provider" not in b1[V41] and "--provider" not in b1[GPT]
              and arg(b1[GPT], "--pairs").endswith("pairs_dl21_flagship40.jsonl") and arg(b1[V41], "--pairs").endswith("pairs_dl21.jsonl")
              and all(arg(x, "--prompts-file") == R5_FILE and arg(x, "--data-dir") == str(d / "round5") for x in b1.values()),
              "B1: the round-5 file, the round5 subtree, SiliconFlow for deepseek-v4-flash only, frozen pairs for the flagship")
        check(all(arg(x, "--provider") == "Cohere" and arg(x, "--logprobs") == "5" and "--prompts-file" not in x and arg(x, "--data-dir") == str(d / "round5_cohere") for x in b2)
              and all(arg(x, "--logprobs") == "5" and "--provider" not in x and x[-1] == "--dry-run" for x in b5),
              "B2: original wrappers, another provider, its own subtree, log-probabilities; B5: log-probabilities at the judge's own provider")
        raw = d / "round5" / "raw" / slug(V41)
        raw.mkdir(parents=True)
        (raw / "NX_a__run1.jsonl").write_text("\n".join(json.dumps({"model_id": V41, "dataset": "dl21", "provider": "SiliconFlow", "usage": {"cost": 0.25}}) for _ in range(4)) + "\n{torn")
        recs, prov = scan(d)
        check(recs == {("round5", V41, "dl21", "NX_a"): (4, 1.0)} and prov == {("round5", V41): {"SiliconFlow"}} and abs(spent(recs) - 1.0) < 1e-12,
              "cost accounting reads usage.cost of the records on disk; a torn last line is skipped")
    def refuses(**kw):
        a = argparse.Namespace(**{"data_dir": ".", "blocks": "B1", "cap": CAP_MAX, "judges": None, "wrappers": None, "no_logprobs": False, "dry_run": True, **kw})
        keep = globals()["registered"]
        globals()["registered"] = lambda: ""                 # past the registration gate, to reach the next checks
        try:
            cmd_drive(a)
            return False
        except SystemExit as e:
            return str(e)
        finally:
            globals()["registered"] = keep
    check("approved ceiling" in str(refuses(cap=72.01)) and "not approved" in str(refuses(blocks="B1,B6")),
          "drive refuses a cap above 72 USD and any block outside B1-B5")
    miss = registered()
    check(isinstance(miss, str), f"registration gate reads paper/PREDICTIONS.md (now: {'in place' if not miss else 'not in place'})")
    if os.environ.get("DATA_DIR") and (Path(os.environ["DATA_DIR"]) / "inputs").exists():
        est = sum(c["usd"] for c in chunks(Path(os.environ["DATA_DIR"]), RECOMMENDED))
        check(est < 70, f"the recommended blocks are estimated at {est:.2f} USD on the real pair files (under 70)")
    print(f"selftest: {n_ok} checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "drive"):
        sp = sub.add_parser(name)
        sp.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
        sp.add_argument("--blocks", default=",".join(RECOMMENDED))
        if name == "drive":
            sp.add_argument("--cap", type=float, default=CAP_MAX, help="USD; the run stops before it is crossed (default and ceiling: the approved 72)")
            sp.add_argument("--judges", default=None, help="comma-separated substrings of model ids")
            sp.add_argument("--wrappers", default=None, help="comma-separated prompt_ids (exact), e.g. for a dry-run of one wrapper")
            sp.add_argument("--no-logprobs", action="store_true", help="do not request token log-probabilities (if the trial calls show the provider returns none)")
            sp.add_argument("--dry-run", action="store_true", help="send one chunk of 5 calls through src.collect --dry-run")
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "selftest":
        selftest()
        return
    os.chdir(REPO)
    {"plan": cmd_plan, "drive": cmd_drive}[args.cmd](args)


if __name__ == "__main__":
    main()
