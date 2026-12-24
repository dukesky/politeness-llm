"""Round 5: plan and drive the supplementary collection (after the sixth independent review).

Blocks, as amended on 2026-12-23 (paper/PREDICTIONS.md, "Round 5 修订说明"):
    B2   the original L1, L3, L5 wrappers with token log-probabilities, two DeepSeek judges at a
         provider that returns them (separate subtree: no mixing of providers)
    B3   six new conditions (NX, SB, SX: what in the stripped wrapper moves the judges;
         PE, RE, OF: wording that is not tone) on the two DeepSeek judges
    B3b  the neutral level of deepseek-v4.1-flash collected again, as a same-week baseline for B3
    B3c  same-week baselines for the round-4 controls of two judges: L1 of deepseek-v4.1-flash,
         L1 and L3 of gemini-3.5-flash (their round-4 controls had been read against September)
    B4   a flagship judge on DL21: its neutral level again, the stripped wrapper and the two
         instructions of round 4
    B5   a judge of another family on the fifteen tone wrappers, with token log-probabilities
    B1d, B1p  (conditional) L1, L3, L5 with a fine-grained answer, as a decimal grade or on 0-100
         without anchors, for the two judges whose providers return no log-probabilities; each
         judge only in a format that passed the trial (`pilot`), and only once the outcome of the
         trial is recorded in paper/PREDICTIONS.md
    B1   CANCELLED: the 0-100 wrappers with anchors (their trial answers were all anchor values)
    B6-B10  not approved

`pilot` sends the trial of the two fine-grained formats: ten pairs from ten queries, the L1_a and
L3_a wrappers of each format, the two judges (120 calls).

Nothing is sent unless paper/PREDICTIONS.md carries the registration (heading, amendment and the
sha256 of the wrapper files), and the recorded cost plus the next chunk stays under --cap.
Records go to $DATA_DIR/round5 (B2: $DATA_DIR/round5_cohere); the main table and the files under
config/ that existed before this round are not touched.

Usage:
    python scripts/round5_collect.py plan  --data-dir $DATA_DIR [--blocks B2,B3,B3b,B4,B5]
    python scripts/round5_collect.py pilot --data-dir $DATA_DIR
    python scripts/round5_collect.py drive --data-dir $DATA_DIR --blocks B4 [--judges ...] [--wrappers ...] [--dry-run]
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
R5B_FILE = "config/prompts_round5b.yaml"
AMEND_HEADING = "# Round 5 修订说明"
PILOT_HEADING = "# Round 5 试验结果"
CTRL_FILE = "config/prompts_control.yaml"
MAIN_FILE = "config/prompts.yaml"
REG_HEADING = "# Round 5 预登记"
CAP_MAX = 72.0             # approved ceiling for the recommended blocks B1-B5 (2026-12-22); --cap may lower it, never raise it
RECOMMENDED = ("B2", "B3", "B3b", "B3c", "B4", "B5")  # approved, as amended
CONDITIONAL = ("B1d", "B1p")                         # only after the trial outcome is recorded
CANCELLED = ("B1",)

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
L3 = [f"L3_{k}" for k in "abc"]
L1 = [f"L1_{k}" for k in "abc"]
D30 = [f"L{l}_{k}_d30" for l in (1, 3, 5) for k in "abc"]
P100 = [f"L{l}_{k}_p100" for l in (1, 3, 5) for k in "abc"]
PILOT_WRAPPERS = ["L1_a_d30", "L3_a_d30", "L1_a_p100", "L3_a_p100"]
PILOT_PAIRS = 10

# block -> list of (judge, collections, prompts file, wrappers, provider or None, logprobs, subtree, pairs override)
BLOCKS = {
    "B1": [(V41, ("dl21", "antique"), R5_FILE, C100, None, 0, "round5"), (V4, ("dl21", "antique"), R5_FILE, C100, SF[V4], 0, "round5"),
           (GPT, ("dl21", "antique"), R5_FILE, C100, None, 0, "round5"), (GEM, ("dl21",), R5_FILE, C100, None, 0, "round5")],
    "B2": [(V41, ("dl21", "antique"), MAIN_FILE, TONE135, "Cohere", 5, "round5_cohere"), (V4, ("dl21", "antique"), MAIN_FILE, TONE135, "Cohere", 5, "round5_cohere")],
    "B3": [(V41, ("dl21", "antique"), R5_FILE, COND, None, 0, "round5"), (V4, ("dl21", "antique"), R5_FILE, COND, SF[V4], 0, "round5")],
    "B3b": [(V41, ("dl21", "antique"), MAIN_FILE, L3, None, 0, "round5")],
    "B3c": [(V41, ("dl21", "antique"), MAIN_FILE, L1, None, 0, "round5"), (GEM, ("dl21",), MAIN_FILE, L1 + L3, None, 0, "round5")],
    "B4": [(GPT, ("dl21",), MAIN_FILE, L3, None, 0, "round5"), (GPT, ("dl21",), CTRL_FILE, CTRL3, None, 0, "round5")],
    "B1d": [(GEM, ("dl21",), R5B_FILE, D30, None, 0, "round5"), (GPT, ("dl21",), R5B_FILE, D30, None, 0, "round5")],
    "B1p": [(GEM, ("dl21",), R5B_FILE, P100, None, 0, "round5"), (GPT, ("dl21",), R5B_FILE, P100, None, 0, "round5")],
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
        (GPT, "dl21"): (196 * 5.0 + 10 * 30.0) / 1e6, (GPT, "antique"): (185 * 5.0 + 10 * 30.0) / 1e6,   # price since December: 5 / 30 USD per million tokens
        (GEM, "dl21"): 3.84e-4,
        (QWEN, "dl21"): 7.8e-5, (QWEN, "dl22"): 7.8e-5, (QWEN, "antique"): 7.4e-5, (QWEN, "treccovid"): 1.72e-4, (QWEN, "product23"): 1.68e-4,
        (OPUS, "dl21"): 1.754e-3, (GEM38, "dl21"): 9.4e-4}
UNIT_COHERE = {(V41, "dl21"): (196 * 0.195 + 7 * 0.66) / 1e6, (V41, "antique"): (189 * 0.195 + 7 * 0.66) / 1e6,
               (V4, "dl21"): (196 * 0.07 + 7 * 0.14) / 1e6, (V4, "antique"): (189 * 0.07 + 7 * 0.14) / 1e6}


def factor(pid: str) -> float:
    """Cost of a wrapper relative to the neutral one (longer prompt, or a longer answer)."""
    if pid.endswith(("_c100", "_d30", "_p100")):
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


def has_heading(text: str, heading: str) -> bool:
    """True when a line of the text is the heading itself, alone or followed by a subtitle.  A
    mention of the heading inside a sentence does not count."""
    return any(line == heading or line.startswith(heading + " ") for line in text.splitlines())


def registered(blocks=(), pred: str | None = None) -> str:
    """Empty if what the blocks need is registered, else what is missing."""
    pred = (REPO / "paper" / "PREDICTIONS.md").read_text(encoding="utf-8") if pred is None else pred
    need = [(REG_HEADING, R5_FILE), (AMEND_HEADING, R5B_FILE)]
    for heading, file in need:
        if not has_heading(pred, heading):
            return f"'{heading}' is not in paper/PREDICTIONS.md"
        sha = hashlib.sha256((REPO / file).read_bytes()).hexdigest()
        if sha not in pred:
            return f"the sha256 of {file} ({sha[:12]}…) is not in paper/PREDICTIONS.md"
    if any(b in CONDITIONAL for b in blocks) and not has_heading(pred, PILOT_HEADING):
        return f"'{PILOT_HEADING}' is not in paper/PREDICTIONS.md (the conditional blocks wait for the recorded outcome of the trial)"
    return ""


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
                sel = [c for c in ch if c["block"] == b and c["judge"] == judge and c["dataset"] == ds and c["file"] == file and c["prompt_id"] in wrappers]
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
    miss = registered(blocks)
    print("  registration: " + ("in place" if not miss else f"NOT in place ({miss}); drive will refuse"))


def pilot_pairs(data_dir: Path, judge: str) -> Path:
    """Ten pairs of DL21 from ten different queries (the first pair of every k-th query of the
    judge's pair file), written beside the logs; the records they give are ordinary records."""
    src = pairs_file(data_dir, "B1d", judge, "dl21")
    first = {}
    with open(src, encoding="utf-8") as f:
        for line in f:
            q = str(json.loads(line)["qid"])
            first.setdefault(q, line)
    qs = list(first)
    step = max(1, len(qs) // PILOT_PAIRS)
    out = data_dir / "round5_logs" / f"pilot_pairs_{slug(judge)}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(first[q] for q in qs[::step][:PILOT_PAIRS]), encoding="utf-8")
    return out


def cmd_pilot(args) -> None:
    miss = registered()
    if miss:
        sys.exit(f"STOP: {miss}.")
    data_dir = Path(args.data_dir)
    recs, _ = scan(data_dir)
    if spent(recs) + 0.5 > args.cap:
        sys.exit("STOP before the cap.")
    for judge in (GEM, GPT):
        pf = pilot_pairs(data_dir, judge)
        for pid in PILOT_WRAPPERS:
            c = {"file": R5B_FILE, "pairs": str(pf), "subtree": "round5", "judge": judge, "prompt_id": pid, "provider": None, "logprobs": 0}
            print(f"pilot: {judge} {pid} on {n_lines(pf)} pairs", flush=True)
            r = subprocess.run(collect_cmd(c, data_dir), cwd=REPO)
            if r.returncode != 0:
                sys.exit(f"STOP: src.collect exited with {r.returncode}.")
    recs, _ = scan(data_dir)
    print(f"recorded cost of the round-5 records: {spent(recs):.2f} USD")


def cmd_drive(args) -> None:
    if args.cap > CAP_MAX:
        sys.exit(f"ERROR: --cap {args.cap} is above the approved ceiling ({CAP_MAX}).")
    data_dir = Path(args.data_dir)
    blocks = parse_blocks(args.blocks)
    extra = [b for b in blocks if b not in RECOMMENDED + CONDITIONAL]
    if extra:
        sys.exit(f"STOP: block(s) {extra} are not approved; approved: {list(RECOMMENDED)}, conditional: {list(CONDITIONAL)}.")
    miss = registered(blocks)
    if miss:
        sys.exit(f"STOP: {miss}. Round 5 is registered before any call.")
    if any(b in CONDITIONAL for b in blocks) and not args.judges:
        sys.exit("STOP: a conditional block is run per judge (--judges), in the format that passed the trial for that judge.")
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
        ch = chunks(d, RECOMMENDED + CONDITIONAL + CANCELLED)
        calls = lambda b: sum(c["calls"] for c in ch if c["block"] == b)
        check(calls("B2") == 9 * 2 * 2 * 30 and calls("B3") == 18 * 2 * 2 * 30 and calls("B3b") == 3 * 2 * 30 and calls("B3c") == 3 * 2 * 30 + 6 * 2 * 10
              and calls("B4") == 12 * 5 and calls("B5") == 15 * 2 * 42
              and calls("B1d") == calls("B1p") == 9 * (2 * 10 + 5),
              "plan: calls per block follow wrappers x runs x pairs (flagship: 40% pairs, one run; B4 and the fine-grained blocks on DL21 only)")
        arg = lambda cmd, k: cmd[cmd.index(k) + 1] if k in cmd else None
        b3 = {c["judge"]: collect_cmd(c, d) for c in ch if c["block"] == "B3" and c["dataset"] == "dl21" and c["prompt_id"] == COND[0]}
        b4 = [(c["prompt_id"], collect_cmd(c, d)) for c in ch if c["block"] == "B4"]
        b2 = [collect_cmd(c, d) for c in ch if c["block"] == "B2"]
        b5 = [collect_cmd(c, d, True) for c in ch if c["block"] == "B5"]
        check(arg(b3[V4], "--provider") == "SiliconFlow" and "--provider" not in b3[V41]
              and all(arg(x, "--prompts-file") == R5_FILE and arg(x, "--data-dir") == str(d / "round5") and arg(x, "--pairs").endswith("pairs_dl21.jsonl") for x in b3.values()),
              "B3: the round-5 file, the round5 subtree, SiliconFlow for deepseek-v4-flash only")
        check(sorted(pid for pid, _ in b4) == sorted(L3 + CTRL3) and all(arg(x, "--pairs").endswith("pairs_dl21_flagship40.jsonl") and arg(x, "--data-dir") == str(d / "round5") for _, x in b4)
              and all(("--prompts-file" not in x) == (pid in L3) for pid, x in b4)
              and {c["prompt_id"] for c in ch if c["block"] == "B3b"} == set(L3) and {c["judge"] for c in ch if c["block"] == "B3b"} == {V41},
              "B4: the flagship's neutral level again and the three controls, frozen DL21 pairs; B3b: the neutral level of deepseek-v4.1-flash again")
        check(all(arg(x, "--provider") == "Cohere" and arg(x, "--logprobs") == "5" and "--prompts-file" not in x and arg(x, "--data-dir") == str(d / "round5_cohere") for x in b2)
              and all(arg(x, "--logprobs") == "5" and "--provider" not in x and x[-1] == "--dry-run" for x in b5),
              "B2: original wrappers, another provider, its own subtree, log-probabilities; B5: log-probabilities at the judge's own provider")
        (d / "inputs" / "pairs_dl21.jsonl").write_text("\n".join(json.dumps({"qid": i // 3, "docid": i}) for i in range(90)) + "\n")
        pf = pilot_pairs(d, GEM)
        got = [json.loads(l) for l in open(pf)]
        check(len(got) == PILOT_PAIRS and len({g["qid"] for g in got}) == PILOT_PAIRS and all(g["docid"] % 3 == 0 for g in got),
              "trial: ten pairs from ten different queries, the first pair of each")
        raw = d / "round5" / "raw" / slug(V41)
        raw.mkdir(parents=True)
        (raw / "NX_a__run1.jsonl").write_text("\n".join(json.dumps({"model_id": V41, "dataset": "dl21", "provider": "SiliconFlow", "usage": {"cost": 0.25}}) for _ in range(4)) + "\n{torn")
        recs, prov = scan(d)
        check(recs == {("round5", V41, "dl21", "NX_a"): (4, 1.0)} and prov == {("round5", V41): {"SiliconFlow"}} and abs(spent(recs) - 1.0) < 1e-12,
              "cost accounting reads usage.cost of the records on disk; a torn last line is skipped")
    def refuses(**kw):
        a = argparse.Namespace(**{"data_dir": ".", "blocks": "B4", "cap": CAP_MAX, "judges": None, "wrappers": None, "no_logprobs": False, "dry_run": True, **kw})
        keep = globals()["registered"]
        globals()["registered"] = lambda blocks=(): ""      # past the registration gate, to reach the next checks
        try:
            cmd_drive(a)
            return False
        except SystemExit as e:
            return str(e)
        finally:
            globals()["registered"] = keep
    check("approved ceiling" in str(refuses(cap=72.01, blocks="B4")) and "not approved" in str(refuses(blocks="B4,B6")) and "not approved" in str(refuses(blocks="B1"))
          and "per judge" in str(refuses(blocks="B1d")),
          "drive refuses a cap above 72 USD, the cancelled block, any unapproved block, and a conditional block without a judge")
    r5b = yaml.safe_load(open(REPO / R5B_FILE, encoding="utf-8"))
    nb = {v["prompt_id"]: v for v in r5b["variants"]}
    check(r5b["rubric"] == main_p["rubric"] and set(nb) == set(D30) | set(P100) and not set(nb) & (set(m) | set(t) | set(n))
          and all(st(nb[p], "wrapper_prefix") == st(m[p.rsplit("_", 1)[0]], "wrapper_prefix") for p in nb)
          and all("33" not in st(nb[p], "wrapper_suffix") and "67" not in st(nb[p], "wrapper_suffix") for p in P100)
          and all(st(nb[p], "wrapper_suffix").endswith(st(m[p.rsplit("_", 1)[0]], "wrapper_suffix").replace("<0-3>", "<0.0-3.0>" if p.endswith("d30") else "<0-100>")) for p in nb),
          "the second wrapper file: same rubric, 18 new prompt_ids, tone prefixes unchanged, no intermediate anchors in the 0-100 format")
    shas = " ".join(hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in (R5_FILE, R5B_FILE))
    full = f"{REG_HEADING} — a\n{shas}\n{AMEND_HEADING}\n"
    check(registered((), full) == "" and "试验结果" in registered(("B1p",), full + f'the outcome will follow under "{PILOT_HEADING}"\n') and registered(("B1p",), full + PILOT_HEADING + " — x\n") == ""
          and REG_HEADING in registered((), full.replace(REG_HEADING + " — a", f'as said in "{REG_HEADING}"')),
          "the gates read headings as lines of their own: a heading quoted in a sentence does not open a block")
    miss = registered()
    check(isinstance(miss, str), f"registration gate reads paper/PREDICTIONS.md (now: {'in place' if not miss else 'not in place'})")
    if os.environ.get("DATA_DIR") and (Path(os.environ["DATA_DIR"]) / "inputs").exists():
        est = sum(c["usd"] for c in chunks(Path(os.environ["DATA_DIR"]), RECOMMENDED))
        check(est < 70, f"the recommended blocks are estimated at {est:.2f} USD on the real pair files (under 70)")
    print(f"selftest: {n_ok} checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "drive", "pilot"):
        sp = sub.add_parser(name)
        sp.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
        if name == "pilot":
            sp.add_argument("--cap", type=float, default=CAP_MAX)
            continue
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
    {"plan": cmd_plan, "drive": cmd_drive, "pilot": cmd_pilot}[args.cmd](args)


if __name__ == "__main__":
    main()
