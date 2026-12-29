#!/usr/bin/env python3
"""Round 9, part B: the pairs and the ranked lists of the hole-filling experiment on TREC-COVID, round 5.

One run per team is taken from the 126 runs NIST published for round 5: the first run in NIST's list
that is marked automatic and that contributed to the judgment pool.  A run is `new` when its own
description names a neural model anywhere in it (reranker, encoder, neural expansion, or a fusion
that holds one) and `old` otherwise.  Runs were classified from the descriptions alone.  A run is
left out when fewer than 80% of its top 10 have both a judgment and an abstract.

Kept: the documents in the top 10 of a kept run that NIST judged and that have an abstract in the
CORD-19 release of 2020-07-16.  query = the question field of the topic; passage = title + newline +
abstract, whitespace collapsed, cut at 1024 words, as for the TREC-COVID pairs of round 3; when a
document has several rows the last one counts, which is what those pairs hold.  Grades 0-2, raw.

    python scripts/round9_pairs.py fetch --src /content/covid5
    python scripts/round9_pairs.py build --src /content/covid5 --inputs $DATA_DIR/inputs
    python scripts/round9_pairs.py selftest

`build` writes pairs_treccovid5.jsonl and round9_runs.json, never overwrites, and prints the two
sha256 that go into the registration.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from round7_collect import sha256  # noqa: E402

DATASET, PAIRS_NAME, RUNS_NAME = "treccovid5", "pairs_treccovid5.jsonl", "round9_runs.json"
DEPTH, MAX_WORDS, MIN_COVER, MAX_PAIRS = 10, 1024, 0.80, 4000
OLD = ("BRPHJ_BM25", "HKPU-BM25-dPRF", "MacEwan-base", "poznan_baseline", "uab.base", "bm25L_bl_run5", "uw_base1", "jlbasernd5-jlQErnd5", "sab20.5.1.meta.docs")
NEW = ("BioInfo-run4", "CSIROmedFR", "SFDC-enc45-refus12", "r5.d2q.fusion1", "covidex.r5.2s", "DoRA_NO_Judgments_1k", "udel_fang_nir", "UPrrf89-r5", "uogTrDPH_QE_SB")
NIST = "https://ir.nist.gov/trec-covid"
FILES = {"metadata.csv": ("https://ai2-semanticscholar-cord-19.s3-us-west-2.amazonaws.com/2020-07-16/metadata.csv", "bd93215b369d586169b119a7f51a6cf4c61485c68fa8a88ae99abe181393c16b"),
         "qrels.txt": (f"{NIST}/data/qrels-covid_d5_j0.5-5.txt", "84a374f40a893250a37948c8d60d5e32916e1d60a53bc44d09e32043b4d37e9e"),
         "topics.xml": (f"{NIST}/data/topics-rnd5.xml", "4fc339ae8333a545ca50826357adf5eec8434df557bbce2dc40e8efd01380f42")}
FILES.update({f"{r}.gz": (f"{NIST}/archive/round5/{r}.gz", None) for r in OLD + NEW})


def ws(s) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def make_passage(title: str, abstract: str) -> tuple:
    t, a = ws(title).split(), ws(abstract).split()
    n = len(t) + len(a)
    t = t[:MAX_WORDS]
    return "\n".join(" ".join(x) for x in (t, a[:MAX_WORDS - len(t)]) if x), n, n > MAX_WORDS


def read_qrels(p: Path) -> dict:
    """(topic, document) -> grade; lines are topic, judgment round, document, grade."""
    out = {}
    with open(p, encoding="utf-8") as f:
        for line in f:
            q, _, d, g = line.split()
            if int(g) >= 0:
                out[q, d] = int(g)
    return out


def read_topics(p: Path) -> dict:
    t = p.read_text(encoding="utf-8")
    return {q: ws(x) for q, x in re.findall(r'<topic number="(\d+)">.*?<question>(.*?)</question>', t, re.S)}


def read_run(p: Path) -> dict:
    """topic -> its first DEPTH documents by score (ties: the larger docid first)."""
    t = defaultdict(list)
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            q, _, d, _, s, *_ = line.split()
            t[q].append((float(s), d))
    return {q: [d for _, d in sorted(v, reverse=True)[:DEPTH]] for q, v in t.items()}


def read_texts(p: Path) -> dict:
    csv.field_size_limit(10 ** 9)
    with open(p, encoding="utf-8", newline="") as f:
        return {r["cord_uid"]: (r["title"], r["abstract"]) for r in csv.DictReader(f)}


def select(runs: dict, qrels: dict, texts: dict) -> tuple:
    """(kept runs -> {kind, cover, top}, set of kept pairs)"""
    ok = lambda q, d: (q, d) in qrels and ws(texts.get(d, ("", ""))[1]) != ""
    out, pairs = {}, set()
    for r, top in runs.items():
        n = sum(map(len, top.values()))
        kept = {q: [d for d in v if ok(q, d)] for q, v in sorted(top.items(), key=lambda x: int(x[0]))}
        cover = sum(map(len, kept.values())) / n
        print(f"  {r:<22} {'old' if r in OLD else 'new'}  topics {len(top)}  judged and with an abstract {cover:.3f}{'' if cover >= MIN_COVER else '  left out'}")
        if cover >= MIN_COVER:
            out[r] = {"kind": "old" if r in OLD else "new", "cover": round(cover, 4), "top": kept}
            pairs |= {(q, d) for q, v in kept.items() for d in v}
    return out, pairs


def cmd_fetch(args) -> None:
    src = Path(args.src)
    src.mkdir(parents=True, exist_ok=True)
    for name, (url, want) in FILES.items():
        if not (src / name).exists():
            subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(src / (name + ".part")), url], check=True)
            (src / (name + ".part")).rename(src / name)
        got = sha256(src / name)
        print(f"  {name}: sha256 {got}")
        if want and got != want:
            sys.exit(f"ERROR: {name} is not the file named in the plan.")


def cmd_build(args) -> None:
    src, inputs = Path(args.src), Path(args.inputs)
    out, runs_out = inputs / PAIRS_NAME, inputs / RUNS_NAME
    if out.exists() or runs_out.exists():
        sys.exit("ERROR: an output file exists; it is never overwritten.")
    for name, (_, want) in FILES.items():
        if want and sha256(src / name) != want:
            sys.exit(f"ERROR: {name} is not the file named in the plan.")
    qrels, topics, texts = read_qrels(src / "qrels.txt"), read_topics(src / "topics.xml"), read_texts(src / "metadata.csv")
    runs, pairs = select({r: read_run(src / f"{r}.gz") for r in OLD + NEW}, qrels, texts)
    if len(pairs) > MAX_PAIRS:
        sys.exit(f"ERROR: {len(pairs)} pairs, more than {MAX_PAIRS}.")
    rows = []
    for q, d in sorted(pairs, key=lambda x: (int(x[0]), x[1])):
        p, n, cut = make_passage(*texts[d])
        rows.append({"dataset": DATASET, "qid": q, "docid": d, "query": topics[q], "passage": p, "rel": qrels[q, d], "n_words": n, "truncated": cut})
    with open(out, "x", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    with open(runs_out, "x", encoding="utf-8") as f:
        json.dump(runs, f, indent=0, sort_keys=True)
    pool = {(q, d) for r in runs.values() if r["kind"] == "old" for q, v in r["top"].items() for d in v}
    print(f"{out.name}: {len(rows)} pairs, {len(topics)} topics; runs old {sum(r['kind'] == 'old' for r in runs.values())}, new {sum(r['kind'] == 'new' for r in runs.values())}")
    print(f"  pool of the old runs {len(pool)}, holes {len(pairs - pool)}; cut at {MAX_WORDS} words {sum(r['truncated'] for r in rows)}; mean words {sum(r['n_words'] for r in rows) / len(rows):.0f}")
    early = inputs / "pairs_treccovid.jsonl"
    if early.exists():
        with open(early, encoding="utf-8") as f:
            seen = {(str(p["qid"]), str(p["docid"])): p for p in map(json.loads, f)}
        both = [r for r in rows if (r["qid"], r["docid"]) in seen]
        diff = sum((r["query"], r["passage"], r["rel"]) != tuple(seen[r["qid"], r["docid"]][k] for k in ("query", "passage", "rel")) for r in both)
        print(f"  also in pairs_treccovid.jsonl: {len(both)}, of which with another query, passage or grade: {diff}")
        if diff:
            sys.exit("ERROR: the two files disagree on a shared pair.")
    print(f"  grades {dict(sorted(Counter(r['rel'] for r in rows).items()))}")
    print(f"  sha256 {out.name} {sha256(out)}\n  sha256 {runs_out.name} {sha256(runs_out)}")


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

    check(make_passage(" A  b", "c\n d") == ("A b\nc d", 4, False) and make_passage("t", "w " * 2000)[1:] == (2001, True) and len(make_passage("t", "w " * 2000)[0].split()) == MAX_WORDS, "passage: title, newline, abstract; the cut is flagged")
    check(not set(OLD) & set(NEW) and len(OLD + NEW) == 18, "18 runs, one kind each")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "in").mkdir()
        (d / "metadata.csv").write_text('cord_uid,title,abstract\n' + "".join(f'd{i},T{i},"old text"\n' for i in range(14)) + "".join(f'd{i},T{i},"{"" if i == 13 else "text  of " + str(i)}"\n' for i in range(14)))
        (d / "topics.xml").write_text('<topics><topic number="1"><query>q</query><question>what\n is x</question></topic><topic number="2"><question>y</question></topic></topics>')
        (d / "qrels.txt").write_text("".join(f"{q} 5 d{i} {i % 3}\n" for q in (1, 2) for i in range(14) if i != 12) + "1 5 d12 -1\n")
        for k, r in enumerate(OLD + NEW):
            docs = range(1, 11) if k < 9 else range(3, 13)
            docs = [12, 13] * 5 if r == "uab.base" else docs
            with gzip.open(d / f"{r}.gz", "wt") as f:
                f.writelines(f"{q} Q0 d{i} 1 {-i} x\n" for q in (1, 2) for i in docs)
        keep = dict(FILES)
        FILES.update({k: (u, sha256(d / k) if w else None) for k, (u, w) in keep.items()})
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cmd_build(argparse.Namespace(src=tmp, inputs=str(d / "in")))
            rows = [json.loads(x) for x in open(d / "in" / PAIRS_NAME)]
            runs = json.loads((d / "in" / RUNS_NAME).read_text())
            check("uab.base" not in runs and len(runs) == 17 and runs["covidex.r5.2s"]["cover"] == 0.9, "a run below 80% coverage is left out; an unjudged document lowers the coverage")
            check(runs["BRPHJ_BM25"]["top"]["1"] == [f"d{i}" for i in range(1, 11)] and runs["covidex.r5.2s"]["top"]["2"][-1] == "d11", "lists keep the order of the scores, without the documents that have no label")
            check(len(rows) == 22 and rows[0]["query"] == "what is x" and {r["passage"] for r in rows if r["docid"] == "d3"} == {"T3\ntext of 3"}, "pairs: the question field, the last row of a document")
            check("pool of the old runs 20, holes 2" in buf.getvalue(), "holes are the documents only the new runs bring")
            try:
                cmd_build(argparse.Namespace(src=tmp, inputs=str(d / "in")))
                check(False, "refuse to overwrite")
            except SystemExit as e:
                check("never overwritten" in str(e), "an existing file is never overwritten")
        finally:
            FILES.clear()
            FILES.update(keep)
    print(f"selftest: {n} checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fetch")
    s.add_argument("--src", required=True)
    s = sub.add_parser("build")
    s.add_argument("--src", required=True)
    s.add_argument("--inputs", required=True)
    sub.add_parser("selftest")
    args = ap.parse_args()
    {"fetch": cmd_fetch, "build": cmd_build, "selftest": lambda _: selftest()}[args.cmd](args)


if __name__ == "__main__":
    main()
