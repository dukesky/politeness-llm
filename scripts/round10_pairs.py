#!/usr/bin/env python3
"""Round 10: the pairs and the ranked lists of four more hole-filling cases.

    treccovid2, treccovid3, treccovid4   the runs NIST published for rounds 2, 3 and 4 of TREC-COVID
    dl21                                 the thirteen DL21 systems of runs/dl21 (ten BM25, three doc2query)

The rules are those of scripts/round9_pairs.py.  One run per team: the first in NIST's list that is
marked automatic and contributed to the judgment pool.  A run is `new` when its own description names a
neural model anywhere in it (reranker, encoder, word or sentence embeddings, neural expansion, or a
fusion that holds one) and `old` otherwise; the descriptions were read, the scores were not.  A run is
left out when fewer than 80% of its top 10 have both a judgment and an abstract.  Judgments, topics and
texts are the files of round 9 (cumulative judgments of the five rounds, CORD-19 of 2020-07-16).

The three TREC-COVID rounds share one pair file, so a pair that two rounds return is asked once.  Pairs
whose text the four judges have already graded with the same wrapper at the same providers (rounds 7 and 9,
files SEEN) are not asked again: `build` writes the others to a second file, the one that is collected.

    python scripts/round10_pairs.py fetch --src /content/covid234          # the runs; metadata.csv, qrels.txt, topics.xml as in round 9
    python scripts/round10_pairs.py build --src /content/covid234 --data-dir $DATA_DIR
    python scripts/round10_pairs.py selftest

`build` writes inputs/pairs_treccovid234.jsonl, its part to be asked and inputs/round10_runs.json, never overwrites, prints
the number of holes and of labels of every case and the sha256 that go into the registration.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
import round9_pairs as rp  # noqa: E402
from round7_collect import sha256  # noqa: E402

DATASET, PAIRS_NAME, RUNS_NAME, TOPUP = "treccovid234", "pairs_treccovid234.jsonl", "round10_runs.json", "pairs_dl21_runs_topup.jsonl"
ASK_NAME, SEEN = "pairs_treccovid234_ask.jsonl", ("pairs_treccovid.jsonl", "pairs_treccovid5.jsonl")
DL21_FILES = ("pairs_dl21.jsonl", TOPUP)
MAX_LABELS, SHARE = 200, 0.20
OLD = {2: ("BITEM_BL", "ES_Covid", "DD_prf", "HKPU-Gos1-pPRF", "irc_bm25_altmetric", "allFiltering", "ir_covid19_cle_IB", "MDA.QQ_RevW", "savantx_nist_run_1", "COMBSUM", "r2.fusion1", "run1", "bm25_safir_s01p_rrf", "shamra_tag", "ES_Covid_ML"),
       3: ("BITEM_AX0", "fusionofruns", "CORD-19-LTR"),
       4: ("CSIROmedBM", "HKPU-Gos1-pPRF", "poznan_p4_run1", "uab.run1", "r4.fusion2", "uogTrDPH_QE")}
NEW = {2: ("ASU_MDLabs_STS_qqn", "W2VJPDRMM", "CSIROmedNIR", "cogir-ibm-qQ-PolRnk", "elhuyar_rRnk_cbert1", "Emory_IRLab_Run1", "factum-hybrid-qa", "IRIT_markers_all", "SFDC-round2-baseline", "TMACC_SeTA_sent2vec", "cu_dbmi_sent_embed", "covidex.t5", "ielab-rbp-meta"),
       3: ("Yibo_round3", "CSIROmedNIR", "Emory_IRLab_rnd3_r1", "factum-sparse-rerank", "poznan_p3_2", "SFDC-fus12-enc23-tf3", "sim_run", "cord19.vespa.ai-bm25"),
       4: ("BITEM_BERT4", "SFDC-fus12-enc34", "bm25_bertsim_run4", "covidex.r4.d2q.duot5")}
ROUNDS = tuple(OLD)
remote = lambda r, n: f"round{r}/{n}" + (".gz" if r == 4 else "")          # NIST gzips the runs from round 4 on
local = lambda r, n: f"r{r}__{n}" + (".gz" if r == 4 else "")


def n_labels(holes: int) -> int:
    """Labelled pairs taken from the holes: a fifth of them, 200 at most."""
    return min(MAX_LABELS, round(SHARE * holes))


def read_run(p: Path) -> dict:
    """topic -> its first DEPTH documents by score (ties: the larger docid first), as round9_pairs.read_run."""
    t = defaultdict(list)
    with (gzip.open if p.suffix == ".gz" else open)(p, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            x = line.split()
            if len(x) >= 5:
                t[x[0]].append((float(x[4]), x[2]))
    return {q: [d for _, d in sorted(v, reverse=True)[:rp.DEPTH]] for q, v in t.items()}


def counts(runs: dict) -> dict:
    P = lambda kind: {(q, d) for r in runs.values() if r["kind"] == kind for q, v in r["top"].items() for d in v}
    old, new = P("old"), P("new")
    return {"old": sum(r["kind"] == "old" for r in runs.values()), "new": sum(r["kind"] == "new" for r in runs.values()), "pool": len(old), "holes": len(new - old), "labels": n_labels(len(new - old)), "pairs": old | new}


def covid_round(r: int, src: Path, qrels: dict, texts: dict) -> dict:
    ok = lambda q, d: (q, d) in qrels and rp.ws(texts.get(d, ("", ""))[1]) != ""
    out = {}
    for kind, names in (("old", OLD[r]), ("new", NEW[r])):
        for n in names:
            top = read_run(src / local(r, n))
            kept = {q: [d for d in v if ok(q, d)] for q, v in sorted(top.items(), key=lambda x: int(x[0]))}
            cover = sum(map(len, kept.values())) / sum(map(len, top.values()))
            print(f"  round {r}  {n:<26} {kind}  topics {len(top)}  judged and with an abstract {cover:.3f}{'' if cover >= rp.MIN_COVER else '  left out'}")
            if cover >= rp.MIN_COVER:
                out[n] = {"kind": kind, "cover": round(cover, 4), "top": kept}
    return out


def dl21(data_dir: Path) -> dict:
    """The thirteen systems on the documents NIST judged; the doc2query systems are the new ones."""
    rel = set()
    for name in DL21_FILES:
        with open(data_dir / "inputs" / name, encoding="utf-8") as f:
            rel |= {(str(p["qid"]), str(p["docid"])) for p in map(json.loads, f)}
    topics, out = {q for q, _ in rel}, {}
    for fp in sorted((data_dir / "runs" / "dl21").glob("*.txt")):
        t = defaultdict(list)
        with open(fp, encoding="utf-8") as f:
            for line in f:
                q, _, d, *_ = line.split()
                if len(t[q]) < rp.DEPTH:
                    t[q].append(d)
        out[fp.stem] = {"kind": "new" if fp.stem.startswith("d2q") else "old", "top": {q: [d for d in t[q] if (q, d) in rel] for q in sorted(t, key=int) if q in topics}}
    return out


def cmd_fetch(args) -> None:
    src = Path(args.src)
    src.mkdir(parents=True, exist_ok=True)
    todo = [(name, url) for name, (url, want) in rp.FILES.items() if want] + [(local(r, n), f"{rp.NIST}/archive/{remote(r, n)}") for r in ROUNDS for n in OLD[r] + NEW[r]]
    for name, url in todo:
        if not (src / name).exists():
            subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(src / (name + ".part")), url], check=True)
            (src / (name + ".part")).rename(src / name)
        print(f"{sha256(src / name)}  {name}  {url}")
    print(f"  {len(todo)} files in {src}")


def cmd_build(args) -> None:
    src, data_dir = Path(args.src), Path(args.data_dir)
    out, ask_out, runs_out = (data_dir / "inputs" / x for x in (PAIRS_NAME, ASK_NAME, RUNS_NAME))
    if out.exists() or ask_out.exists() or runs_out.exists():
        sys.exit("ERROR: an output file exists; it is never overwritten.")
    for name, (_, want) in rp.FILES.items():
        if want and sha256(src / name) != want:
            sys.exit(f"ERROR: {name} is not the file named in the plan.")
    qrels, topics, texts = rp.read_qrels(src / "qrels.txt"), rp.read_topics(src / "topics.xml"), rp.read_texts(src / "metadata.csv")
    cases = {f"treccovid{r}": covid_round(r, src, qrels, texts) for r in ROUNDS}
    pairs = set()
    for c in cases.values():
        pairs |= counts(c)["pairs"]
    cases["dl21"] = dl21(data_dir)
    rows = []
    for q, d in sorted(pairs, key=lambda x: (int(x[0]), x[1])):
        p, n, cut = rp.make_passage(*texts[d])
        rows.append({"dataset": DATASET, "qid": q, "docid": d, "query": topics[q], "passage": p, "rel": qrels[q, d], "n_words": n, "truncated": cut})
    seen = {}
    for name in SEEN:
        with open(data_dir / "inputs" / name, encoding="utf-8") as f:
            seen.update({(str(p["qid"]), str(p["docid"])): (p["query"], p["passage"]) for p in map(json.loads, f)})
    ask = [r for r in rows if seen.get((r["qid"], r["docid"])) != (r["query"], r["passage"])]
    for p, part in ((out, rows), (ask_out, ask)):
        with open(p, "x", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in part)
    with open(runs_out, "x", encoding="utf-8") as f:
        json.dump(cases, f, indent=0, sort_keys=True)
    for name, c in cases.items():
        k = counts(c)
        print(f"  {name:<11} systems old {k['old']}, new {k['new']}; pool {k['pool']}, holes {k['holes']}, labels from the holes {k['labels']}")
    print(f"{out.name}: {len(rows)} pairs, {len({r['qid'] for r in rows})} topics; cut at {rp.MAX_WORDS} words {sum(r['truncated'] for r in rows)}; in more than one round {sum(len(counts(cases[f'treccovid{r}'])['pairs']) for r in ROUNDS) - len(rows)}")
    print(f"{ask_out.name}: {len(ask)} pairs to be asked, {len(rows) - len(ask)} already graded")
    if args.grades:
        print(f"  grades {dict(sorted(Counter(r['rel'] for r in rows).items()))}")
    print(f"  sha256 {out.name} {sha256(out)}\n  sha256 {ask_out.name} {sha256(ask_out)}\n  sha256 {runs_out.name} {sha256(runs_out)}")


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

    check([n_labels(x) for x in (256, 867, 1478, 328)] == [51, 173, 200, 66], "labels: a fifth of the holes, 200 at most")
    check(all(not set(OLD[r]) & set(NEW[r]) for r in ROUNDS) and [len(OLD[r]) + len(NEW[r]) for r in ROUNDS] == [28, 11, 10], "28, 11 and 10 runs, one kind each")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "inputs").mkdir()
        (d / "runs" / "dl21").mkdir(parents=True)
        (d / "metadata.csv").write_text("cord_uid,title,abstract\n" + "".join(f'd{i},T{i},"{"" if i == 13 else "text of " + str(i)}"\n' for i in range(14)))
        (d / "topics.xml").write_text('<topics><topic number="1"><question>what\n is x</question></topic><topic number="2"><question>y</question></topic></topics>')
        (d / "qrels.txt").write_text("".join(f"{q} 5 d{i} {i % 3}\n" for q in (1, 2) for i in range(14) if i != 12))
        for r in ROUNDS:
            for name in OLD[r] + NEW[r]:
                docs = [12, 13] * 5 if name == "sim_run" else range(1, 11) if name in OLD[r] else range(2, 12)
                with (gzip.open if r == 4 else open)(d / local(r, name), "wt") as f:
                    f.writelines(f"{q} Q0 d{i} 1 {-i} x\n" for q in (1, 2) for i in docs)
        for k, name in enumerate(DL21_FILES):
            (d / "inputs" / name).write_text("".join(json.dumps({"qid": "7", "docid": f"m{i}", "rel": 1}) + "\n" for i in range(k, 9, 2)))
        (d / "inputs" / SEEN[0]).write_text(json.dumps({"qid": "1", "docid": "d2", "query": "what is x", "passage": "T2\ntext of 2"}) + "\n")
        (d / "inputs" / SEEN[1]).write_text(json.dumps({"qid": "2", "docid": "d3", "query": "y", "passage": "another text"}) + "\n")
        for name, docs in (("bm25-a", range(12)), ("d2q-a", range(5, 17))):
            (d / "runs" / "dl21" / f"{name}.txt").write_text("".join(f"{q} Q0 m{i} {k} {-k} x\n" for q in (7, 8) for k, i in enumerate(docs)))
        keep = dict(rp.FILES)
        rp.FILES.update({k: (u, sha256(d / k) if w else None) for k, (u, w) in keep.items()})
        try:
            buf, args = io.StringIO(), argparse.Namespace(src=tmp, data_dir=tmp, grades=False)
            with contextlib.redirect_stdout(buf):
                cmd_build(args)
            rows, cases = [json.loads(x) for x in open(d / "inputs" / PAIRS_NAME)], json.loads((d / "inputs" / RUNS_NAME).read_text())
            check(set(cases) == {"treccovid2", "treccovid3", "treccovid4", "dl21"} and "sim_run" not in cases["treccovid3"] and len(cases["treccovid3"]) == 10, "four cases; a run below 80% is left out")
            check(len(rows) == 22 and "in more than one round 44" in buf.getvalue() and rows[0]["query"] == "what is x", "a pair of several rounds is asked once")
            ask = {(p["qid"], p["docid"]) for p in map(json.loads, open(d / "inputs" / ASK_NAME))}
            check(len(ask) == 21 and ("1", "d2") not in ask and ("2", "d3") in ask, "a pair graded before with the same text is not asked again")
            check(counts(cases["treccovid4"])["holes"] == 2 and cases["treccovid4"]["r4.fusion2"]["top"]["1"] == [f"d{i}" for i in range(1, 11)], "holes are the documents only new runs bring; lists keep the order of the scores")
            check(cases["dl21"]["bm25-a"]["top"] == {"7": [f"m{i}" for i in range(9)]} and cases["dl21"]["d2q-a"]["top"]["7"] == [f"m{i}" for i in range(5, 9)], "dl21: the first ten, without unjudged documents and other topics")
            check("grades" not in buf.getvalue(), "the grades are not printed unless asked for")
            try:
                cmd_build(args)
                check(False, "refuse to overwrite")
            except SystemExit as e:
                check("never overwritten" in str(e), "an existing file is never overwritten")
        finally:
            rp.FILES.clear()
            rp.FILES.update(keep)
    print(f"selftest: {n} checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fetch")
    s.add_argument("--src", required=True)
    s = sub.add_parser("build")
    s.add_argument("--src", required=True)
    s.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
    s.add_argument("--grades", action="store_true", help="also print how many pairs hold each grade")
    sub.add_parser("selftest")
    args = ap.parse_args()
    {"fetch": cmd_fetch, "build": cmd_build, "selftest": lambda _: selftest()}[args.cmd](args)


if __name__ == "__main__":
    main()
