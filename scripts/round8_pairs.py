#!/usr/bin/env python3
"""Round 8: the pair file of DBpedia-Entity v2 (BEIR copy, official test queries).

Five judged entities per query, drawn at random without regard to the assessors' grade, so the share
of relevant pairs is that of the judged pool of a query.  query = the query text; passage = entity
name + newline + short abstract, whitespace collapsed; entities without a name or an abstract are
left out before the draw; passages are cut at 1024 words.  Grades are 0-2 and are stored raw.

Sources, at pinned revisions (CC BY-SA 4.0):
    BeIR/dbpedia-entity        corpus (984 MB) and queries
    BeIR/dbpedia-entity-qrels  test.tsv

    python scripts/round8_pairs.py fetch --src /content/dbpedia
    python scripts/round8_pairs.py build --src /content/dbpedia --out $DATA_DIR/inputs/pairs_dbpedia.jsonl
    python scripts/round8_pairs.py selftest

`build` never overwrites a pair file; it prints the sha256 that goes into the registration.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

DATASET, PER_QUERY, SEED, MAX_WORDS = "dbpedia", 5, 42, 1024
CORPUS_REV, QRELS_REV = "6029bd92b4a912ce92b2b0972999e297f76dbcbc", "c81f61ac54bbd5f162f9dc6ad36e236e2aeb8d82"
QRELS_SHA = "7939c61fa8f0f99c43bd04e2c118bd3d97ec7ee4d67d05c63d14fde103bedc96"
HF = "https://huggingface.co/datasets/BeIR"
FILES = {"corpus.parquet": f"{HF}/dbpedia-entity/resolve/{CORPUS_REV}/corpus/corpus-00000-of-00001.parquet",
         "queries.parquet": f"{HF}/dbpedia-entity/resolve/{CORPUS_REV}/queries/queries-00000-of-00001.parquet",
         "test.tsv": f"{HF}/dbpedia-entity-qrels/resolve/{QRELS_REV}/test.tsv"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_qrels(path: Path) -> dict:
    out = defaultdict(dict)
    with open(path, encoding="utf-8", newline="") as f:
        rows = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(rows)
        for q, d, g in rows:
            out[q][d] = int(float(g))
    return out


def make_passage(title, text) -> tuple | None:
    title, text = " ".join(str(title or "").split()), " ".join(str(text or "").split())
    if not title or not text:
        return None
    n_title, words = len(title.split()), text.split()
    n = n_title + len(words)
    return title + "\n" + " ".join(words[:max(0, MAX_WORDS - n_title)]), n, n > MAX_WORDS


def draw(qrels: dict, queries: dict, docs: dict) -> list:
    """Queries in sorted order, their eligible entities in sorted order, one generator."""
    rng, out = random.Random(SEED), []
    for q in sorted(qrels):
        pool = sorted(d for d in qrels[q] if d in docs)
        if q not in queries or len(pool) < PER_QUERY:
            sys.exit(f"ERROR: query {q} has no text or fewer than {PER_QUERY} eligible entities.")
        for d in sorted(rng.sample(pool, PER_QUERY)):
            p, n, cut = docs[d]
            out.append({"dataset": DATASET, "qid": q, "docid": d, "query": queries[q], "passage": p, "rel": qrels[q][d], "n_words": n, "truncated": cut})
    return out


def cmd_fetch(args) -> None:
    src = Path(args.src)
    src.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        if not (src / name).exists():
            subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(src / (name + ".part")), url], check=True)
            (src / (name + ".part")).rename(src / name)
        print(f"  {name}: sha256 {sha256(src / name)}")
    if sha256(src / "test.tsv") != QRELS_SHA:
        sys.exit("ERROR: test.tsv is not the file named in the plan.")


def cmd_build(args) -> None:
    import pyarrow.compute as pc
    import pyarrow as pa
    import pyarrow.parquet as pq
    src, out = Path(args.src), Path(args.out)
    if out.exists():
        sys.exit(f"ERROR: {out} exists (sha256 {sha256(out)}); a pair file is never overwritten.")
    if sha256(src / "test.tsv") != QRELS_SHA:
        sys.exit("ERROR: test.tsv is not the file named in the plan.")
    qrels = read_qrels(src / "test.tsv")
    queries = {r["_id"]: " ".join(r["text"].split()) for r in pq.read_table(src / "queries.parquet", columns=["_id", "text"]).to_pylist()}
    want = pa.array(sorted({d for q in qrels.values() for d in q}))
    docs, found = {}, 0
    for b in pq.ParquetFile(src / "corpus.parquet").iter_batches(batch_size=50000, columns=["_id", "title", "text"]):
        t = pa.Table.from_batches([b])
        for r in t.filter(pc.is_in(t["_id"], value_set=want)).to_pylist():
            found += 1
            p = make_passage(r["title"], r["text"])
            if p:
                docs[r["_id"]] = p
    rows = draw(qrels, queries, docs)
    keys = {(r["qid"], r["docid"]) for r in rows}
    for f in sorted(out.parent.glob("pairs_*.jsonl")):          # the experiment key has no dataset field
        with open(f, encoding="utf-8") as h:
            if any((str(p["qid"]), str(p["docid"])) in keys for p in map(json.loads, h)):
                sys.exit(f"ERROR: a (qid, docid) of this file is already in {f.name}.")
    with open(out, "x", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    pool, got, n = Counter(g for q in qrels.values() for g in q.values()), Counter(r["rel"] for r in rows), sorted(r["n_words"] for r in rows)
    print(f"{out.name}: {len(rows)} pairs, {len(qrels)} queries, {PER_QUERY} per query, seed {SEED}")
    print(f"  judged entities {len(want)}, in the corpus {found}, with a name and an abstract {len(docs)}")
    print("  grades, judged pool -> drawn: " + "; ".join(f"{g}: {pool[g] / sum(pool.values()):.3f} -> {got[g] / len(rows):.3f}" for g in sorted(pool)))
    print(f"  words per passage: median {n[len(n) // 2]}, 90th percentile {n[int(.9 * len(n))]}, longest {n[-1]}; cut {sum(r['truncated'] for r in rows)}")
    print(f"  sha256 {sha256(out)}")


def selftest() -> None:
    import tempfile
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        sys.exit("SELFTEST needs pyarrow")
    n = 0

    def check(c, label):
        nonlocal n
        if not c:
            sys.exit(f"SELFTEST FAILED: {label}")
        n += 1
        print(f"  ok  {label}")

    check(make_passage(" A  b", "c\n d") == ("A b\nc d", 4, False) and make_passage("A", " ") is None and make_passage(None, "x") is None, "passage: name, newline, abstract; an entity without either is left out")
    p = make_passage("t", "w " * 2000)
    check(len(p[0].split()) == MAX_WORDS and p[1:] == (2001, True), "the cut at 1024 words is flagged and the full length kept")
    global QRELS_SHA
    keep = QRELS_SHA
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        ids = [f"<dbpedia:E{i}>" for i in range(60)]
        pq.write_table(pa.table({"_id": ids, "title": [f"E{i}" for i in range(60)], "text": ["" if i == 0 else f"about {i}" for i in range(60)]}), d / "corpus.parquet")
        pq.write_table(pa.table({"_id": ["Q1", "Q2"], "text": ["one", 'a "quoted" query']}), d / "queries.parquet")
        (d / "test.tsv").write_bytes(("query-id\tcorpus-id\tscore\r\n" + "".join(f"Q{1 + i % 2}\t{e}\t{i % 3}\r\n" for i, e in enumerate(ids))).encode())
        QRELS_SHA = sha256(d / "test.tsv")
        outs = []
        for k in "ab":
            (d / k).mkdir()
            cmd_build(argparse.Namespace(src=str(d), out=str(d / k / "pairs_dbpedia.jsonl")))
            outs.append((d / k / "pairs_dbpedia.jsonl").read_bytes())
        rows = [json.loads(x) for x in outs[0].decode().splitlines()]
        check(outs[0] == outs[1], "two builds are byte-identical")
        check(Counter(r["qid"] for r in rows) == {"Q1": 5, "Q2": 5} and all(r["docid"] != ids[0] and r["rel"] == int(r["docid"][10:-1]) % 3 for r in rows),
              "five per query, the entity without an abstract never drawn, the grade that of the qrels")
        try:
            cmd_build(argparse.Namespace(src=str(d), out=str(d / "a" / "pairs_dbpedia.jsonl")))
            check(False, "overwrite refused")
        except SystemExit as e:
            check("never overwritten" in str(e), "an existing pair file is not overwritten")
    QRELS_SHA = keep
    print(f"selftest: {n} checks passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("fetch", "build"):
        s = sub.add_parser(c)
        s.add_argument("--src", required=True)
        if c == "build":
            s.add_argument("--out", required=True)
    sub.add_parser("selftest")
    a = ap.parse_args()
    {"fetch": cmd_fetch, "build": cmd_build, "selftest": lambda _: selftest()}[a.cmd](a)
