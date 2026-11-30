"""Build the pairs file (query-doc inputs) for collection.

Strategy: take judged pairs from qrels intersected with a candidate ranking, so
every LLM judgment can be compared against a human label.

    # v1 behaviour (unchanged): our own BM25 run file
    python -m src.build_pairs --dataset dl19 --run-file inputs/bm25_dl19.txt \
        --top-k 50 --out data/pairs_dl19.jsonl

    # round 2: official scoreddocs ranking shipped with ir_datasets
    python -m src.build_pairs --dataset dl21 --source scoreddocs \
        --top-k 50 --max-per-query 30 --out data/pairs_dl21.jsonl

    # round 2: qrels-only (ANTIQUE has no candidate ranking)
    python -m src.build_pairs --dataset antique --source qrels \
        --max-per-query 30 --out data/pairs_antique.jsonl

Protocol note (round 1 vs round 2)
----------------------------------
* dl19 / dl20 (round 1) were built from **our own BM25 run file** intersected
  with qrels (``--source runfile``, the default). The *selection* of pairs on
  that path is unchanged, but the output is **not** byte-identical to v1:
  every record now carries ``rel``, and rows are emitted in sorted (qid,
  docid) order rather than dict/set iteration order. Re-running this script
  for dl19/dl20 therefore will NOT reproduce the frozen v1 pairs files — the
  **frozen v1 files stay authoritative** for round-1 data; regenerate only if
  you intend to re-freeze (new SHA256).
* dl21 / dl22 (round 2) use the **official candidate ranking (scoreddocs)**
  that ir_datasets ships with TREC DL: top-k by score per query, then
  intersected with qrels. We do not run our own retriever for v2, so the
  candidate pool is the organisers' and is reproducible from ir_datasets
  alone. If the ``/judged`` subset carries no scoreddocs, the parent dataset
  (``/judged`` stripped) supplies them and we restrict to judged qids.
* antique (round 2) has no usable candidate ranking, so it is **qrels-only**:
  every judged (qid, docid) pair, with a stratified per-query cap
  (``--max-per-query``) to keep the grid affordable.

* treccovid / product23 (round 3, two new corpus families) are **qrels-only**
  like antique, but go through a separate path (``build_new``) because both
  need document-side eligibility rules *before* sampling and neither has a
  ``doc.text`` field:

    treccovid  ir_datasets ``cord19/trec-covid`` (CORD-19 2020-07-16, 50
               topics, grades 0-2).  query = topic **description** (the
               natural-language question; the rubric asks whether the passage
               "answers" the query, and a keyword title cannot be answered);
               passage = title + "\n" + abstract.  Documents with an empty
               abstract are EXCLUDED before sampling (a bare title cannot
               contain an answer, and the assessors were not limited to it).
               The two qrels rows with relevance -1 are dropped.
    product23  TREC 2023 Product Search.  Not in ir_datasets: reads the
               Hugging Face ``corpus-simple.jsonl.gz`` (docid/title/text) and
               the NIST qrels / topics files given on the command line.
               passage = title + "\n" + text.  Title-only products are KEPT
               and flagged (``title_only``): for a product the title is the
               document.  Queries without a grade-3 product are kept
               (selecting queries on the label would condition on the outcome).

  Both: whitespace is collapsed, and a passage longer than ``--max-words``
  (default 1024 whitespace-delimited words, title included) is cut at a word
  boundary and flagged (``truncated``); ``n_words`` stores the length before
  the cut.  The cap was 512 in the first build; 12.9% of the product23 pairs
  were cut, concentrated in the relevant grades, so it was raised to 1024
  before anything was collected.  ``--supersede-stale`` moves a round-3 pairs
  file that was built with another cap to ``superseded_cap<N>/`` next to it
  (never deleted, never overwritten).  ``--exclude-keys-from`` drops any (qid, docid) that already
  exists in an earlier pairs file, because the experiment key
  (model_id, prompt_id, qid, docid, run) carries no dataset name and a reused
  (qid, docid) would be silently skipped by resume and by parse's dedupe.
  ``--allocation equal`` gives every grade the same per-query quota
  (``max_per_query // n_grades``, no redistribution) instead of the
  proportional allocation used so far.

Relevance grades
----------------
Each output record carries ``rel``: the **raw** qrels grade as ir_datasets
reports it. TREC DL is 0-3; **ANTIQUE is 1-4**; **TREC-COVID is 0-2**; Product
Search is 0-3 — grades are stored raw and are deliberately NOT remapped here.
Any collapsing to a binary/4-point scale (and the judge-side fold for the
three-level TREC-COVID scale, src/qrels.py) belongs in analysis, not in the
frozen pairs file.

Determinism
-----------
Queries are sorted by qid and documents by docid before any sampling or
writing (on **all** ``--source`` paths, runfile included), and downsampling
uses ``random.Random(--seed)``. After writing we
print the pair count, the per-grade histogram and the SHA256 of the output
file — that hash is the freeze fingerprint recorded alongside the run.

Self-test (no network, no ir_datasets, synthetic fixtures only):

    python -m src.build_pairs --selftest

Requires: pip install ir_datasets   (not needed for product23 or --selftest)
TREC run file format: qid Q0 docid rank score tag
"""

import argparse
import gzip
import hashlib
import json
import random
import re
from collections import Counter, defaultdict

# ir_datasets is imported lazily (inside the functions that need it) so that
# product23 and --selftest run without it.

DATASETS = {
    "dl19": "msmarco-passage/trec-dl-2019/judged",
    "dl20": "msmarco-passage/trec-dl-2020/judged",
    "dl21": "msmarco-passage-v2/trec-dl-2021/judged",
    "dl22": "msmarco-passage-v2/trec-dl-2022/judged",
    "antique": "antique/test",
    "treccovid": "cord19/trec-covid",
    "product23": None,          # file-based, see load_product23
}

# Datasets built by build_new() (document eligibility + length cap).
NEW_DATASETS = ("treccovid", "product23")
DEFAULT_MAX_WORDS = 1024
ASIN_RE = re.compile(r"^B0[0-9A-Z]{8}$")


def load_run(path, top_k):
    keep = {}
    with open(path) as f:
        for line in f:
            qid, _, docid, rank, *_ = line.split()
            if int(rank) <= top_k:
                keep.setdefault(qid, set()).add(docid)
    return keep


def load_scoreddocs(ds, ds_name, top_k, judged_qids):
    """Top-k docids per query from the official candidate ranking.

    Ranking is by score descending (docid ascending as a deterministic
    tie-break), NOT by the iteration order of scoreddocs_iter. If the
    ``/judged`` subset has no scoreddocs, fall back to the parent dataset and
    restrict to judged qids.
    """
    source_ds = ds
    if not source_ds.has_scoreddocs():
        parent = ds_name[: -len("/judged")] if ds_name.endswith("/judged") else ds_name
        if parent == ds_name:
            raise SystemExit(f"[ERROR] {ds_name} has no scoreddocs and no parent to fall back to")
        print(f"[info] {ds_name} has no scoreddocs; using parent {parent}")
        import ir_datasets
        source_ds = ir_datasets.load(parent)
        if not source_ds.has_scoreddocs():
            raise SystemExit(f"[ERROR] neither {ds_name} nor {parent} provides scoreddocs")

    # Assumption: the /judged variant shares the parent's doc collection, so a
    # docid from the parent's scoreddocs resolves in the /judged docstore.
    best = defaultdict(dict)  # qid -> docid -> highest score seen
    n_dupe = 0
    for sd in source_ds.scoreddocs_iter():
        if sd.query_id not in judged_qids:
            continue
        prev = best[sd.query_id].get(sd.doc_id)
        if prev is None:
            best[sd.query_id][sd.doc_id] = float(sd.score)
        else:
            n_dupe += 1
            best[sd.query_id][sd.doc_id] = max(prev, float(sd.score))
    if n_dupe:
        print(f"[warn] scoreddocs: {n_dupe} repeated (qid, docid) entries "
              f"deduped before top-k (kept highest score)")

    keep = {}
    for qid, scores in best.items():
        scored = sorted(scores.items(), key=lambda t: (-t[1], t[0]))
        keep[qid] = {docid for docid, _ in scored[:top_k]}
    return keep


def stratified_cap(docids, grades, n, rng):
    """Keep <= n docids, allocating proportionally across qrels grades.

    docids must already be sorted; rng consumption is therefore deterministic.
    """
    if len(docids) <= n:
        return list(docids)

    by_grade = defaultdict(list)
    for d in docids:
        by_grade[grades[d]].append(d)

    total = len(docids)
    alloc, remainders = {}, []
    for g in sorted(by_grade):
        exact = n * len(by_grade[g]) / total
        alloc[g] = int(exact)
        remainders.append((exact - int(exact), g))

    # distribute the leftover slots by largest fractional part (grade as tie-break)
    leftover = n - sum(alloc.values())
    for _, g in sorted(remainders, key=lambda t: (-t[0], t[1]))[:leftover]:
        alloc[g] += 1

    kept = []
    for g in sorted(by_grade):
        k = min(alloc[g], len(by_grade[g]))
        if k:
            kept.extend(rng.sample(by_grade[g], k))
    return sorted(kept)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Round 3: treccovid / product23 (new corpus families)
# ---------------------------------------------------------------------------

def norm_ws(text):
    """Collapse every run of whitespace to one space; None -> ''."""
    return " ".join((text or "").split())


def norm_id(x):
    """Canonical string id: integers lose leading zeros, the rest is stripped."""
    x = str(x).strip()
    return str(int(x)) if x.isdigit() else x


def make_passage(title, body, max_words):
    """title + "\n" + body, whitespace-collapsed, cut to max_words words.

    Returns (passage, n_words_before_cut, truncated).  The title counts toward
    the limit and is kept first; the body takes the remaining words.
    """
    t = norm_ws(title).split(" ") if norm_ws(title) else []
    b = norm_ws(body).split(" ") if norm_ws(body) else []
    n_words = len(t) + len(b)
    truncated = max_words is not None and n_words > max_words
    if truncated:
        t = t[:max_words]
        b = b[:max_words - len(t)]
    parts = [" ".join(x) for x in (t, b) if x]
    return "\n".join(parts), n_words, truncated


def cap_check(path, max_words):
    """Does a round-3 pairs file look as make_passage(max_words) leaves it?

    Returns (matches, old_cap): ``matches`` is True when every record has
    min(n_words, max_words) words and the matching ``truncated`` flag;
    ``old_cap`` is the longest truncated passage (the cap the file was built
    with), or None when no record is truncated.
    """
    matches, old_cap = True, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "n_words" not in r or "truncated" not in r:
                raise SystemExit(f"[ERROR] {path}: not a round-3 pairs file "
                                 "(no n_words / truncated field)")
            kept = len(r["passage"].split())
            if r["truncated"]:
                old_cap = max(old_cap or 0, kept)
            if (kept != min(r["n_words"], max_words)
                    or r["truncated"] != (r["n_words"] > max_words)):
                matches = False
    return matches, old_cap


def supersede_stale(paths, max_words):
    """Move pairs files built with another word cap to superseded_cap<N>/.

    A file that already matches ``max_words`` stays (a rebuild reproduces it
    byte for byte).  A file whose name extends a superseded file's stem with
    "_" (its flagship subsample) moves with it.  Nothing is deleted; an
    existing destination aborts the whole call before anything moves.
    Returns the list of (source, destination) moves.
    """
    import os
    import shutil

    present = [p for p in paths if os.path.exists(p)]
    for p in paths:
        if p not in present:
            print(f"[absent] {p}")
    stale = {}
    for p in present:
        ok, old = cap_check(p, max_words)
        if ok:
            print(f"[keep] {p}: matches the {max_words}-word cap")
        else:
            stale[p] = old
    for p in present:                       # subsamples follow their parent
        for parent, old in list(stale.items()):
            stem = os.path.splitext(os.path.basename(parent))[0]
            if (p not in stale and os.path.dirname(p) == os.path.dirname(parent)
                    and os.path.basename(p).startswith(stem + "_")):
                stale[p] = old
    moves = []
    for p in present:
        if p in stale:
            label = stale[p] if stale[p] is not None else "unknown"
            dest = os.path.join(os.path.dirname(p), f"superseded_cap{label}",
                                os.path.basename(p))
            if os.path.exists(dest):
                raise SystemExit(f"[ERROR] {dest} already exists; nothing moved")
            moves.append((p, dest))
    for p, dest in moves:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        digest = sha256_file(p)
        shutil.move(p, dest)
        print(f"[superseded] {p} -> {dest}  (cap {max_words} now; SHA256 {digest})")
    return moves


def equal_cap(docids, grades, n, rng, n_grades):
    """Keep <= n // n_grades docids of every grade (no redistribution).

    Unlike stratified_cap this ALWAYS applies the per-grade quota, also when
    the query has fewer than n judged documents, so that the grade mix of the
    sample does not depend on how deep a query was judged.  docids must be
    sorted; grades are visited in ascending order (deterministic rng use).
    """
    quota = n // n_grades
    by_grade = defaultdict(list)
    for d in docids:
        by_grade[grades[d]].append(d)
    kept = []
    for g in sorted(by_grade):
        k = min(quota, len(by_grade[g]))
        if k:
            kept.extend(rng.sample(by_grade[g], k))
    return sorted(kept)


def load_exclude_keys(paths):
    """(qid, docid) keys of earlier pairs files (see --exclude-keys-from)."""
    keys = set()
    for path in paths or []:
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    keys.add((str(r["qid"]), str(r["docid"])))
    return keys


def load_treccovid(max_words, ds=None):
    """queries / grades / docs for cord19/trec-covid.

    Returns (queries, grades, docs, notes):
      queries  qid -> description (whitespace-collapsed)
      grades   qid -> docid -> raw grade (0-2); rows with relevance < 0 dropped
      docs     docid -> {"passage", "n_words", "truncated", "title_only"}
               for every judged document that is ELIGIBLE (non-empty abstract)
      notes    list of (label, count) lines for the build report
    ``ds`` is injectable for the self-test.
    """
    if ds is None:
        import ir_datasets
        ds = ir_datasets.load(DATASETS["treccovid"])

    queries = {str(q.query_id): norm_ws(q.description) for q in ds.queries_iter()}

    grades = defaultdict(dict)
    n_neg = n_dupe = n_conflict = 0
    for j in ds.qrels_iter():
        g = int(j.relevance)
        if g < 0:
            n_neg += 1
            continue
        qid, docid = str(j.query_id), str(j.doc_id)
        prev = grades[qid].get(docid)
        if prev is None:
            grades[qid][docid] = g
            continue
        n_dupe += 1
        if prev != g:
            n_conflict += 1
            grades[qid][docid] = max(prev, g)

    needed = sorted({d for docs in grades.values() for d in docs})
    found = ds.docs_store().get_many(needed)
    docs, n_missing, n_no_abstract = {}, 0, 0
    for docid in needed:
        doc = found.get(docid)
        if doc is None:
            n_missing += 1
            continue
        if not norm_ws(doc.abstract):
            n_no_abstract += 1
            continue
        passage, n_words, truncated = make_passage(doc.title, doc.abstract, max_words)
        docs[docid] = {"passage": passage, "n_words": n_words,
                       "truncated": truncated, "title_only": False}
    notes = [
        ("qrels rows dropped (relevance < 0)", n_neg),
        ("qrels duplicate (qid, docid) rows", n_dupe),
        ("  of which conflicting grades (kept max)", n_conflict),
        ("judged documents (distinct)", len(needed)),
        ("  not found in the docstore (excluded)", n_missing),
        ("  empty abstract (excluded)", n_no_abstract),
        ("  eligible", len(docs)),
    ]
    return queries, grades, docs, notes


def load_product23(corpus_path, qrels_path, topics_path, max_words):
    """queries / grades / docs for TREC 2023 Product Search (local files).

    corpus  : corpus-simple.jsonl.gz from the Hugging Face dataset
              trec-product-search/product-search-corpus, one JSON object per
              line with docid / title / text (.gz or plain).
    qrels   : NIST 2023-product-qrels.txt, ``qid 0 docid grade``.
    topics  : NIST 2023-test-queries.tsv, ``qid<TAB>query``.
    Same return shape as load_treccovid.  A product with an empty text is
    KEPT (title_only=True); a product with neither title nor text is excluded.
    """
    queries = {}
    with open(topics_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            qid, _, text = line.partition("\t")
            queries[norm_id(qid)] = norm_ws(text)

    grades = defaultdict(dict)
    n_neg = n_dupe = n_conflict = 0
    with open(qrels_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 4:
                raise SystemExit(f"[ERROR] malformed qrels line in {qrels_path}: {line!r}")
            qid, docid, g = norm_id(parts[0]), norm_id(parts[2]), int(parts[3])
            if g < 0:
                n_neg += 1
                continue
            prev = grades[qid].get(docid)
            if prev is None:
                grades[qid][docid] = g
                continue
            n_dupe += 1
            if prev != g:
                n_conflict += 1
                grades[qid][docid] = max(prev, g)

    needed = {d for docs in grades.values() for d in docs}
    docs, n_empty, n_title_only, n_corpus = {}, 0, 0, 0
    opener = gzip.open if str(corpus_path).endswith(".gz") else open
    with opener(corpus_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n_corpus += 1
            o = json.loads(line)
            docid = norm_id(o["docid"])
            if docid not in needed or docid in docs:
                continue
            title, text = norm_ws(o.get("title")), norm_ws(o.get("text"))
            if not title and not text:
                n_empty += 1
                continue
            passage, n_words, truncated = make_passage(title, text, max_words)
            title_only = not text
            n_title_only += title_only
            docs[docid] = {"passage": passage, "n_words": n_words,
                           "truncated": truncated, "title_only": title_only}
    n_asin = sum(1 for q in grades if ASIN_RE.match(queries.get(q, "")))
    notes = [
        ("corpus records read", n_corpus),
        ("qrels rows dropped (grade < 0)", n_neg),
        ("qrels duplicate (qid, docid) rows", n_dupe),
        ("  of which conflicting grades (kept max)", n_conflict),
        ("judged queries", len(grades)),
        ("  without topic text (dropped)", sum(1 for q in grades if q not in queries)),
        ("  whose text is a bare ASIN (WARNING if > 0)", n_asin),
        ("judged documents (distinct)", len(needed)),
        ("  not found in the corpus (excluded)", len(needed) - len(docs) - n_empty),
        ("  empty title and text (excluded)", n_empty),
        ("  eligible", len(docs)),
        ("    of which title-only (kept, flagged)", n_title_only),
    ]
    return queries, grades, docs, notes


def quantile(sorted_vals, q):
    """Nearest-rank quantile of an ascending list (no numpy dependency)."""
    if not sorted_vals:
        return float("nan")
    k = max(0, min(len(sorted_vals) - 1, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[k]


def build_new(dataset, queries, grades, docs, notes, *, max_per_query,
              allocation, seed, exclude, out_path, max_words):
    """Sample and write a round-3 pairs file; print the freeze report.

    Order of operations (fixed): eligibility -> key-collision exclusion ->
    per-query cap (sorted qid, sorted docid, one rng) -> write.
    """
    all_grades = sorted({g for per_q in grades.values() for g in per_q.values()})
    rng = random.Random(seed)

    pool_hist, hist = Counter(), Counter()
    n = n_trunc = n_title_only = n_collide = n_q = 0
    lengths = []
    with open(out_path, "w") as out:
        for qid in sorted(grades):                      # deterministic query order
            if qid not in queries:
                continue
            qgrades = grades[qid]
            docids = sorted(d for d in qgrades if d in docs)
            clean = [d for d in docids if (qid, d) not in exclude]
            n_collide += len(docids) - len(clean)
            docids = clean
            for d in docids:
                pool_hist[qgrades[d]] += 1
            if max_per_query is not None:
                if allocation == "equal":
                    docids = equal_cap(docids, qgrades, max_per_query, rng,
                                       len(all_grades))
                else:
                    docids = stratified_cap(docids, qgrades, max_per_query, rng)
            if docids:
                n_q += 1
            for docid in docids:
                d = docs[docid]
                out.write(json.dumps({
                    "dataset": dataset,
                    "qid": qid,
                    "docid": docid,
                    "query": queries[qid],
                    "passage": d["passage"],
                    "rel": qgrades[docid],
                    "n_words": d["n_words"],
                    "truncated": d["truncated"],
                    "title_only": d["title_only"],
                }, ensure_ascii=False) + "\n")
                hist[qgrades[docid]] += 1
                lengths.append(d["n_words"])
                n_trunc += d["truncated"]
                n_title_only += d["title_only"]
                n += 1

    lengths.sort()
    pool_n = sum(pool_hist.values())
    print(f"Wrote {n} judged pairs -> {out_path}")
    print(f"  dataset={dataset} source=qrels allocation={allocation} "
          f"max_per_query={max_per_query} seed={seed} max_words={max_words}")
    for label, count in notes:
        print(f"  {label}: {count}")
    print(f"  (qid, docid) keys already used by earlier pairs files "
          f"(excluded): {n_collide}")
    print(f"  queries with at least one pair: {n_q}")
    print("  grade histogram (raw qrels grades)   eligible pool -> sample:")
    for g in all_grades:
        pshare = pool_hist[g] / pool_n if pool_n else float("nan")
        sshare = hist[g] / n if n else float("nan")
        print(f"    rel={g}: {pool_hist[g]:>7} ({pshare:6.1%}) -> "
              f"{hist[g]:>6} ({sshare:6.1%})")
    if n:
        mean_pool = sum(g * c for g, c in pool_hist.items()) / pool_n
        mean_s = sum(g * c for g, c in hist.items()) / n
        print(f"  mean raw grade: eligible pool {mean_pool:.4f} -> sample {mean_s:.4f}")
        print(f"  passage length in words before the cut (sample): "
              f"p50={quantile(lengths, .5)} p90={quantile(lengths, .9)} "
              f"p99={quantile(lengths, .99)} max={lengths[-1]} "
              f"mean={sum(lengths) / n:.1f}")
        print(f"  truncated at {max_words} words: {n_trunc} ({n_trunc / n:.1%})")
        print(f"  title-only passages: {n_title_only} ({n_title_only / n:.1%})")
    print(f"  SHA256: {sha256_file(out_path)}")
    return n


# ---------------------------------------------------------------------------
# Self-test (synthetic fixtures; no network, no ir_datasets)
# ---------------------------------------------------------------------------

def selftest():
    import contextlib
    import io
    import os
    import tempfile
    from collections import namedtuple

    def check(cond, label):
        print(f"  [{'ok' if cond else 'FAIL'}] {label}")
        if not cond:
            raise SystemExit(f"SELFTEST FAILED: {label}")

    def quiet(fn, *a, **k):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = fn(*a, **k)
        return r, buf.getvalue()

    print("build_pairs selftest")

    # -- make_passage --------------------------------------------------------
    p, n, t = make_passage("  A   title ", "one two\nthree\t four", 512)
    check((p, n, t) == ("A title\none two three four", 6, False), "make_passage joins and collapses whitespace")
    p, n, t = make_passage("T1 T2", " ".join(f"w{i}" for i in range(10)), 5)
    check((p, n, t) == ("T1 T2\nw0 w1 w2", 12, True), "make_passage cuts at max_words, title first")
    p, n, t = make_passage("only title", "", 512)
    check((p, n, t) == ("only title", 2, False), "make_passage with empty body has no trailing newline")
    p, n, t = make_passage("a b c d", "e f", 3)
    check((p, n, t) == ("a b c", 6, True), "make_passage cuts an over-long title")

    # -- legacy stratified_cap must not move (golden, seed 42) ---------------
    docids = [f"d{i:02d}" for i in range(20)]
    g = {d: (0 if i < 12 else 1 if i < 17 else 2) for i, d in enumerate(docids)}
    got = stratified_cap(docids, g, 10, random.Random(42))
    check(Counter(g[d] for d in got) == Counter({0: 6, 1: 3, 2: 1}),
          "stratified_cap proportional allocation 12/5/3 -> 6/3/1")  # 6.0, 2.5, 1.5: one spare slot, tie on the fraction goes to the lower grade
    check(got == stratified_cap(docids, g, 10, random.Random(42)), "stratified_cap deterministic")
    check(stratified_cap(docids[:7], g, 10, random.Random(1)) == docids[:7],
          "stratified_cap returns everything when under the cap")

    # -- equal_cap -----------------------------------------------------------
    got = equal_cap(docids, g, 12, random.Random(42), 4)
    check(Counter(g[d] for d in got) == Counter({0: 3, 1: 3, 2: 3}), "equal_cap quota 12//4=3 per grade, absent grade not refilled")
    g2 = {d: (0 if i < 19 else 3) for i, d in enumerate(docids)}
    got = equal_cap(docids, g2, 12, random.Random(42), 4)
    check(Counter(g2[d] for d in got) == Counter({0: 3, 3: 1}), "equal_cap takes what exists for a short grade")
    got = equal_cap(docids, g, 16, random.Random(42), 4)
    check(Counter(g[d] for d in got) == Counter({0: 4, 1: 4, 2: 3}), "equal_cap quota 16//4=4 per grade (the round-3 product23 setting)")

    with tempfile.TemporaryDirectory() as tmp:
        # -- product23 fixtures ---------------------------------------------
        corpus = os.path.join(tmp, "corpus-simple.jsonl.gz")
        qrels = os.path.join(tmp, "qrels.txt")
        topics = os.path.join(tmp, "topics.tsv")
        rows = []
        for i in range(1, 61):
            text = "" if i % 10 == 0 else " ".join(["word"] * {7: 1100, 8: 600}.get(i, 20))
            rows.append({"docid": i, "title": f"Product {i}", "text": text})
        rows.append({"docid": 99, "title": "", "text": ""})          # empty -> excluded
        with gzip.open(corpus, "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        with open(topics, "w", encoding="utf-8") as f:
            f.write("100\tred running shoe\n101\tB0ABCDEFGH\n102\tglass  teapot\n")
        with open(qrels, "w", encoding="utf-8") as f:
            for i in range(1, 31):                                   # q100: 30 docs
                f.write(f"100 0 {i} {0 if i <= 20 else 1 if i <= 26 else 2 if i <= 29 else 3}\n")
            for i in range(31, 61):                                  # q102: no grade 3
                f.write(f"102 0 {i} {0 if i <= 50 else 1 if i <= 56 else 2}\n")
            f.write("102 0 99 2\n102 0 12345 1\n")                   # empty doc, missing doc
            f.write("102 0 031 1\n")                                 # duplicate (leading zero), conflicting grade

        def build(alloc, mpq, exclude=frozenset(), name="out.jsonl", cap=DEFAULT_MAX_WORDS):
            q, gr, dc, notes = load_product23(corpus, qrels, topics, cap)
            out = os.path.join(tmp, name)
            (n_out, text) = quiet(build_new, "product23", q, gr, dc, notes,
                                  max_per_query=mpq, allocation=alloc, seed=42,
                                  exclude=exclude, out_path=out, max_words=cap)
            return [json.loads(l) for l in open(out)], text, sha256_file(out)

        recs, text, sha_a = build("proportional", 10)
        check(len(recs) == 20 and {r["qid"] for r in recs} == {"100", "102"}, "product23 proportional: 10 per query, 2 queries")
        check(Counter(r["rel"] for r in recs if r["qid"] == "100") == Counter({0: 7, 1: 2, 2: 1}),
              "product23 proportional keeps the grade mix (20/6/3/1 -> 7/2/1/0)")
        check(all(set(r) == {"dataset", "qid", "docid", "query", "passage", "rel",
                             "n_words", "truncated", "title_only"} for r in recs), "record schema")
        check(all(isinstance(r["docid"], str) and isinstance(r["qid"], str) for r in recs), "ids are strings")
        check(recs == sorted(recs, key=lambda r: (r["qid"], r["docid"])), "rows sorted by (qid, docid)")
        check("conflicting grades (kept max): 1" in text, "duplicate qrels row with leading-zero docid resolved to max")
        check("empty title and text (excluded): 1" in text and "not found in the corpus (excluded): 1" in text,
              "empty and missing documents excluded and counted")
        check("bare ASIN (WARNING if > 0): 0" in text, "unjudged ASIN topic is not counted")
        _, _, sha_b = build("proportional", 10)
        check(sha_a == sha_b, "same seed -> same SHA256")

        recs, text, _ = build("equal", 16)
        check(Counter(r["rel"] for r in recs if r["qid"] == "100") == Counter({0: 4, 1: 4, 2: 3, 3: 1}),
              "product23 equal, cap 16: 4 per grade, short grade takes what exists")
        check(Counter(r["rel"] for r in recs if r["qid"] == "102") == Counter({0: 4, 1: 4, 2: 4}),
              "product23 equal, cap 16: query without grade 3 is kept")
        recs_all, _, _ = build("proportional", None)
        by = {r["docid"]: r for r in recs_all}
        check(DEFAULT_MAX_WORDS == 1024, "round-3 word cap is 1024")
        check(by["7"]["truncated"] and by["7"]["n_words"] == 1102 and len(by["7"]["passage"].split()) == 1024,
              "long product cut to 1024 words and flagged")
        check(not by["8"]["truncated"] and by["8"]["n_words"] == 602 and len(by["8"]["passage"].split()) == 602,
              "a 602-word product is whole under the 1024-word cap")
        recs_512, _, _ = build("proportional", None, name="cap512.jsonl", cap=512)
        by512 = {r["docid"]: r for r in recs_512}
        check([r["docid"] for r in recs_512] == [r["docid"] for r in recs_all]
              and by512["8"]["truncated"] and len(by512["8"]["passage"].split()) == 512
              and all(by512[d] == by[d] for d in by if d not in ("7", "8")),
              "the cap changes only the over-long passages, not which pairs are sampled")
        check(by["10"]["title_only"] and by["10"]["passage"] == "Product 10", "title-only product kept and flagged")
        check(by["31"]["rel"] == 1 and by["31"]["query"] == "glass teapot", "max grade kept; query whitespace collapsed")
        check("99" not in by and "12345" not in by, "ineligible documents never sampled")

        recs_ex, text, _ = build("proportional", None, exclude={("100", "1"), ("100", "2")})
        check(len(recs_ex) == len(recs_all) - 2 and "(excluded): 2" in text, "--exclude-keys-from removes colliding keys")

        # -- supersede_stale -------------------------------------------------
        import shutil
        inp = os.path.join(tmp, "inputs")
        os.makedirs(inp)
        main_f = os.path.join(inp, "pairs_product23.jsonl")
        sub_f = os.path.join(inp, "pairs_product23_flagship40.jsonl")
        other_f = os.path.join(inp, "pairs_treccovid.jsonl")
        shutil.copy(os.path.join(tmp, "cap512.jsonl"), main_f)
        with open(sub_f, "w") as f:                      # a subsample without any long passage
            f.writelines(json.dumps(r) + "\n" for r in recs_512 if r["docid"] in ("1", "2"))
        check(cap_check(main_f, 512) == (True, 512) and cap_check(main_f, 1024) == (False, 512),
              "cap_check recognises the cap a file was built with")
        check(cap_check(sub_f, 1024) == (True, None), "a file without long passages matches any larger cap")
        sha_main = sha256_file(main_f)
        moves, _ = quiet(supersede_stale, [main_f, sub_f, other_f], 1024)
        old_dir = os.path.join(inp, "superseded_cap512")
        check([d for _, d in moves] == [os.path.join(old_dir, os.path.basename(x)) for x in (main_f, sub_f)]
              and not os.path.exists(main_f) and not os.path.exists(sub_f),
              "cap-512 file and its flagship subsample move to superseded_cap512/")
        check(sha256_file(os.path.join(old_dir, "pairs_product23.jsonl")) == sha_main, "moved file is byte-identical")
        shutil.copy(os.path.join(tmp, "out.jsonl"), main_f)          # the cap-1024 build
        moves, _ = quiet(supersede_stale, [main_f, sub_f], 1024)
        check(moves == [] and os.path.exists(main_f), "a file that matches the current cap stays in place")
        shutil.copy(os.path.join(tmp, "cap512.jsonl"), main_f)
        try:
            quiet(supersede_stale, [main_f], 1024)
            refused = False
        except SystemExit:
            refused = True
        check(refused and sha256_file(main_f) == sha_main, "an existing destination is never overwritten")

        # -- treccovid with an injected fake dataset -------------------------
        Q = namedtuple("Q", "query_id title description narrative")
        J = namedtuple("J", "query_id doc_id relevance iteration")
        D = namedtuple("D", "doc_id title doi date abstract")

        class Store:
            def __init__(self, docs):
                self.docs = docs

            def get_many(self, ids):
                return {i: self.docs[i] for i in ids if i in self.docs}

        class FakeDS:
            def queries_iter(self):
                return iter([Q("1", "coronavirus origin", "what is the origin\n of COVID-19", "n")])

            def qrels_iter(self):
                rows = [J("1", f"c{i:02d}", 0 if i < 12 else 1 if i < 16 else 2, "1") for i in range(20)]
                rows += [J("1", "c00", -1, "2"), J("1", "noabs", 2, "1"), J("1", "gone", 1, "1")]
                return iter(rows)

            def docs_store(self):
                docs = {f"c{i:02d}": D(f"c{i:02d}", f"Title {i}", "", "", f"abstract text {i}") for i in range(20)}
                docs["noabs"] = D("noabs", "Title only", "", "", "  ")
                return Store(docs)

        q, gr, dc, notes = load_treccovid(DEFAULT_MAX_WORDS, ds=FakeDS())
        out = os.path.join(tmp, "tc.jsonl")
        _, text = quiet(build_new, "treccovid", q, gr, dc, notes, max_per_query=10,
                        allocation="proportional", seed=42, exclude=frozenset(),
                        out_path=out, max_words=DEFAULT_MAX_WORDS)
        recs = [json.loads(l) for l in open(out)]
        check(len(recs) == 10 and Counter(r["rel"] for r in recs) == Counter({0: 6, 1: 2, 2: 2}),
              "treccovid proportional 12/4/4 -> 6/2/2")
        check(recs[0]["query"] == "what is the origin of COVID-19", "treccovid query = description, whitespace collapsed")
        check(all(r["passage"].startswith("Title ") and "\nabstract text" in r["passage"] for r in recs),
              "treccovid passage = title + newline + abstract")
        check("dropped (relevance < 0): 1" in text and "empty abstract (excluded): 1" in text
              and "not found in the docstore (excluded): 1" in text, "treccovid -1 / empty abstract / missing doc handled")
        check(gr["1"]["c00"] == 0, "a -1 row does not overwrite a valid grade")

    print("SELFTEST OK")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--selftest", action="store_true",
                    help="run the synthetic self-test and exit")
    ap.add_argument("--source", choices=["runfile", "scoreddocs", "qrels"],
                    default="runfile",
                    help="candidate pool: our run file (v1 default), the official "
                         "scoreddocs ranking, or all judged pairs")
    ap.add_argument("--run-file", help="required for --source runfile")
    ap.add_argument("--top-k", type=int, default=50,
                    help="top-k per query for runfile/scoreddocs (ignored for qrels)")
    ap.add_argument("--max-per-query", type=int, default=None,
                    help="cap judged pairs per query, stratified by qrels grade")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out")
    # round 3 (treccovid / product23) only
    ap.add_argument("--allocation", choices=["proportional", "equal"],
                    default="proportional",
                    help="per-query cap: proportional to the grade mix (default, "
                         "as for antique) or the same quota for every grade")
    ap.add_argument("--max-words", type=int, default=DEFAULT_MAX_WORDS,
                    help="passage length cap in whitespace-delimited words")
    ap.add_argument("--exclude-keys-from", nargs="*", default=[], metavar="JSONL",
                    help="earlier pairs files; their (qid, docid) keys are excluded")
    ap.add_argument("--supersede-stale", nargs="+", metavar="JSONL",
                    help="move the given round-3 pairs files that were built with "
                         "a word cap other than --max-words to superseded_cap<N>/ "
                         "and exit (nothing is deleted)")
    ap.add_argument("--corpus", help="product23: corpus-simple.jsonl.gz")
    ap.add_argument("--qrels-file", help="product23: NIST qrels file")
    ap.add_argument("--topics-file", help="product23: NIST topics tsv")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if args.supersede_stale:
        supersede_stale(args.supersede_stale, args.max_words)
        return
    if not args.dataset or not args.out:
        ap.error("--dataset and --out are required")

    if args.dataset in NEW_DATASETS:
        if args.source != "qrels":
            ap.error(f"{args.dataset} is qrels-only: pass --source qrels")
        if args.dataset == "product23":
            if not (args.corpus and args.qrels_file and args.topics_file):
                ap.error("product23 needs --corpus, --qrels-file and --topics-file")
            loaded = load_product23(args.corpus, args.qrels_file,
                                    args.topics_file, args.max_words)
        else:
            loaded = load_treccovid(args.max_words)
        build_new(args.dataset, *loaded, max_per_query=args.max_per_query,
                  allocation=args.allocation, seed=args.seed,
                  exclude=load_exclude_keys(args.exclude_keys_from),
                  out_path=args.out, max_words=args.max_words)
        return

    # ---- dl19 / dl20 / dl21 / dl22 / antique: unchanged path -----------------
    if (args.allocation != "proportional" or args.exclude_keys_from
            or args.max_words != DEFAULT_MAX_WORDS):
        ap.error("--allocation / --max-words / --exclude-keys-from apply to "
                 f"{', '.join(NEW_DATASETS)} only")
    if args.source == "runfile" and not args.run_file:
        ap.error("--run-file is required with --source runfile")

    import ir_datasets
    ds_name = DATASETS[args.dataset]
    ds = ir_datasets.load(ds_name)
    queries = {q.query_id: q.text for q in ds.queries_iter()}

    # (qid, docid) -> raw relevance grade. Duplicate qrels entries are counted;
    # a duplicate with a *different* grade resolves to max() (deterministic).
    grades = defaultdict(dict)
    n_qrels_dupe = 0
    n_qrels_conflict = 0
    for j in ds.qrels_iter():
        g = int(j.relevance)
        prev = grades[j.query_id].get(j.doc_id)
        if prev is None:
            grades[j.query_id][j.doc_id] = g
            continue
        n_qrels_dupe += 1
        if prev != g:
            n_qrels_conflict += 1
            grades[j.query_id][j.doc_id] = max(prev, g)
    if n_qrels_conflict:
        print(f"[warn] qrels: {n_qrels_conflict} duplicate (qid, docid) entries "
              f"with CONFLICTING grades — kept max grade")

    if args.source == "runfile":
        cand = load_run(args.run_file, args.top_k)
    elif args.source == "scoreddocs":
        cand = load_scoreddocs(ds, ds_name, args.top_k, set(grades))
    else:  # qrels
        cand = {qid: set(docs) for qid, docs in grades.items()}

    docstore = ds.docs_store()
    rng = random.Random(args.seed)

    n = 0
    hist = Counter()
    with open(args.out, "w") as out:
        for qid in sorted(cand):                       # deterministic query order
            if qid not in queries:
                continue
            qgrades = grades.get(qid, {})
            docids = sorted(d for d in cand[qid] if d in qgrades)  # judged only
            if args.max_per_query is not None:
                docids = stratified_cap(docids, qgrades, args.max_per_query, rng)
            for docid in docids:
                try:
                    doc = docstore.get(docid)
                except Exception as e:  # noqa: BLE001
                    raise SystemExit(
                        f"[ERROR] docid {docid!r} (qid {qid!r}) not found in the "
                        f"docstore of {ds_name}: {type(e).__name__}: {e}"
                    )
                out.write(json.dumps({
                    "dataset": args.dataset,
                    "qid": qid,
                    "docid": docid,
                    "query": queries[qid],
                    "passage": doc.text,
                    "rel": qgrades[docid],
                }, ensure_ascii=False) + "\n")
                hist[qgrades[docid]] += 1
                n += 1

    print(f"Wrote {n} judged pairs -> {args.out}")
    print(f"  source={args.source} top_k={args.top_k} "
          f"max_per_query={args.max_per_query} seed={args.seed}")
    print(f"  qrels duplicate (qid, docid) entries: {n_qrels_dupe} "
          f"({n_qrels_conflict} with conflicting grades, resolved to max)")
    print("  grade histogram (raw qrels grades):")
    for g in sorted(hist):
        print(f"    rel={g}: {hist[g]}")
    print(f"  SHA256: {sha256_file(args.out)}")


if __name__ == "__main__":
    main()
