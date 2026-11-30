"""Multi-dataset qrels loading, grade normalisation, and the dl22 seal.

This module is the single source of truth for turning human relevance
judgments into the 4-point scale the LLM judge rubric uses.

ir_datasets ids
---------------
    dl19     msmarco-passage/trec-dl-2019/judged      grades 0-3   (round 1)
    dl20     msmarco-passage/trec-dl-2020/judged      grades 0-3   (round 1)
    dl21     msmarco-passage-v2/trec-dl-2021/judged   grades 0-3   (round 2)
    dl22     msmarco-passage-v2/trec-dl-2022/judged   grades 0-3   (round 2)
    antique  antique/test                             grades 1-4   (round 2)
    treccovid  cord19/trec-covid                      grades 0-2   (round 3)
    product23  TREC 2023 Product Search (NIST file)   grades 0-3   (round 3)

ANTIQUE GRADE MAPPING  (read this before using ANTIQUE numbers anywhere)
------------------------------------------------------------------------
ANTIQUE ships **raw 1-4** relevance grades, while TREC DL ships 0-3 and our
judge rubric (config/prompts.yaml) emits 0-3.  ``load_qrels`` maps ANTIQUE to
the common scale by **subtracting 1**:

    0-3 grade = raw ANTIQUE grade - 1        (1->0, 2->1, 3->2, 4->3)

Why this mapping and why it is safe:

* Linear-weighted Cohen's kappa needs judge and human on **one common
  4-point scale**; comparing a 0-3 judge against a 1-4 human would inflate
  every disagreement by a constant offset and make kappa meaningless.
* The map ``g -> g - 1`` is **affine and strictly order-preserving**, so it
  changes neither the ordering of documents nor the *shape* of the grade
  distribution.
* Linear-weighted kappa depends on the grades only through the pairwise
  distances ``|i - j|`` and the marginal distributions, both of which are
  **invariant** under a common shift of the two rating scales.  Applying the
  same shift to the human side that the rubric already implies for the judge
  side therefore leaves the weighted kappa unchanged relative to any other
  order-preserving affine alignment of the two scales.
* This is a *presentation* alignment, not a semantic claim: ANTIQUE's grade 1
  ("not relevant / off-topic") is treated as the analogue of TREC DL's 0.
  Anything downstream that needs the raw ANTIQUE grade must read the ``rel``
  field on the round-2 pairs files, which stores grades **unmapped** (see
  src/build_pairs.py).

The mapping is applied **only** to ANTIQUE; every other dataset is passed
through unchanged.

TREC-COVID: A THREE-LEVEL HUMAN SCALE  (round 3)
------------------------------------------------
TREC-COVID assessors used three levels (2 = relevant: the article answers
the question; 1 = partially relevant: it answers part of it; 0 = not
relevant, which includes on-topic articles without an answer).  The judge
rubric has four.  The human grades are passed through unchanged (0-2) and
the **judge** score is folded onto 0-2 in analysis (never at collection
time; raw/ always holds the 0-3 score).  Two folds are registered *before*
collection (``JUDGE_FOLD``):

    primary   judge 0,1 -> 0   2 -> 1   3 -> 2
              follows the wording: rubric 1 ("related but does not answer")
              is TREC-COVID's 0; rubric 2 ("has some answer") is "partially
              relevant"; rubric 3 ("contains the exact answer") is "relevant".
    robust    judge 0 -> 0   1,2 -> 1   3 -> 2
              the other order-preserving 4-to-3 fold that keeps the top level
              apart: "related" counts as partially relevant.

``robust`` is pointwise >= ``primary``, so a judge's offset under ``robust``
is never below its offset under ``primary``: a lenient verdict cannot flip,
a strict one can.  Every TREC-COVID number must say which fold it uses.
Rows with relevance -1 (two in the official file) are dropped.

Product Search is not in ir_datasets: its grades (0-3, used as is) are read
from the NIST qrels file, ``$PRODUCT23_QRELS`` or
``$DATA_DIR/inputs/product23/2023-product-qrels.txt``.

Sealed holdout
--------------
``dl22`` is a SEALED holdout.  No kappa or any other judge-vs-human agreement
metric may be computed on dl22 until the round-2 correction predictions are
committed.  Distribution preflight (score histograms, Delta, D(l)) is BLIND
and therefore allowed on dl22.  Call :func:`assert_not_sealed` before any
agreement computation; the only override is an explicit ``--unseal-dl22``
flag threaded through from the CLI.
"""

from __future__ import annotations

import sys

# ir_datasets identifiers, keyed by our short dataset name (as stored in the
# ``dataset`` column of derived/judgments.parquet).
DATASETS: dict[str, str] = {
    "dl19": "msmarco-passage/trec-dl-2019/judged",
    "dl20": "msmarco-passage/trec-dl-2020/judged",
    "dl21": "msmarco-passage-v2/trec-dl-2021/judged",
    "dl22": "msmarco-passage-v2/trec-dl-2022/judged",
    "antique": "antique/test",
    "treccovid": "cord19/trec-covid",
    "product23": None,          # file-based, see _load_product23
}

ROUND1 = ("dl19", "dl20")
ROUND2 = ("dl21", "dl22", "antique")
ROUND3 = ("treccovid", "product23")

# Datasets whose *raw* grades are 1-4 and are shifted down by 1 (see module
# docstring).  Everything not listed here is assumed to already be 0-3.
GRADE_OFFSET: dict[str, int] = {
    "antique": -1,
}

# Top human grade after GRADE_OFFSET, where it is not 3.
HUMAN_MAX: dict[str, int] = {
    "treccovid": 2,
}

# Datasets whose qrels carry negative (invalid) grades that are dropped.
DROP_NEGATIVE: frozenset[str] = frozenset({"treccovid"})

# Judge-side folds for datasets with fewer than four human levels: index =
# raw judge score 0-3, value = folded score.  Registered before collection;
# see the module docstring.  Never edit an existing fold — add a new name.
JUDGE_FOLD: dict[str, dict[str, tuple[int, int, int, int]]] = {
    "treccovid": {
        "primary": (0, 0, 1, 2),
        "robust": (0, 1, 1, 2),
    },
}
FOLD_NAMES = ("primary", "robust")

# Sealed holdout: no agreement metric until correction predictions are frozen.
SEALED: frozenset[str] = frozenset({"dl22"})

SEAL_MESSAGE = """
================================================================================
  PROTOCOL VIOLATION BLOCKED - dl22 IS A SEALED HOLDOUT
================================================================================
  You asked for a judge-vs-human agreement metric (kappa or equivalent) on a
  dataset list that includes dl22:

      requested datasets : {requested}
      sealed             : {sealed}

  dl22 stays sealed until the round-2 correction predictions are COMMITTED to
  paper/PREDICTIONS.md.  Looking at dl22 kappa before that destroys the blind
  status of every round-2 prediction and cannot be undone.

  Allowed on dl22 right now:
      - scripts/preflight_distributions.py  (blind: distributions, Delta, D)

  Not allowed on dl22 right now:
      - src/metrics.py agreement_table / scripts/validate_model.py
      - anything reporting kappa, accuracy, or correlation against qrels

  If (and only if) the correction predictions are already committed, re-run
  with the explicit override flag:  --unseal-dl22
================================================================================
"""


def assert_not_sealed(datasets, unseal: bool = False) -> None:
    """Abort loudly if a sealed dataset is about to be used for agreement.

    Call this immediately before ANY kappa / agreement computation, never
    before a purely distributional (blind) computation.

    Args:
        datasets: iterable of short dataset names.
        unseal:   True only when the operator passed ``--unseal-dl22``.
    """
    requested = [str(d) for d in datasets]
    hit = sorted(set(requested) & set(SEALED))
    if not hit:
        return
    if unseal:
        print(
            "[UNSEALED] dl22 agreement metrics enabled via --unseal-dl22. "
            "This is only legitimate if round-2 correction predictions are "
            "already committed to paper/PREDICTIONS.md.",
            file=sys.stderr,
        )
        return
    sys.exit(
        SEAL_MESSAGE.format(
            requested=",".join(requested) or "(none)",
            sealed=",".join(sorted(SEALED)),
        )
    )


def parse_datasets(spec: str) -> list[str]:
    """Parse a ``--datasets`` comma list, validating every name."""
    names = [s.strip() for s in str(spec).split(",") if s.strip()]
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        sys.exit(
            f"ERROR: unknown dataset(s) {unknown}. "
            f"Known: {sorted(DATASETS)}"
        )
    if not names:
        sys.exit("ERROR: --datasets is empty.")
    # de-duplicate, preserve order
    seen, out = set(), []
    for n in names:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def judge_fold(datasets, fold: str = "primary"):
    """The judge-score fold shared by ``datasets``, or None (no fold).

    Aborts if folded and unfolded datasets (or two different folds) are mixed
    in one call: scores on different scales must not be pooled.
    """
    if fold not in FOLD_NAMES:
        sys.exit(f"ERROR: unknown fold '{fold}'. Known: {list(FOLD_NAMES)}")
    maps = {name: JUDGE_FOLD.get(name, {}).get(fold) for name in datasets}
    distinct = set(maps.values())
    if len(distinct) > 1:
        sys.exit(
            "ERROR: datasets on different scales cannot be pooled in one call: "
            + ", ".join(f"{n} -> {'no fold' if m is None else m}"
                        for n, m in maps.items())
            + ". Run them separately."
        )
    return distinct.pop() if distinct else None


def apply_judge_fold(df, datasets, fold: str = "primary"):
    """Fold the judge ``score`` column where the datasets require it.

    Returns (df, fold_tuple_or_None).  The raw score is kept as ``score_raw``;
    missing scores stay missing.  A no-op (same object) for 0-3 datasets.
    """
    m = judge_fold(datasets, fold)
    if m is None:
        return df, None
    df = df.copy()
    df["score_raw"] = df["score"]
    df["score"] = df["score"].map(lambda v: m[int(v)] if v == v and v is not None else v)
    return df, m


def _norm_id(x) -> str:
    x = str(x).strip()
    return str(int(x)) if x.isdigit() else x


def _load_product23() -> dict:
    """(qid, docid) -> grade from the NIST qrels file (``qid 0 docid grade``).

    Ids are normalised exactly as in src/build_pairs.py (integers lose
    leading zeros); a duplicate row resolves to the max grade, as there.
    """
    import os
    path = os.environ.get("PRODUCT23_QRELS") or os.path.join(
        os.environ.get("DATA_DIR", "./data"),
        "inputs", "product23", "2023-product-qrels.txt")
    if not os.path.exists(path):
        sys.exit(f"ERROR: product23 qrels file not found: {path}\n"
                 f"  Set PRODUCT23_QRELS or put the NIST file at "
                 f"$DATA_DIR/inputs/product23/2023-product-qrels.txt")
    out: dict[tuple[str, str], int] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 4:
                sys.exit(f"ERROR: malformed qrels line in {path}: {line!r}")
            key = (_norm_id(parts[0]), _norm_id(parts[2]))
            g = int(parts[3])
            out[key] = max(out.get(key, g), g)
    return out


def load_qrels(datasets: list[str], quiet: bool = False) -> dict:
    """Load human grades for ``datasets``, normalised to a common 0-3 scale
    (TREC-COVID stays on its own 0-2 scale; see ``JUDGE_FOLD``).

    Returns:
        dict keyed by ``(dataset, qid, docid)`` -> int grade in 0-3.
        Keys carry the dataset name because query ids are only unique
        *within* a collection (msmarco-passage v1 / v2 / ANTIQUE all use bare
        integers), so a 2-tuple key would silently cross-contaminate.

    ANTIQUE grades are shifted by -1; see the module docstring for the full
    justification.  Grades are NEVER clipped: a raw grade outside the range
    the dataset is documented to use (0-3 for TREC DL and Product Search, 1-4
    for ANTIQUE, 0-2 for TREC-COVID after its -1 rows are dropped) means
    an ir_datasets version or dataset-id surprise, and silently mutating it
    would corrupt every kappa downstream — so it aborts instead.
    """
    qrels: dict[tuple[str, str, str], int] = {}
    for name in datasets:
        if name not in DATASETS:
            sys.exit(f"ERROR: unknown dataset '{name}'. Known: {sorted(DATASETS)}")
        offset = GRADE_OFFSET.get(name, 0)
        top = HUMAN_MAX.get(name, 3)
        raw_lo, raw_hi = -offset, top - offset   # documented raw range
        n = n_dropped = 0
        if DATASETS[name] is None:               # product23: NIST file
            rows = [(q, d, g) for (q, d), g in _load_product23().items()]
        else:
            try:
                import ir_datasets
            except ImportError:
                sys.exit("ERROR: ir_datasets not installed. "
                         "Run: pip install ir_datasets")
            rows = ((j.query_id, j.doc_id, j.relevance)
                    for j in ir_datasets.load(DATASETS[name]).qrels_iter())
        for query_id, doc_id, relevance in rows:
            raw = int(relevance)
            if raw < 0 and name in DROP_NEGATIVE:
                n_dropped += 1
                continue
            if raw < raw_lo or raw > raw_hi:
                sys.exit(
                    f"ERROR: {name} ({DATASETS[name]}) returned relevance "
                    f"grade {raw} for (qid={query_id}, docid={doc_id}), "
                    f"outside the documented raw range {raw_lo}-{raw_hi}.\n"
                    f"  Grades are never clipped: a shifted or clipped grade "
                    f"would silently corrupt every\n"
                    f"  linear-weighted kappa. Check the ir_datasets version "
                    f"and the dataset id, then update\n"
                    f"  GRADE_OFFSET / this range in src/qrels.py deliberately."
                )
            key = (name, str(query_id), str(doc_id))
            if name in ROUND3 and key in qrels:
                # round 3 only: a duplicate (qid, docid) keeps the max grade,
                # the rule src/build_pairs.py applies when it writes ``rel``.
                # Earlier datasets keep their last-row-wins behaviour.
                qrels[key] = max(qrels[key], raw + offset)
            else:
                qrels[key] = raw + offset
            n += 1
        if not quiet:
            note = ""
            if offset:
                note = (f"  [grades shifted by {offset:+d}: "
                        f"raw {raw_lo}-{raw_hi} -> 0-3]")
            if top != 3:
                note += (f"  [human scale 0-{top}: fold the judge score, "
                         f"see JUDGE_FOLD]")
            if n_dropped:
                note += f"  [{n_dropped} negative rows dropped]"
            print(f"[qrels] {name:<8} {DATASETS[name] or 'NIST qrels file':<42} {n:>8} judgments{note}")
    return qrels


def attach(df, qrels: dict):
    """Attach a dataset-aware ``human`` column and drop unmatched rows.

    ``df`` must carry ``dataset``, ``qid``, ``docid``.  This is the
    multi-dataset replacement for ``src.metrics.attach_qrels``'s 2-tuple
    lookup (that function still accepts both key shapes).
    """
    df = df.copy()
    df["human"] = [
        qrels.get((str(ds), str(q), str(d)))
        for ds, q, d in zip(df.dataset, df.qid, df.docid)
    ]
    return df.dropna(subset=["human"])
