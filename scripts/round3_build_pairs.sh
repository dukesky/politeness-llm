#!/usr/bin/env bash
# Round-3 pair building: two new corpus families (run once, then FREEZE).
#
#   treccovid : ir_datasets cord19/trec-covid, qrels-only, grades 0-2 raw,
#               query = topic description, passage = title + abstract,
#               empty-abstract documents excluded; TRECCOVID_ALLOCATION
#               (default proportional): proportional = 40 per query
#               (50 topics -> 2,000 pairs), equal = 39 per query = 13 per grade
#   product23 : TREC 2023 Product Search, qrels-only, grades 0-3 raw,
#               passage = title + text, title-only products kept and flagged,
#               allocation and cap set by PRODUCT23_ALLOCATION (see below)
#
# Both: passages cut at 1024 words (flagged), seed 42, and every (qid, docid)
# that already exists in an earlier pairs file is excluded (the experiment key
# has no dataset field).
#
# Word cap: the first build used 512 words and cut 12.9% of the product23
# pairs (2.3% of treccovid), mostly in the relevant grades; the cap was raised
# to 1024 before any collection.  The cap does not change which pairs are
# sampled, only the over-long passages and their flags.  Before building, any
# round-3 pairs file (and its flagship subsample) that was built with another
# cap is MOVED to $DATA_DIR/inputs/superseded_cap<N>/ — never deleted, never
# overwritten; an existing destination aborts the script.  After a rebuild the
# flagship subsamples must be regenerated (scripts/make_flagship_sample.py).
#
# PRODUCT23_ALLOCATION must be set explicitly — it is a design decision:
#   proportional : 11 per query, grade mix of the judged pool (about 89% grade 0)
#   equal        : 16 per query = at most 4 per grade, not refilled when a
#                  grade is short (22 of the 186 queries have no grade 3)
#
# Downloads (to $DATA_DIR/inputs/product23/, skipped when present):
#   corpus-simple.jsonl.gz  571 MB  Hugging Face trec-product-search/
#                                   product-search-corpus @ pinned revision
#   2023-product-qrels.txt, 2023-test-queries.tsv   trec.nist.gov
# CORD-19 (2020-07-16) is downloaded by ir_datasets on first use.
#
# Prints a SHA256 freeze fingerprint per pairs file and per source file.
# Re-running with the same seed and sources is deterministic.
set -euo pipefail
: "${DATA_DIR:?set DATA_DIR first}"
: "${PRODUCT23_ALLOCATION:?set PRODUCT23_ALLOCATION to proportional or equal}"

HF_REV=2d39a0a369995216d464c32c631633af64770ce0
HF_URL="https://huggingface.co/datasets/trec-product-search/product-search-corpus/resolve/${HF_REV}/corpus-simple.jsonl.gz"
CORPUS_SHA256=1aa3e9dc9e4b555db8c588c6bc2c71d254808950b3e204b67df25ecfe5d0be7f
NIST=https://trec.nist.gov/data/product

IN="$DATA_DIR/inputs"
PS="$IN/product23"
mkdir -p "$PS"

fetch() {  # fetch <url> <dest>: download once, atomically
    if [ ! -s "$2" ]; then
        echo "[fetch] $1"
        curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
    fi
}
fetch "$HF_URL" "$PS/corpus-simple.jsonl.gz"
fetch "$NIST/2023-product-qrels.txt" "$PS/2023-product-qrels.txt"
fetch "$NIST/2023-test-queries.tsv" "$PS/2023-test-queries.tsv"

echo "== source files =="
sha256sum "$PS/corpus-simple.jsonl.gz" "$PS/2023-product-qrels.txt" "$PS/2023-test-queries.tsv"
echo "$CORPUS_SHA256  $PS/corpus-simple.jsonl.gz" | sha256sum -c -

# Earlier pairs files whose (qid, docid) keys must not be reused.
EARLIER=()
for f in "$IN"/pairs_*.jsonl; do
    case "$(basename "$f")" in
        pairs_treccovid*|pairs_product23*) ;;
        *) EARLIER+=("$f") ;;
    esac
done
echo "== excluding keys from ${#EARLIER[@]} earlier pairs files =="
[ "${#EARLIER[@]}" -gt 0 ] || { echo "[ERROR] no earlier pairs files under $IN"; exit 1; }

MAX_WORDS=1024
echo "== superseding round-3 pairs files built with a word cap other than $MAX_WORDS =="
python -m src.build_pairs --max-words "$MAX_WORDS" --supersede-stale \
    "$IN/pairs_treccovid.jsonl" "$IN/pairs_treccovid_flagship40.jsonl" \
    "$IN/pairs_product23.jsonl" "$IN/pairs_product23_flagship40.jsonl"

case "$PRODUCT23_ALLOCATION" in
    proportional) PS_CAP=11 ;;
    equal)        PS_CAP=16 ;;
    *) echo "[ERROR] PRODUCT23_ALLOCATION must be proportional or equal"; exit 1 ;;
esac
TRECCOVID_ALLOCATION="${TRECCOVID_ALLOCATION:-proportional}"
case "$TRECCOVID_ALLOCATION" in
    proportional) TC_CAP=40 ;;
    equal)        TC_CAP=39 ;;
    *) echo "[ERROR] TRECCOVID_ALLOCATION must be proportional or equal"; exit 1 ;;
esac

python -m src.build_pairs --dataset treccovid --source qrels \
    --max-per-query "$TC_CAP" --allocation "$TRECCOVID_ALLOCATION" --seed 42 \
    --max-words "$MAX_WORDS" \
    --exclude-keys-from "${EARLIER[@]}" \
    --out "$IN/pairs_treccovid.jsonl"

python -m src.build_pairs --dataset product23 --source qrels \
    --corpus "$PS/corpus-simple.jsonl.gz" \
    --qrels-file "$PS/2023-product-qrels.txt" \
    --topics-file "$PS/2023-test-queries.tsv" \
    --max-per-query "$PS_CAP" --allocation "$PRODUCT23_ALLOCATION" --seed 42 \
    --max-words "$MAX_WORDS" \
    --exclude-keys-from "${EARLIER[@]}" \
    --out "$IN/pairs_product23.jsonl"

echo "== Round-3 pairs built (word cap $MAX_WORDS; allocation: treccovid $TRECCOVID_ALLOCATION, product23 $PRODUCT23_ALLOCATION). =="
echo "== Freeze the two pairs SHA256 fingerprints and the three source hashes above. =="
