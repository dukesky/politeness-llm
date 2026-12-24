#!/usr/bin/env python3
"""Round 6: open-weight judges run locally (one family, four sizes), with the grade read from the
token probabilities instead of being sampled.

The prompt is the one the API judges receive (src.collect.compose_prompt, the wrappers of the
config files as they are).  After the chat template the answer is forced up to the grade
(PREFIX), and the probabilities of the tokens 0, 1, 2, 3 are read at that position in one forward
pass: the expected grade and the most likely grade both come from it, nothing is sampled, run = 1.

The registered run sends one prompt per forward pass.  In bfloat16 a probability depends on the
batch a prompt is computed in (up to 0.03-0.07 on single prompts in the prerun, with or without
padding; in float32 the difference is below 0.001), so batches are not used.  Each prompt keeps a
rounding error of about 0.02 grades (s.d.), which averages out over the pairs of a wrapper; a
float32 control on the three sizes that fit the GPU (`--dtype float32`, separate subtree)
measures what is left of it in the wrapper means.

    prerun    on ANTIQUE train pairs (disjoint from the pairs of the paper), neutral wrappers
              only: how the model itself writes the answer (the forced prefix), batched against
              single prompts, speed, and the usability thresholds.  Touches no frozen pair.
    run       the registered collection on the frozen pair files; refuses until the Round 6
              registration is in paper/PREDICTIONS.md and the revision of the model is fixed below.
    plan      counts.
    selftest  no GPU, no network.

    python scripts/round6_local.py prerun --model Qwen/Qwen3.5-4B
    python scripts/round6_local.py run --data-dir $DATA_DIR --model Qwen/Qwen3.5-4B
    python scripts/round6_local.py run --data-dir $DATA_DIR --model Qwen/Qwen3.5-4B --dtype float32     # control
    python scripts/round6_local.py selftest

Records go to <data-dir>/round6_local/raw/<model>/<prompt_id>__run1.jsonl with the experiment key
(model_id, prompt_id, qid, docid, run) and a `grade_logprobs` field in the format of the API
records, so scripts/round5_analysis.py reads them unchanged.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HEADING = "# Round 6 预登记"
SUBTREE = "round6_local"
MODELS = ("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B")
# Fixed before the registration, from the prerun: the commit of the weights and the forced prefix.
REVISION = {"Qwen/Qwen3.5-0.8B": "2fc06364715b967f1860aea9cf38778875588b17", "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
            "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a"}
PREFIX = {m: '{"score": ' for m in MODELS}
DTYPE = "bfloat16"                       # the registered run; "float32" only for the control
CONTROL_DTYPE, CONTROL_MODELS, CONTROL_WRAPPERS, CONTROL_DATASETS = "float32", MODELS[:3], [f"L{k}_{v}" for k in (1, 3) for v in "abc"], ("dl21",)
DATASETS = ("dl21", "antique")
TONE = [f"L{k}_{v}" for k in range(1, 6) for v in "abc"]
CONTROL = [f"{c}_{v}" for c in ("NF", "TI", "SL", "SH") for v in "abc"]
EXTRA = [f"{c}_{v}" for c in ("NX", "SB", "SX", "PE") for v in "abc"]   # RE, OF: the grade is not at the forced position
NEUTRAL = [f"L3_{v}" for v in "abc"]
SOURCES = (("config/prompts.yaml", TONE), ("config/prompts_control.yaml", CONTROL), ("config/prompts_round5.yaml", EXTRA))

# usability thresholds, judged on the prerun (ANTIQUE train, neutral wrappers)
GATE_AUC, GATE_MASS, GATE_FORMAT, GATE_ONE_GRADE = 0.70, 0.95, 0.90, 0.90
# batched against single prompts
TOL_P, TOL_E = 0.005, 0.002


# ───────────────────────────── wrappers and prompts ─────────────────────────────

def wrappers() -> tuple:
    """(rubric, {prompt_id: variant}) for the 39 wrappers; stops if the rubric differs between files."""
    rubric, out = None, {}
    for rel, ids in SOURCES:
        cfg = yaml.safe_load(open(ROOT / rel, encoding="utf-8"))
        if rubric is None:
            rubric = cfg["rubric"]
        elif cfg["rubric"] != rubric:
            sys.exit(f"ERROR: the rubric of {rel} differs from config/prompts.yaml")
        by = {v["prompt_id"]: v for v in cfg["variants"]}
        missing = [i for i in ids if i not in by]
        if missing:
            sys.exit(f"ERROR: {rel} lacks {missing}")
        out.update({i: by[i] for i in ids})
    return rubric, out


def collector():
    """src.collect, the module the API judges are collected with; its network libraries are not
    needed here and are stood in for when they are not installed."""
    import types
    for mod in ("aiohttp", "aiolimiter"):
        try:
            __import__(mod)
        except ImportError:
            sys.modules[mod] = types.SimpleNamespace(AsyncLimiter=None)
    import src.collect as c
    return c


def prompt_text(variant: dict, rubric: str, query: str, passage: str) -> str:
    return collector().compose_prompt(variant, rubric, query, passage)


def slug(s: str) -> str:
    return s.replace("/", "_").replace(":", "_")


# ───────────────────────────── scoring ─────────────────────────────

def buckets(lengths: list, bs: int) -> list:
    """Index batches in which every prompt has the same number of tokens (no padding), at most bs each."""
    by = collections.defaultdict(list)
    for i, n in enumerate(lengths):
        by[n].append(i)
    return [by[n][k:k + bs] for n in sorted(by) for k in range(0, len(by[n]), bs)]


def score_ids(ids: list, forward, bs: int) -> tuple:
    """ids: one token list per prompt.  forward(list of equal-length token lists) -> array (n, 4), the
    probabilities of the four grades at the next position.  Returns (probabilities in the order of
    ids, batch size each prompt was run in)."""
    p, size = np.zeros((len(ids), 4)), np.zeros(len(ids), dtype=int)
    for b in buckets([len(x) for x in ids], max(1, bs)):
        p[b] = forward([ids[i] for i in b])
        size[b] = len(b)
    return p, size


def expected(p: np.ndarray) -> np.ndarray:
    return (p / p.sum(1, keepdims=True)) @ np.arange(4)


def ordinal_auc(s: np.ndarray, h: np.ndarray) -> float:
    """P(score of the higher-graded pair is larger), ties one half, over all pairs of different grades."""
    n = d = 0.0
    for a in range(int(h.max()) + 1):
        for b in range(a):
            x, y = s[h == a][:, None], s[h == b][None]
            n += (x > y).sum() + 0.5 * (x == y).sum()
            d += x.size * y.size
    return float(n / d) if d else float("nan")


class Judge:
    """A local model: chat template, forced prefix, probabilities of the grade tokens."""

    def __init__(self, name: str, revision: str | None, prefix: str, dtype: str = DTYPE):
        import torch
        import transformers
        self.torch, self.name, self.prefix, self.version, self.dtype = torch, name, prefix, transformers.__version__, dtype
        self.tok = transformers.AutoTokenizer.from_pretrained(name, revision=revision)
        kw = dict(revision=revision, dtype=getattr(torch, dtype), device_map="cuda")
        try:
            self.model = transformers.AutoModelForCausalLM.from_pretrained(name, **kw)
        except Exception as e:  # the family ships as an image-text model class
            print("  AutoModelForCausalLM failed, falling back:", repr(e)[:120])
            self.model = transformers.AutoModelForImageTextToText.from_pretrained(name, **kw)
        self.model.eval()
        self.gpu = torch.cuda.get_device_name(0)
        self.commit = revision or getattr(self.model.config, "_commit_hash", None)
        if self.commit is None:  # no revision was asked for (prerun): what the hub serves now
            try:
                import huggingface_hub
                self.commit = huggingface_hub.model_info(name).sha
            except Exception as e:
                print("  the commit could not be read from the hub:", repr(e)[:100])
        self.digits = []
        for g in range(4):  # the digit with and without a leading space, where each is one token
            alts = {tuple(self.tok.encode(s, add_special_tokens=False)) for s in (str(g), " " + str(g))}
            self.digits.append(sorted(a[0] for a in alts if len(a) == 1 and self.tok.decode(list(a)).strip() == str(g)))
        print(f"  {name}: class {type(self.model).__name__}, commit {self.commit}, transformers {self.version}, {dtype}, {self.gpu}, "
              f"grade tokens {self.digits}, {round(torch.cuda.memory_allocated() / 1e9, 1)} GB")

    def chat(self, prompt: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def encode(self, prompt: str, prefix: str | None = None) -> list:
        return self.tok.encode(self.chat(prompt) + (self.prefix if prefix is None else prefix), add_special_tokens=False)

    def forward(self, batch: list) -> np.ndarray:
        torch = self.torch
        x = torch.tensor(batch, device="cuda")
        with torch.no_grad():
            try:
                logits = self.model(input_ids=x, logits_to_keep=1).logits[:, -1]
            except TypeError:
                logits = self.model(input_ids=x).logits[:, -1]
        pr = logits.float().softmax(-1)
        return np.stack([pr[:, d].sum(-1).cpu().numpy() for d in self.digits], axis=1).astype(float)

    def free(self, prompt: str, max_new: int = 16) -> tuple:
        """The model's own answer: (token ids generated, text)."""
        torch = self.torch
        x = torch.tensor([self.encode(prompt, prefix="")], device="cuda")
        with torch.no_grad():
            g = self.model.generate(input_ids=x, max_new_tokens=max_new, do_sample=False)
        new = g[0, x.shape[1]:].tolist()
        return new, self.tok.decode(new, skip_special_tokens=True)


# ───────────────────────────── records ─────────────────────────────

def record(model_id: str, variant: dict, pair: dict, p: np.ndarray, meta: dict) -> dict:
    lp = [float(math.log(max(v, 1e-30))) for v in p]
    top = int(np.argmax(p))
    return {"model_id": model_id, "provider": "local", "prompt_id": variant["prompt_id"], "politeness_level": variant["politeness_level"],
            "dataset": pair["dataset"], "qid": pair["qid"], "docid": pair["docid"], "run": 1,
            "score": top, "parse_ok": True, "finish_reason": "forced", "raw_output": "", "usage": None,
            "grade_probs": [float(v) for v in p], "mass": float(p.sum()),
            "grade_logprobs": [{"pos": 0, "token": str(top), "logprob": lp[top], "top": [[str(g), lp[g]] for g in range(4)]}],
            **meta, "ts": time.time()}


def done_keys(fp: Path) -> set:
    out = set()
    if fp.exists():
        with open(fp, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out.add((r["dataset"], str(r["qid"]), str(r["docid"])))
    return out


def load_pairs(data_dir: Path, ds: str) -> list:
    with open(data_dir / "inputs" / f"pairs_{ds}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def collect(judge, model_id: str, variant: dict, rubric: str, pairs: list, fp: Path, bs: int, meta: dict, chunk: int = 512) -> int:
    """Scores the pairs not yet in fp and appends them; returns the number written."""
    have = done_keys(fp)
    todo = [p for p in pairs if (p["dataset"], str(p["qid"]), str(p["docid"])) not in have]
    fp.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(fp, "a", encoding="utf-8") as f:
        for k in range(0, len(todo), chunk):
            part = todo[k:k + chunk]
            ids = [judge.encode(prompt_text(variant, rubric, p["query"], p["passage"])) for p in part]
            pr, size = score_ids(ids, judge.forward, bs)
            for p, v, x, s in zip(part, pr, ids, size):
                f.write(json.dumps(record(model_id, variant, p, v, {**meta, "n_tokens": len(x), "batch": int(s)}), ensure_ascii=False) + "\n")
            f.flush()
            n += len(part)
    return n


# ───────────────────────────── commands ─────────────────────────────

def has_heading(text: str, heading: str) -> bool:
    """True when a line of the text is the heading itself, alone or followed by a subtitle.  A
    mention of the heading inside a sentence does not count."""
    return any(line == heading or line.startswith(heading + " ") for line in text.splitlines())


def registered() -> bool:
    fp = ROOT / "paper" / "PREDICTIONS.md"
    return fp.exists() and has_heading(fp.read_text(encoding="utf-8"), HEADING)


def check_run(model: str, ids: list, revision=REVISION, is_registered=None) -> str | None:
    """Why the registered collection may not start, or None."""
    if model not in MODELS:
        return f"STOP: {model} is not one of {list(MODELS)}."
    if not (registered() if is_registered is None else is_registered):
        return f"STOP: '{HEADING}' is not in paper/PREDICTIONS.md; nothing is run on the frozen pairs before the registration."
    if not revision.get(model):
        return f"STOP: the revision of {model} is not fixed in REVISION (take the commit printed by prerun)."
    bad = [i for i in ids if i not in TONE + CONTROL + EXTRA]
    if bad:
        return f"STOP: wrappers {bad} are not part of this round."
    return None


def cmd_plan(args) -> None:
    data_dir = Path(args.data_dir)
    n = {ds: len(load_pairs(data_dir, ds)) for ds in DATASETS}
    w = len(TONE + CONTROL + EXTRA)
    print(f"ROUND-6 PLAN  {len(MODELS)} models x {w} wrappers x pairs {n} = {w * sum(n.values())} prompts per model, {len(MODELS) * w * sum(n.values())} in all")
    print("  registration:", "in place" if registered() else "missing", "| revisions fixed:", {m: bool(REVISION[m]) for m in MODELS})
    for m in MODELS:
        d = data_dir / SUBTREE / "raw" / slug(m)
        have = sum(len(done_keys(fp)) for fp in d.glob("*__run1.jsonl")) if d.exists() else 0
        print(f"  {m}: {have} records on disk")


def cmd_run(args) -> None:
    rubric, W = wrappers()
    ids = [x.strip() for x in args.wrappers.split(",")] if args.wrappers else TONE + CONTROL + EXTRA
    why = check_run(args.model, ids)
    if why:
        sys.exit(why)
    git_hash = collector().git_hash
    data_dir = Path(args.data_dir)
    datasets = [x.strip() for x in args.datasets.split(",")]
    control = args.dtype != DTYPE
    if control:  # the float32 control: fixed judges, wrappers and collection, its own subtree
        if args.dtype != CONTROL_DTYPE or args.model not in CONTROL_MODELS:
            sys.exit(f"STOP: the control is {CONTROL_DTYPE} on {list(CONTROL_MODELS)}.")
        ids, datasets = [i for i in ids if i in CONTROL_WRAPPERS] if args.wrappers else list(CONTROL_WRAPPERS), list(CONTROL_DATASETS)
    if any(ds not in DATASETS for ds in datasets):
        sys.exit(f"STOP: datasets {datasets}: only {list(DATASETS)} are part of this round.")
    subtree = SUBTREE + ("_" + args.dtype if control else "")
    judge = Judge(args.model, REVISION[args.model], PREFIX[args.model], args.dtype)
    seen = getattr(judge.model.config, "_commit_hash", None)
    if seen and seen != REVISION[args.model]:
        sys.exit(f"STOP: loaded commit {seen}, registered {REVISION[args.model]}.")
    meta = {"revision": REVISION[args.model], "dtype": args.dtype, "prefix": judge.prefix, "transformers": judge.version, "gpu": judge.gpu, "code_version": git_hash()}
    bs = args.batch
    for ds in datasets:
        pairs = load_pairs(data_dir, ds)
        for pid in ids:
            fp = data_dir / subtree / "raw" / slug(args.model) / f"{pid}__run1.jsonl"
            t = time.time()
            n = collect(judge, args.model, W[pid], rubric, pairs, fp, bs, meta)
            print(f"[{'ok' if n else 'done'}] {args.model} {ds} {pid}: {n} written" + (f", {n / max(time.time() - t, 1e-9):.1f} prompts/s" if n else ""), flush=True)
    print("finished without error")


def train_pairs() -> list:
    """The 422 ANTIQUE train pairs of the feasibility run: 60 queries, at most 10 pairs each, seed 0."""
    import ir_datasets
    ds = ir_datasets.load("antique/train")
    Q = {q.query_id: q.text for q in ds.queries_iter()}
    by = collections.defaultdict(list)
    for r in ds.qrels_iter():
        by[r.query_id].append(r)
    rng = random.Random(0)
    qs = sorted(by)
    rng.shuffle(qs)
    P = []
    for q in qs[:60]:
        P += rng.sample(by[q], min(10, len(by[q])))
    docs = ds.docs_store().get_many([r.doc_id for r in P])
    return [{"dataset": "antique-train", "qid": r.query_id, "docid": r.doc_id, "query": Q[r.query_id], "passage": docs[r.doc_id].text, "human": r.relevance - 1}
            for r in P if r.doc_id in docs]


def cmd_prerun(args) -> None:
    rubric, W = wrappers()
    P = train_pairs()
    h = np.array([p["human"] for p in P])
    print(f"ROUND-6 PRERUN  {args.model}  ANTIQUE train pairs {len(P)}, human grades {np.bincount(h, minlength=4).tolist()}; neutral wrappers only")
    judge = Judge(args.model, args.revision, args.prefix or PREFIX.get(args.model, '{"score": '))
    text = lambda pid, p: prompt_text(W[pid], rubric, p["query"], p["passage"])
    print("  one rendered prompt:\n" + "\n".join("    | " + s for s in (judge.chat(text("L3_a", P[0])) + judge.prefix).splitlines()))

    # 1. how the model itself writes the answer
    forms, ok, sub = collections.Counter(), 0, P[:args.n]
    for p in sub:
        new, out = judge.free(text("L3_a", p))
        k = next((i for i, t in enumerate(new) if judge.tok.decode([t]).strip() in ("0", "1", "2", "3")), None)
        if k is not None:
            ok += 1
            forms[(judge.tok.decode(new[:k]), judge.tok.decode([new[k]]))] += 1
    print(f"  free answers with a grade: {ok}/{len(sub)} = {ok / len(sub):.3f}  (threshold {GATE_FORMAT})")
    for (pre, dig), c in forms.most_common(4):
        print(f"    prefix {pre!r} then grade token {dig!r}: {c}")
    if forms and forms.most_common(1)[0][0][0] != judge.prefix:
        print(f"  NOTE: the model's own prefix differs from the forced one {judge.prefix!r}; compare both before fixing PREFIX.")

    # 2. batched against single prompts, and a repeat
    ids = [judge.encode(text("L3_a", p)) for p in sub]
    a, _ = score_ids(ids, judge.forward, 1)
    b, size = score_ids(ids, judge.forward, args.batch)
    c, _ = score_ids(ids, judge.forward, args.batch)
    dp, de = float(np.abs(a - b).max()), float(abs((expected(a) - expected(b)).mean()))
    print(f"  batched (same-length batches, mean size {size.mean():.1f}) against single: max |dp| {dp:.4f} (tolerance {TOL_P}), "
          f"|mean dE| {de:.4f} (tolerance {TOL_E}) -> {'PASS' if dp <= TOL_P and de <= TOL_E else 'FAIL: one prompt per pass'}; repeat of the batched run: max |dp| {float(np.abs(b - c).max()):.6f}")

    # 3. speed and the usability thresholds
    means, aucs, mass_min, one = [], [], 1.0, 0.0
    for pid in NEUTRAL:
        t = time.time()
        pr, _ = score_ids([judge.encode(text(pid, p)) for p in P], judge.forward, args.batch)
        dt = time.time() - t
        e, hard = expected(pr), pr.argmax(1)
        means.append(float(e.mean())); aucs.append(ordinal_auc(e, h)); mass_min = min(mass_min, float(pr.sum(1).min()))
        one = max(one, float(np.bincount(hard, minlength=4).max() / len(hard)))
        print(f"  {pid}: {len(P) / dt:.1f} prompts/s | mass on the four grades: median {np.median(pr.sum(1)):.3f}, min {pr.sum(1).min():.3f} | "
              f"most likely grade {np.bincount(hard, minlength=4).tolist()} | mean expected grade {e.mean():.3f} | ordinal AUC {aucs[-1]:.3f}")
    ga = np.mean(aucs) >= GATE_AUC and mass_min >= GATE_MASS and ok / len(sub) >= GATE_FORMAT
    gb = one < GATE_ONE_GRADE
    print(f"  span of the three neutral means {max(means) - min(means):.3f}")
    print(f"  threshold (a) expected-grade analyses: AUC {np.mean(aucs):.3f} >= {GATE_AUC}, mass min {mass_min:.3f} >= {GATE_MASS}, format {ok / len(sub):.3f} >= {GATE_FORMAT} -> {'PASS' if ga else 'FAIL'}")
    print(f"  threshold (b) hard-grade analyses: largest share of one grade {one:.3f} < {GATE_ONE_GRADE} -> {'PASS' if gb else 'FAIL'}")
    print(f"  commit to fix in REVISION: {judge.commit}")


# ───────────────────────────── selftest ─────────────────────────────

def cmd_selftest(args) -> None:
    import tempfile
    n_ok = [0]

    def check(cond, msg):
        print(("  ok  " if cond else "  FAIL ") + msg)
        if not cond:
            sys.exit(1)
        n_ok[0] += 1

    rubric, W = wrappers()
    compose_prompt = collector().compose_prompt
    main = yaml.safe_load(open(ROOT / "config/prompts.yaml", encoding="utf-8"))
    check(len(W) == 39 and rubric == main["rubric"] and sorted({v["politeness_level"] for v in W.values()}) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 21, 22, 23, 24]
          and not any(i.startswith(("RE", "OF")) for i in W), "39 wrappers from the three config files, one rubric, levels 1-5, 6-9, 21-24; RE and OF are left out")
    v = next(x for x in main["variants"] if x["prompt_id"] == "L1_b")
    check(prompt_text(W["L1_b"], rubric, "q?", "a passage") == compose_prompt(v, main["rubric"], "q?", "a passage")
          and W["TI_a"]["wrapper_prefix"] != W["L3_a"]["wrapper_prefix"], "the prompt is the one src.collect composes for the API judges")

    rng = np.random.default_rng(0)
    lengths = rng.integers(5, 12, size=200).tolist()
    bk = buckets(lengths, 8)
    check(sorted(i for b in bk for i in b) == list(range(200)) and all(len({lengths[i] for i in b}) == 1 and len(b) <= 8 for b in bk)
          and all(len(b) == 1 for b in buckets(lengths, 1)), "batches hold prompts of one length only, cover every prompt once, and --single means one prompt each")

    def stand_in(batch):  # a stand-in model: the grade probabilities depend on the tokens only
        out = []
        for x in batch:
            z = np.array([math.sin(sum(x) * (g + 1)) for g in range(4)])
            out.append(0.97 * np.exp(z) / np.exp(z).sum())
        assert len({len(x) for x in batch}) == 1
        return np.array(out)

    ids = [rng.integers(0, 50, size=n).tolist() for n in lengths]
    a, sa = score_ids(ids, stand_in, 1)
    b, sb = score_ids(ids, stand_in, 8)
    check(np.allclose(a, b) and (sa == 1).all() and sb.max() <= 8 and np.allclose(a[17], stand_in([ids[17]])[0]), "scores come back in the order of the prompts, batched or single")
    h = np.array([0, 0, 1, 2, 3, 3])
    check(ordinal_auc(np.array([0.1, 0.2, 1.0, 2.0, 2.5, 2.9]), h) == 1.0 and abs(ordinal_auc(np.ones(6), h) - 0.5) < 1e-12
          and np.allclose(expected(np.array([[0.0, 0.5, 0.5, 0.0], [0.1, 0.1, 0.1, 0.1]])), [1.5, 1.5]), "expected grade (renormalised) and ordinal AUC")

    class Stub:
        prefix = '{"score": '
        def encode(self, prompt, prefix=None):
            return [ord(c) % 50 for c in prompt][:40 + len(prompt) % 7]
        def forward(self, batch):
            return stand_in(batch)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pairs = [{"dataset": "dl21", "qid": str(q), "docid": f"d{q}_{k}", "query": f"query {q}", "passage": "text " * (k + 1)} for q in range(6) for k in range(5)]
        meta = {"revision": "abc", "dtype": DTYPE, "prefix": Stub.prefix, "transformers": "x", "gpu": "none", "code_version": "test"}
        for pid in ("L3_a", "L1_a", "TI_a"):
            fp = td / SUBTREE / "raw" / slug(MODELS[2]) / f"{pid}__run1.jsonl"
            n1 = collect(Stub(), MODELS[2], W[pid], rubric, pairs[:20], fp, 4, meta, chunk=7)
            n2 = collect(Stub(), MODELS[2], W[pid], rubric, pairs, fp, 4, meta, chunk=7)
            n3 = collect(Stub(), MODELS[2], W[pid], rubric, pairs, fp, 4, meta)
            assert (n1, n2, n3) == (20, 10, 0), (n1, n2, n3)
        recs = [json.loads(line) for line in open(fp, encoding="utf-8")]
        r = recs[0]
        check(len(recs) == 30 and len({(x["model_id"], x["prompt_id"], x["qid"], x["docid"], x["run"]) for x in recs}) == 30
              and r["run"] == 1 and r["provider"] == "local" and r["politeness_level"] == 7 and abs(r["mass"] - 0.97) < 1e-9 and r["score"] == int(np.argmax(r["grade_probs"])),
              "records carry the experiment key once each; a second run resumes and a third writes nothing")
        sys.path.insert(0, str(ROOT / "scripts"))
        import round5_analysis as ra
        df = ra.load_raw(td / SUBTREE)
        x = df[(df.prompt_id == "TI_a")].set_index(["qid", "docid"]).loc[(r["qid"], r["docid"])]
        p = np.array(r["grade_probs"])
        check(len(df) == 90 and bool(df.has_lp.all()) and abs(x.egrade - float(expected(p[None])[0])) < 1e-9 and abs(x.pmax - p.max() / p.sum()) < 1e-9 and int(x.score) == r["score"],
              "scripts/round5_analysis.py reads the records and recovers the expected grade")

    check(not has_heading(f'registered under "{HEADING}" before the run\n  {HEADING}\n', HEADING) and has_heading(f"a\n{HEADING} — b\n", HEADING),
          "the registration heading counts only as a line of its own, not when it is quoted in a sentence")
    ok_rev = {**REVISION, MODELS[0]: "abc"}
    check("is not in paper/PREDICTIONS.md" in str(check_run(MODELS[0], TONE, ok_rev, is_registered=False))
          and "not fixed" in str(check_run(MODELS[0], TONE, {}, is_registered=True)) and all(len(REVISION[m]) == 40 for m in MODELS)
          and CONTROL_WRAPPERS == ["L1_a", "L1_b", "L1_c", "L3_a", "L3_b", "L3_c"] and MODELS[3] not in CONTROL_MODELS
          and "not one of" in str(check_run("other/model", TONE, ok_rev, is_registered=True))
          and "not part" in str(check_run(MODELS[0], ["RE_a"], ok_rev, is_registered=True))
          and check_run(MODELS[0], TONE + CONTROL + EXTRA, ok_rev, is_registered=True) is None,
          "the run refuses without the registration, without a fixed revision, for another model, and for wrappers outside the round; four revisions are fixed; the float32 control is six wrappers on three sizes")
    print(f"selftest: {n_ok[0]} checks passed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("plan"); sp.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
    sp = sub.add_parser("run")
    sp.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), required=os.environ.get("DATA_DIR") is None)
    sp.add_argument("--model", required=True)
    sp.add_argument("--datasets", default=",".join(DATASETS))
    sp.add_argument("--wrappers", default=None, help="comma-separated prompt_ids (default: all 39)")
    sp.add_argument("--batch", type=int, default=1, help="prompts per forward pass; the registered run uses 1 (batches never mix prompt lengths)")
    sp.add_argument("--dtype", default=DTYPE, help=f"{DTYPE} (registered run) or {CONTROL_DTYPE} (the control, written to its own subtree)")
    sp = sub.add_parser("prerun")
    sp.add_argument("--model", required=True)
    sp.add_argument("--revision", default=None)
    sp.add_argument("--prefix", default=None, help="forced answer prefix to try (default: the one in PREFIX)")
    sp.add_argument("--batch", type=int, default=16)
    sp.add_argument("--n", type=int, default=200, help="prompts for the free answers and the batching check")
    sub.add_parser("selftest")
    args = ap.parse_args()
    {"plan": cmd_plan, "run": cmd_run, "prerun": cmd_prerun, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
