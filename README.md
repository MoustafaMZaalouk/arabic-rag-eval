# arabic-rag-eval

Rigorous, reproducible evaluation of retrieval for Arabic question answering
(a RAG retrieval stage). Milestone 1 builds a BM25 lexical baseline over the
gold-passage pools of three public Arabic QA sets and reports Recall@5,
Recall@10 and MRR@10.

## Quickstart (fresh clone, one command)

```bash
./run_milestone1.sh
```

This creates a virtualenv, installs the single dependency (`pyarrow`),
downloads the pinned raw data with SHA-256 verification, runs the cross-set
duplicate + holdout-leakage gate, builds the index, evaluates, and writes
`results/` (gate report, metrics, worked examples).

Run the offline smoke test (no downloads) with:

```bash
python -m tests.smoke_test
```

## Milestone 1 results (canonical)

Canonical M1 definition (reviewed by Dr. Hesham): pool = unique gold passages
of **ARCD train+validation as one eval set**, **TyDiQA-GoldP Arabic dev** and
**MLQA Arabic dev** (MLQA Arabic test is reserved as an untouched holdout).
1,739 unique passages, 2,833 questions. Retriever: BM25 (SQLite FTS5
implementation) over normalized text (`src/arabic_norm.py`). Multi-source
passages are stored once and stay in the pool; **zero questions excluded**.
(The normalizer's hamza-on-waw/ya fold does not change the M1 pool:
punctuation stripping alone already yields the same 1,739 unique passages.
The fold is kept as part of the canonical normalizer definition.)

| Set | Questions | Recall@5 | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- |
| arcd | 1395 | 0.8129 | 0.8667 | 0.6645 |
| mlqa | 517 | 0.6325 | 0.6925 | 0.5192 |
| tydiqa | 921 | 0.8599 | 0.8893 | 0.7888 |
| **pooled** | **2833** | **0.7953** | **0.8422** | **0.6784** |

Measured by this repository's pipeline; `./run_milestone1.sh` reproduces
bit-for-bit (pinned revisions + SHA-256 table, deterministic ranking with
ties broken by passage id). `results/03_example_retrievals.md` shows five
worked examples, including one failure. `results/05_per_query.jsonl` is the
committed per-query run file (qid, source, gold_pid, rank, top-10 pids).

### Retriever notes (BM25 implementation details)

- SQLite FTS5's `bm25()` computes idf **without the +1 floor**: a term that
  appears in more than half of all passages gets a negative idf, so very
  common terms can lower a document's score instead of raising it. Measured
  effect on the M1 metrics is <= 0.01.
- FTS5 query semantics here are **OR over normalized terms**: a passage that
  shares no normalized term with the question is unretrievable at any rank.
  This sets a recall ceiling for the baseline.

### What these numbers mean - and what they do not

The milestone-1 pool is built from **gold passages only**: every candidate in
the pool is a passage that answers at least one question in one of the three
sets. This makes retrieval much easier than the real open-domain setting, so
these numbers **overestimate open-domain retrieval difficulty** (they are a
sanity baseline, not a claim about retrieval over Wikipedia). The harder
setting - a pool built from Arabic Wikipedia passages - is the planned next
stage. A question may also be answerable from a passage that is not its gold
one, so Recall/MRR against one gold passage can undercount.

### Duplicate and leakage disclosure

The hard gate (`results/01_duplicate_report.{json,md}`, produced before any
retrieval numbers) found **2 multi-source passages**: the Manchester United
(مانشستر يونايتد) pair, shared between ARCD and TyDiQA (gold of 6 ARCD and 2
TyDiQA questions). They are stored once and stay in the pool; nothing is
excluded. Exact-hash matching cannot see near-duplicates with different
paragraph boundaries. Holdout note: 2 ARCD-train and 3 TyDiQA pool passages
also appear in the untouched MLQA Arabic test split - recorded so the future
holdout evaluation can be read with that in mind.

## Repository layout

- `src/download_data.py` - pinned URLs + SHA-256 table, fails loudly on mismatch
- `src/qa_sets.py` - loaders -> one common question record (canonical composition)
- `src/build_pool.py` - passage dedupe (stored once) + gold-mapping invariant
- `src/duplicate_report.py` - cross-set duplicate + holdout-leakage gate
- `src/bm25_index.py` - BM25 index (SQLite FTS5)
- `src/evaluate.py` - Recall@5/10, MRR@10
- `src/examples.py` - worked example retrievals
- `src/run_all.py` - the six-step pipeline
- `tests/smoke_test.py` - offline invariant test (also runs in CI)
- `DATA_CARD.md` - every source, license, revision and checksum
- `results/04_explainer_ar.md` - short plain-Egyptian-Arabic explainer
- `results/05_per_query.jsonl` - per-query run file (qid, source, gold_pid, rank, top-10)

## AI-assistance disclosure

This repository was developed with substantial AI-assistant help (design,
code and documentation drafted by an AI assistant under human direction and
review). All reported numbers are measured by the pipeline in this
repository, not generated or estimated. This is an educational project; it is
not a deployed system and was not built for a client.

## Licenses

Code in this repository: MIT (see `LICENSE`, copyright (c) 2026 Moustafa
Zaalouk). The datasets keep their own licenses (ARCD: MIT; TyDiQA:
Apache-2.0 with Wikipedia-derived text under CC BY-SA; MLQA dataset:
CC BY-SA 3.0) - see `DATA_CARD.md`. Data files are not committed to this
repository; the pipeline downloads them from their official sources.

## Stage 2 results (dense vs BM25, chunking ablation)

Headline (results/06_stage2_headline.md): multilingual-e5-small fp32 (exact
brute-force cosine, no quantization) reaches pooled Recall@10 **0.9001** vs
BM25 **0.8422** on the same 1,739 passages and 2,833 questions (delta +0.0579,
bootstrap 95% CI [+0.0445, +0.0713], sign test p = 4.3e-17). Chunking ablation
(results/07_chunking_ablation.md): 93.16% of passages are identical across
arms; window200 is within noise of whole, sentence200 is +0.0046 (CI excludes
0); chunking matters mainly for the 119 long passages. Sensitivity
(results/10_sensitivity_per_set_pool.md): dense wins every set under a strict
per-set pool. Efficiency incl. measured peak RSS: results/09_efficiency.md.
Examples: results/08_examples_stage2.md. Plain-language summary:
results/11_stage2_explainer_ar.md. bge-m3 was dropped and e5-base skipped for
RAM (1 vCPU / ~1 GB class machine); reasons recorded in the results.

## Roadmap

- **M1 (this)**: verified data, canonical gold-passage pool, BM25 baseline, duplicate + leakage gate
- **M1.5 (done, results/06-11)**: dense baseline (multilingual-e5-small fp32, exact cosine) vs BM25 with bootstrap CIs + sign test; chunking ablation (whole / window200 / sentence200, collapsed passage-level headline); strict per-set pool sensitivity; measured efficiency incl. peak RSS
- **M2**: Wikipedia-scale passage pool (Arabic Wikipedia, pinned dated dump, CC BY-SA), harder open-domain setting
- **M3+**: generation-side evaluation, MLQA test holdout evaluation
