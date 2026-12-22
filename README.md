# arabic-rag-eval

[![ci](https://github.com/MoustafaMZaalouk/arabic-rag-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/MoustafaMZaalouk/arabic-rag-eval/actions/workflows/ci.yml)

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

## Stage 3 results (cross-encoder reranking)

Headline (results/12_stage3_headline.md): reranking the first-stage top-20
with mmarco-mMiniLMv2-L12-H384-v1 (@1427fd65, fp32 ONNX, license:
apache-2.0 per the live model card, checked 4 Dec 2026) improves ranking
at the top - Recall@1 and MRR@10 rise on every arm - while Recall@10 gains
are small. The reranker effect is measured against the mandatory
RRF(BM25, e5, k=60) control without reranking, not against e5 alone:
RRF -> rerank reaches pooled R@10 **0.9358** and MRR@10 **0.8255** vs the
control's 0.9125 / 0.7509 (R@10 delta +0.0233, 95% CI [+0.0159, +0.0307],
sign test 89 wins / 23 losses, p = 2.4e-10; MRR@10 +0.0747; R@1 +0.0974).
Fusion alone adds +0.0124 R@10 over e5 (95% CI [+0.0028, +0.0219]),
about a third (+0.0124 of +0.0357) of RRF -> rerank's edge over e5; the
rest comes from reranking (+0.0233 over the RRF control). BM25 -> rerank
stays below the e5 first stage on R@10 (-0.0349, CI [-0.0473, -0.0222]) -
negative result reported as-is. Per source: ARCD and MLQA gain most;
TyDiQA shows no gain or a marginal loss; MLQA remains hardest
(RRF -> rerank R@10 0.8317). Truncation: 3.75% of pairs exceed 512
tokens. Gold outside first-stage top 20: BM25 12.9%, e5 7.6%, RRF 5.2%.
N=50 depth sensitivity was not run (compute and time limit); first-stage
Recall@50 is reported as the ceiling instead. Efficiency:
results/13_stage3_efficiency.md. The reranker was trained on
machine-translated mMARCO and is out-of-domain for Arabic Wikipedia QA;
Arabic is listed among the card's languages. Arabic quality is measured
only on this repo's pool and question sets (3 public Wikipedia-based QA
sets); it is not claimed beyond them. MLQA test remains untouched.

### Failure taxonomy (pilot, 20 questions)

The taxonomy is a pilot on 20 questions drawn deterministically from the hardest cell of the pool: the 159 questions where both the e5-small first stage and the full RRF-with-rerank arm miss the gold passage inside the top 10. The draw is reproducible from the committed sampler with seed 20261202 and salt moustafa20 (arcd 9, tydiqa 1, mlqa 10). The annotation instrument carries each question, its answers, the gold passage, the top-10 retrieved list for all four arms with document ids and scores, and a reference file of all 1,739 pool passages.

Both annotators are AI agents working with the author (annotator A, the project's research lead, and annotator B, its evaluation lead), and this README says so. The twenty-question sample was labelled from byte-identical copies with no team label visible in either. The second annotator, however, had seen the first annotator's category distribution and their b/c decision rule before starting. Row-level blindness held; the pass was not pristine, and this report does not describe it as blind. Before any reconciliation rule existed, the two sets agreed on 15 of 20 rows (75.0 percent) with Cohen's kappa 0.539 at n = 20. That figure is a reliability measure computed before the rules existed, not an agreement measure for the counts below. Reconciling the five disagreements under one rule per boundary changed three of annotator A's calls and two of annotator B's, and left the other fifteen exactly as both had them. The reconciled counts are a 1, b 12, c 5, d 2, e 0, f 0. The reconciled set is an adjudication: both raw label sets are committed with the report, and the rule applied to each disputed row is recorded there.

Categories: (a) gold too narrow, or another pool passage also answers; (b) question underspecified; (c) lexical or morphological mismatch; (d) near-duplicate or same-article passages competing; (e) entity or number confusion; (f) other.

The largest single cause in this cell is question construction. Of the 20 labelled questions, 13 carry a pronoun or a missing subject with no antecedent, 4 have an unbound definite noun as their only anchor, and 3 are self-contained: 17 of the 20 cannot be resolved without their source context. A retriever cannot recover a referent that the question does not contain, so it returns passages matching the question's generic frame: every person with a death date for one, the most frequent diseases for another. Reranking does not move this, because there is no query signal to rerank on.

Three of the twenty sampled questions look like a scoring error and are not. In each of them the gold passage sits in the top ten of the reranked e5 arm, at ranks 1, 6 and 8, while both arms that define the sample, the e5 first stage and the best stage-3 arm, miss it. This is reranking doing its job: a passage the first stage placed at rank 11 to 20 can be promoted to the top by the cross-encoder, and the question remains a failure for the two arms the population is defined on. The observation is that reranking rescues exactly this kind of question, not that a retrieved passage went uncredited.

The metric is exact-gold passage recall and MRR: a question counts as retrieved only when the specific gold passage appears within the top k. The pool is not duplicate-free. 76 pairs of passages are near-identical, by 0.90 character similarity after normalisation or by one text being wholly contained in the other, covering 139 of the 1,739 passages. Crediting a near-duplicate passage as a hit would move Recall@10 by at most 0.0024 on any stage-3 arm and by at most 0.0043 on the published stage-2 baselines (bm25 first stage 0.8422 to 0.8465, e5 first stage 0.9001 to 0.9015), and MRR@10 by at most 0.0022; no conclusion and no arm ordering changes, and the headline comparison moves from +0.0357 to +0.0343 with the same interval and sign. No credit rule was adopted: exact-gold is what the metric is defined as.

Limits: n = 20 from one cell of one pool, labelled by two AI annotators, one of whom designed the category scheme. The counts are descriptive for this cell. They are not an estimate of a failure rate for the pool, they do not generalise beyond it, and no human validation of the scheme exists yet.

## Roadmap

- **M1 (this)**: verified data, canonical gold-passage pool, BM25 baseline, duplicate + leakage gate
- **M1.5 (done, results/06-11)**: dense baseline (multilingual-e5-small fp32, exact cosine) vs BM25 with bootstrap CIs + sign test; chunking ablation (whole / window200 / sentence200, collapsed passage-level headline); strict per-set pool sensitivity; measured efficiency incl. peak RSS
- **M1.75 (results/12-13)**: cross-encoder reranking (mmarco-mMiniLMv2-L12-H384-v1, fp32) over BM25 / e5 / RRF first stages, with the mandatory RRF-without-rerank control, bootstrap CIs and sign tests; failure taxonomy: a pilot on 20 questions labelled by two AI annotators, reported in results/14_failure_taxonomy.md and summarised in the stage 3 section
- **M2**: Wikipedia-scale passage pool (Arabic Wikipedia, pinned dated dump, CC BY-SA), harder open-domain setting
- **M3+**: generation-side evaluation, MLQA test holdout evaluation
