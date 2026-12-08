# Stage 3 interface (reranker + failure taxonomy) - contract for all pieces

Stage 3 adds a cross-encoder reranker over stage-2 first-stage rankings and a
failure taxonomy. Same hard rules as stages 1-2: no spend, free local models
only, no quantization, honest measured numbers only, MLQA test untouched,
AI-assistance disclosure kept. Review gate: Dr. Hesham, then Moustafa.

Owners: Rana = model cards/licenses/sample design; Khaled = pipeline/RRF/
caching; Mona = CIs/tables/taxonomy stats/CSV; integration agent = CI smoke
test, README stage-3 section, templates (this file).

## Pre-run gate (Dr. Hesham, implemented in scripts/verify_first_stage.py)

Before the stage-3 run: re-derive first-stage rankings at depth >= 50 from
the BM25 index and the e5 encode cache; ASSERT the re-derived top-10 equals
the committed stage-2 rank files for all 2,833 questions, both retrievers;
any mismatch stops the run. Report first-stage Recall@20 and Recall@50 per
source (results/first_stage_depth.json). GATE PASSED 2026-12-02.

## Inputs (already in the repo)

- `data/built/corpus.jsonl`, `data/built/questions.jsonl` (built by the M1
  pipeline; NOT committed - run `python -m src.run_all` first)
- `results/ranks/bm25-fts5__whole.jsonl` and
  `results/ranks/multilingual-e5-small@614241f6+onnx-fp32__whole.jsonl`:
  stage-2 whole-arm rankings. NOTE: ranked_passages is top-10 only after 4x
  overfetch - stage 3 needs top-50, so first-stage rankings are RE-DERIVED
  from the stored indexes/caches (BM25 re-run is cheap; e5-small re-search
  reads the encode-once cache, no re-encoding).

## rerankers.py (Rana: pin table) + rerank.py (Khaled: loader/scorer)

- `rerankers.RERANKERS: dict[str, dict]` = `{hf_id, revision, license,
  license_url, params, weights_bytes_fp32, max_seq_tokens, activation, notes}` - pinned HF
  revision, license and Arabic coverage checked on the model card.
- `rerankers.DROPPED_RERANKERS: dict[str, dict]` with recorded reasons. bge-reranker-v2-m3
  (~2.2 GB fp32) is expected to land here: RAM budget ~1.2 GB class machine,
  no quantization allowed. If NO multilingual cross-encoder fits fp32,
  report and stop - do not quantize.
- `rerank.set_reranker(fn, name=..., model=...)` - inject a fake scorer for CI
  (fn(model, pairs) -> list[float]).
- `rerank.score_pairs(model, pairs, cache_dir, batch_size=8) -> list[float]` -
  pairs are `(question_text, passage_text)`; disk cache keyed by
  `<cache_dir>/<model@rev8>/<sha256(question + NUL + passage)>.npy`, one file
  per pair, so
  re-runs and N=20/N=50 share scores. Report the model size on disk and
  measured peak RSS.

## fusion.py (Khaled)

- `fusion.rrf(rankings, k_rrf=60, k=10)`: rankings are lists of
  `[(id, first_stage_score)]`; only positions matter. score(pid) = sum over
  lists of 1/(k_rrf + rank), ranks 1-based, missing = no contribution, ties
  broken by id. k_rrf=60 (Cormack/Clarke/Buettcher 2009) recorded in every
  output header. `fusion.fuse_many(per_q_rankings, arms, k_rrf, k)` fuses
  per-question. Covered by a CI test with hand-computed values.

## run_stage3.py (Khaled)

Arms (passage-level, whole-passage arm only):

| arm | first stage | reranked |
| --- | --- | --- |
| bm25_rr | BM25 top-N | yes |
| e5_rr | e5-small top-N | yes |
| rrf | RRF(BM25, e5, k=60) | NO - mandatory control |
| rrf_rr | RRF top-N | yes |

- Dr. Hesham's arm plan (frozen): N=20 for ALL arms (BM25->rerank,
  e5->rerank, RRF->rerank) plus the mandatory RRF-without-rerank control;
  N=50 ONLY for the RRF first stage as depth sensitivity; N=50 for BM25/e5
  only if time remains, labeled EXTRA. Rerank replaces the order of the
  top-N by cross-encoder score; ranks below N keep first-stage order
  (standard cascade).
- Truncation rate per (first stage, N): fraction of questions whose gold is
  absent from the first-stage top-N - those are unrecoverable by reranking.
  Report it; also report first-stage recall@N (the rerank ceiling).
- Writes `results/ranks3/<arm>__N<N>.jsonl`: header row (arm, N, first stage,
  reranker key incl. pinned revision, seed, n_questions, truncation rate)
  then one row per question: qid, source, gold_pid, rank_first_stage,
  rank_final, top-10 pids.
- Efficiency: per-query rerank latency (mean over questions, measured),
  model size on disk, peak RSS (resource.getrusage), recorded to
  `results/efficiency3.jsonl`. Machine specs recorded verbatim.

## sampling.py (Rana) + metrics3.py (Mona)

- `sampling.stratified_sample(items, total=100, seed=20261202)` - items are
  (qid, source); largest-remainder proportional allocation, hash-ordered
  deterministic draw, same input -> same output.
- `sampling.moustafa_subset(sample)` - the deterministic 20-question subset.
  The function name and the `moustafa20` salt are historical: they name the
  sample, not a label set. The labels are two AI annotators', not the owner's.
- `sampling.agreement(labels_a, labels_b)` - percent agreement + n.
- `sampling.CATEGORIES`: a_gold_too_narrow, b_underspecified,
  c_lexical_morphological, d_near_duplicate, e_entity_number, f_other.

- Reuse metrics2: recall_mrr, recall_mrr_by_source, recall10_deltas,
  bootstrap_ci (10k, seed 20261202), sign_test_p, wins_losses.
- Significance: each reranked arm vs the e5-small whole-arm first stage
  (the stage-2 headline retriever); CIs on pooled Recall@10 delta; no
  "better" without a CI. Negative results reported as-is.
- Taxonomy stats: category counts over the labeled sample with the
  sample-size caveat; agreement between annotator A's and annotator B's
  independent label sets on the 20-question subset (percent agreement;
  report n).

## Failure taxonomy (Rana sample design, Mona CSV/stats)

- Population: questions where BOTH e5-small (whole arm) AND the best
  stage-3 arm miss the gold in the top 10. The "best arm" is chosen by the
  PRE-STATED RULE: highest pooled MRR@10 among stage-3 arms, recorded in the
  run config BEFORE any labeling starts (Dr. Hesham).
- Sample: 100 questions, deterministic, seeded (seed 20261202), stratified
  by source proportional to population per source.
- Categories: (a) gold too narrow, (b) underspecified question,
  (c) lexical/morphological mismatch, (d) near-duplicate passages,
  (e) entity/number confusion, (f) other.
- Committed CSV `results/15_failure_taxonomy.csv`:
  `qid,source,gold_rank_bm25,gold_rank_e5,gold_rank_best_arm,category,reason`
  (reason = one line). This is the reconciled consensus set; labels are by
  two AI annotators working with the author, the results page says so, and
  counts are reported with the n=20 caveat.
- `results/16_taxonomy_annotator_a_raw.csv`: annotator A's raw labels for the
  20-question subset (same schema).
- `results/17_taxonomy_annotator_b_raw.csv`: annotator B's independent raw
  labels for the same 20 questions (same schema); the pre-rule agreement
  figure is reported on the results page and recomputable from 16 and 17.
- `results/labels/`: the annotation instrument each annotator worked from
  (question, answers, gold, retrieved top-10 per arm) as `annotator_a_raw.csv`,
  `annotator_b_raw.csv` and `consensus.csv`, plus `referent_coding.csv`, the
  row-level (i)/(ii)/(iii) referent coding of all 20 questions.

## Templates (integration agent) -> rendered by scripts only

- `templates/stage3/12_stage3_headline.md` - arms x N table, CIs, sign
  tests, ceiling + truncation
- `templates/stage3/13_stage3_efficiency.md` - latency, model size, peak RSS
- `templates/stage3/14_failure_taxonomy.md` - category counts + agreement
- `tests/smoke_test_stage3.py` - offline CI with an injected fake reranker;
  `python -m tests.smoke_test_stage3`
