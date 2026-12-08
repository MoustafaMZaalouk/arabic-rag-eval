# Stage 3: cross-encoder reranking

Same canonical pool as stages 1-2: 1,739 unique gold passages, 2,833
questions (ARCD train+validation as one eval set, TyDiQA-GoldP Arabic dev,
MLQA Arabic dev; **MLQA Arabic test untouched**). Each first stage supplies
its top N=20 passages per question and the reranker re-scores those pairs.
RRF(BM25, e5, k=60) without reranking is the mandatory fusion control: the
reranker effect is measured against it, not against e5 alone.

Reranker: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` @ `1427fd65`
(470,883,696 bytes of fp32 ONNX weights, no quantization, 512-token pair
limit). One reranker only; these results say nothing about rerankers in
general. Model-card licence: `license: apache-2.0` (verbatim), card at the
pinned revision
https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/raw/1427fd652930e4ba29e8149678df786c240d8825/README.md
(checked 4 Dec 2026). Arabic is listed among the card's languages. The
model was trained on machine-translated mMARCO, so it is out-of-domain for
Arabic Wikipedia QA. Arabic quality is measured only on this repo's pool
and question sets (3 public Wikipedia-based QA sets); it is not claimed
beyond them.

Statistics: paired bootstrap, 10,000 resamples, seed 20261202; two-sided
sign test on per-question R@10 differences where reported.

## Pooled results (2,833 questions)

| Arm | R@1 | R@5 | R@10 | MRR@10 |
| --- | --- | --- | --- | --- |
| RRF(BM25, e5, k=60) control, no rerank | 0.6580 | 0.8690 | 0.9125 | 0.7509 |
| BM25 -> rerank (N=20) | 0.7282 | 0.8549 | 0.8652 | 0.7853 |
| e5 -> rerank (N=20) | 0.7451 | 0.8923 | 0.9128 | 0.8117 |
| RRF -> rerank (N=20) | 0.7554 | 0.9135 | 0.9358 | 0.8255 |

First stages alone (same pool, from the committed stage-1/2 results):

| First stage | R@5 | R@10 | MRR@10 |
| --- | --- | --- | --- |
| BM25 | 0.7953 | 0.8422 | 0.6784 |
| e5-small | 0.8666 | 0.9001 | 0.7478 |

## Confidence intervals and sign tests (paired bootstrap 10k, seed 20261202)

| Comparison | R@1 delta | R@10 delta | R@10 95% CI | MRR@10 delta | Sign test |
| --- | --- | --- | --- | --- | --- |
| e5 -> rerank vs e5 alone | +0.0893 | +0.0127 | [+0.0067, +0.0191] | +0.0639 | - |
| RRF -> rerank vs RRF control | +0.0974 | +0.0233 | [+0.0159, +0.0307] | +0.0747 | 89 wins / 23 losses, p = 2.4e-10 |
| BM25 -> rerank vs BM25 alone | - | +0.0229 | [+0.0166, +0.0297] | +0.1068 | - |
| RRF control vs e5 alone | - | +0.0124 | [+0.0028, +0.0219] | - | - |
| BM25 -> rerank vs e5 alone | - | -0.0349 | [-0.0473, -0.0222] | - | - |

## What this shows - and what it does not

- Reranking improves **ranking at the top** (R@1, MRR@10) on every arm.
  The R@10 gains are small, because a reranker can only reorder what the
  first stage already retrieved.
- The reranker effect is measured against the RRF control, not against e5
  alone. Fusion alone adds +0.0124 R@10 over e5 (95% CI
  [+0.0028, +0.0219]), about a third (+0.0124 of +0.0357) of RRF ->
  rerank's edge over e5; the rest comes from reranking (+0.0233 over the
  RRF control).
- BM25 -> rerank stays below the e5 first stage on R@10 (-0.0349,
  95% CI [-0.0473, -0.0222]). Negative result, reported as-is.
- Per source: ARCD and MLQA gain most. TyDiQA shows no gain or a marginal
  loss (e5 alone R@10 0.9859, e5 -> rerank 0.9859, RRF -> rerank 0.9805).
  MLQA remains the hardest set (RRF -> rerank R@10 0.8317).

## Ceilings, truncation and depth

- Gold outside first-stage top 20: BM25 12.9%, e5 7.6%, RRF 5.2%. Those
  questions are unrecoverable by reranking at N=20 no matter how good the
  reranker is.
- Truncation: 3.75% of pairs exceed 512 tokens and are truncated.
- First-stage ceilings (results/first_stage_depth.json, re-derived from the
  BM25 index and the e5 embedding cache; the re-derived top-10 matches the
  committed stage-2 rank files for all 2,833 questions on both retrievers):
  Recall@20 = 0.8712 (BM25) / 0.9245 (e5) / 0.9478 (RRF); Recall@50 =
  0.9040 (BM25) / 0.9506 (e5) / 0.9672 (RRF).
- N=50 depth sensitivity was not run (compute and time limit: the build
  sandbox pauses between calls). First-stage Recall@50 is reported as the
  ceiling instead. Recall@50 minus Recall@20 is +3.3 (BM25), +2.6 (e5),
  +1.9 (RRF) points, so extra depth could add at most that much recall;
  the gain actually realised at N=50 is unknown. Reranker pair scores come from one
  configuration: mmarco-mMiniLMv2-L12-H384-v1 @1427fd65, fp32 ONNX,
  104,454 pairs, no quantization.

## Reproduce

`python -m src.stage3.run_stage3` reruns the whole stage from the committed
data and caches (pair-score cache keyed by model revision + query hash +
passage hash, so re-runs only re-score what changed). The offline smoke
test `python -m tests.smoke_test_stage3` uses a fake reranker and needs no
downloads or model weights; it also runs in CI. Efficiency measurements:
results/13_stage3_efficiency.md. The failure taxonomy is a pilot on 20 questions labelled by two AI annotators, disclosed in the README stage 3 section and reported in results/14_failure_taxonomy.md.
