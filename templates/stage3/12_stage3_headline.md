# Stage 3 headline: cross-encoder reranking (TEMPLATE - render with measured numbers only)

First stages on the whole-passage arm (canonical pool 1,739 / 2,833 questions,
MLQA test untouched). Reranker: {{RERANKER_NAME}} @ {{RERANKER_REVISION}}
({{RERANKER_LICENSE}}), fp32, no quantization. Bootstrap: 10,000 resamples,
seed 20261202; sign test and CIs are vs the e5-small first stage.

| Arm | N | Recall@5 | Recall@10 | MRR@10 | delta R@10 vs e5 | 95% CI | sign test p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 (first stage) | - | {{BM25_R5}} | {{BM25_R10}} | {{BM25_MRR}} | - | - | - |
| e5-small (first stage) | - | {{E5_R5}} | {{E5_R10}} | {{E5_MRR}} | - | - | - |
| RRF(BM25, e5, k=60) control, no rerank | - | {{RRF_R5}} | {{RRF_R10}} | {{RRF_MRR}} | {{RRF_DELTA}} | [{{RRF_CI_LO}}, {{RRF_CI_HI}}] | {{RRF_SIGN_P}} |
| BM25 -> rerank | 20 | {{BM25RR20_R5}} | {{BM25RR20_R10}} | {{BM25RR20_MRR}} | {{BM25RR20_DELTA}} | [{{BM25RR20_CI_LO}}, {{BM25RR20_CI_HI}}] | {{BM25RR20_SIGN_P}} |
| BM25 -> rerank | 50 | {{BM25RR50_R5}} | {{BM25RR50_R10}} | {{BM25RR50_MRR}} | {{BM25RR50_DELTA}} | [{{BM25RR50_CI_LO}}, {{BM25RR50_CI_HI}}] | {{BM25RR50_SIGN_P}} |
| e5 -> rerank | 20 | {{E5RR20_R5}} | {{E5RR20_R10}} | {{E5RR20_MRR}} | {{E5RR20_DELTA}} | [{{E5RR20_CI_LO}}, {{E5RR20_CI_HI}}] | {{E5RR20_SIGN_P}} |
| e5 -> rerank | 50 | {{E5RR50_R5}} | {{E5RR50_R10}} | {{E5RR50_MRR}} | {{E5RR50_DELTA}} | [{{E5RR50_CI_LO}}, {{E5RR50_CI_HI}}] | {{E5RR50_SIGN_P}} |
| RRF -> rerank | 20 | {{RRFRR20_R5}} | {{RRFRR20_R10}} | {{RRFRR20_MRR}} | {{RRFRR20_DELTA}} | [{{RRFRR20_CI_LO}}, {{RRFRR20_CI_HI}}] | {{RRFRR20_SIGN_P}} |
| RRF -> rerank | 50 | {{RRFRR50_R5}} | {{RRFRR50_R10}} | {{RRFRR50_MRR}} | {{RRFRR50_DELTA}} | [{{RRFRR50_CI_LO}}, {{RRFRR50_CI_HI}}] | {{RRFRR50_SIGN_P}} |

## Rerank ceiling and truncation

| First stage | N | recall@N (ceiling) | truncation rate (gold missing from top-N) |
| --- | --- | --- | --- |
| BM25 | 20 | {{BM25_CEIL20}} | {{BM25_TRUNC20}} |
| BM25 | 50 | {{BM25_CEIL50}} | {{BM25_TRUNC50}} |
| e5-small | 20 | {{E5_CEIL20}} | {{E5_TRUNC20}} |
| e5-small | 50 | {{E5_CEIL50}} | {{E5_TRUNC50}} |
| RRF | 20 | {{RRF_CEIL20}} | {{RRF_TRUNC20}} |
| RRF | 50 | {{RRF_CEIL50}} | {{RRF_TRUNC50}} |

Per-source numbers: results/12_stage3_headline_per_source.json.
