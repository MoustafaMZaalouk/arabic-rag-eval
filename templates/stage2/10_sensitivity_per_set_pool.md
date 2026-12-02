# Sensitivity: strict per-set pool

SENSITIVITY ANALYSIS - not the headline. Here each question is evaluated only
against the unique passages of its own set (strict per-set pool), instead of
the canonical shared pool. Labeled sensitivity per the stage-2 spec.

| Set | Pool size | Retriever | Recall@5 | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- | --- |
| arcd | {{POOL_ARCD}} | BM25 | {{ARCD_BM25_R5}} | {{ARCD_BM25_R10}} | {{ARCD_BM25_MRR}} |
| arcd | {{POOL_ARCD}} | {{MODEL_NAME}} | {{ARCD_DENSE_R5}} | {{ARCD_DENSE_R10}} | {{ARCD_DENSE_MRR}} |
| tydiqa | {{POOL_TYDI}} | BM25 | {{TYDI_BM25_R5}} | {{TYDI_BM25_R10}} | {{TYDI_BM25_MRR}} |
| tydiqa | {{POOL_TYDI}} | {{MODEL_NAME}} | {{TYDI_DENSE_R5}} | {{TYDI_DENSE_R10}} | {{TYDI_DENSE_MRR}} |
| mlqa | {{POOL_MLQA}} | BM25 | {{MLQA_BM25_R5}} | {{MLQA_BM25_R10}} | {{MLQA_BM25_MRR}} |
| mlqa | {{POOL_MLQA}} | {{MODEL_NAME}} | {{MLQA_DENSE_R5}} | {{MLQA_DENSE_R10}} | {{MLQA_DENSE_MRR}} |
