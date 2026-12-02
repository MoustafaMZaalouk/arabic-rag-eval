# Sensitivity: strict per-set pool

SENSITIVITY ANALYSIS - not the headline. Here each question is evaluated only
against the unique passages of its own set (strict per-set pool), instead of
the canonical shared pool. Labeled sensitivity per the stage-2 spec.

| Set | Pool size | Retriever | Recall@5 | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- | --- |
| arcd | 460 | BM25 | 0.8695 | 0.9118 | 0.7248 |
| arcd | 460 | multilingual-e5-small | 0.9054 | 0.9391 | 0.7528 |
| tydiqa | 842 | BM25 | 0.8806 | 0.9066 | 0.8260 |
| tydiqa | 842 | multilingual-e5-small | 0.9783 | 0.9870 | 0.9407 |
| mlqa | 439 | BM25 | 0.7137 | 0.7524 | 0.5971 |
| mlqa | 439 | multilingual-e5-small | 0.8259 | 0.8569 | 0.7252 |
