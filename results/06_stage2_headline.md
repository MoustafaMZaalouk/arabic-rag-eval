# Stage 2 headline: dense retrieval vs BM25

Pool: canonical M1 pool: 1,739 unique passages (ARCD train+validation, TyDiQA Arabic dev, MLQA Arabic dev); shared passages stored once. Questions: 2,833 (same as M1, per source and pooled).
Bootstrap: 10,000 resamples, seed 20261202. MLQA test untouched.
Chunked arms are collapsed to passage level (best chunk ranks the passage);
bge-m3 was dropped (RAM: 1 CPU / ~1 GB), models run: multilingual-e5-small fp32 (ONNX, no quantization); e5-base skipped (estimated 1,746 MB > 1,024 MB RAM budget at batch>=8).

| Arm | Retriever | Recall@5 | Recall@10 | MRR@10 | delta R@10 vs BM25 | 95% CI | sign test p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| whole (control) | BM25 | 0.7953 | 0.8422 | 0.6784 | - | - | - |
| whole (control) | multilingual-e5-small | 0.8666 | 0.9001 | 0.7478 | +0.0579 | [+0.0445, +0.0713] | 4.34e-17 |

Per source: see results/02-style tables per set (arcd / tydiqa / mlqa) in the JSON sibling file.
