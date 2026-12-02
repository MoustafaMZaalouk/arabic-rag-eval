# Stage 2 headline: dense retrieval vs BM25

Pool: {{POOL_DESC}}. Questions: {{N_Q}} (same as M1, per source and pooled).
Bootstrap: {{N_BOOT}} resamples, seed {{BOOT_SEED}}. MLQA test untouched.
Chunked arms are collapsed to passage level (best chunk ranks the passage);
bge-m3 was dropped (RAM: 1 CPU / ~1 GB), models run: {{MODELS_RUN}}.

| Arm | Retriever | Recall@5 | Recall@10 | MRR@10 | delta R@10 vs BM25 | 95% CI | sign test p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| whole (control) | BM25 | {{BM25_WHOLE_R5}} | {{BM25_WHOLE_R10}} | {{BM25_WHOLE_MRR}} | - | - | - |
| whole (control) | {{MODEL_NAME}} | {{DENSE_WHOLE_R5}} | {{DENSE_WHOLE_R10}} | {{DENSE_WHOLE_MRR}} | {{DELTA_R10}} | [{{CI_LO}}, {{CI_HI}}] | {{SIGN_P}} |

Per source: see results/02-style tables per set (arcd / tydiqa / mlqa) in the JSON sibling file.
