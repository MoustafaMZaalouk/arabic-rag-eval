# Stage 2 chunking ablation

Arms: whole passage (control), 200-word windows 50% overlap, sentence chunks
up to ~200 words. Gold maps to ALL chunks of its gold passage. Arms are never
mixed in one headline. **Headline ranking is collapsed passage-level**: each
passage is ranked at its best chunk, so k means k passages in every arm.

Measured finding: {{IDENTICAL_PCT}}% of passages ({{IDENTICAL_N}} of {{POOL_N}})
are identical across arms (one chunk in every arm); only {{LONG_N}} passages
split into more than one chunk in any arm.

## Headline per arm (collapsed passage-level)

| Arm | Chunks | Retriever | Recall@5 | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- | --- |
| whole | {{N_CHUNKS_WHOLE}} | BM25 | {{BM25_WHOLE_R5}} | {{BM25_WHOLE_R10}} | {{BM25_WHOLE_MRR}} |
| whole | {{N_CHUNKS_WHOLE}} | {{MODEL_NAME}} | {{DENSE_WHOLE_R5}} | {{DENSE_WHOLE_R10}} | {{DENSE_WHOLE_MRR}} |
| window200 | {{N_CHUNKS_WIN}} | BM25 | {{BM25_WIN_R5}} | {{BM25_WIN_R10}} | {{BM25_WIN_MRR}} |
| window200 | {{N_CHUNKS_WIN}} | {{MODEL_NAME}} | {{DENSE_WIN_R5}} | {{DENSE_WIN_R10}} | {{DENSE_WIN_MRR}} |
| sentence200 | {{N_CHUNKS_SENT}} | BM25 | {{BM25_SENT_R5}} | {{BM25_SENT_R10}} | {{BM25_SENT_MRR}} |
| sentence200 | {{N_CHUNKS_SENT}} | {{MODEL_NAME}} | {{DENSE_SENT_R5}} | {{DENSE_SENT_R10}} | {{DENSE_SENT_MRR}} |

Are the arms within noise of each other? {{ARMS_WITHIN_NOISE_STATEMENT}}

## Long passages only ({{LONG_N}} passages that split into >1 chunk; n = {{LONG_Q_N}} questions)

| Arm | Retriever | Recall@5 | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- |
| whole | BM25 | {{LONG_BM25_WHOLE_R5}} | {{LONG_BM25_WHOLE_R10}} | {{LONG_BM25_WHOLE_MRR}} |
| whole | {{MODEL_NAME}} | {{LONG_DENSE_WHOLE_R5}} | {{LONG_DENSE_WHOLE_R10}} | {{LONG_DENSE_WHOLE_MRR}} |
| window200 | BM25 | {{LONG_BM25_WIN_R5}} | {{LONG_BM25_WIN_R10}} | {{LONG_BM25_WIN_MRR}} |
| window200 | {{MODEL_NAME}} | {{LONG_DENSE_WIN_R5}} | {{LONG_DENSE_WIN_R10}} | {{LONG_DENSE_WIN_MRR}} |
| sentence200 | BM25 | {{LONG_BM25_SENT_R5}} | {{LONG_BM25_SENT_R10}} | {{LONG_BM25_SENT_MRR}} |
| sentence200 | {{MODEL_NAME}} | {{LONG_DENSE_SENT_R5}} | {{LONG_DENSE_SENT_R10}} | {{LONG_DENSE_SENT_MRR}} |

## SECONDARY (labeled): chunk-level k, NOT the headline

Here k means k chunks (a passage may occupy several ranks). Shown only for
completeness; the headline above is collapsed passage-level.

| Arm | Retriever | Recall@5 | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- |
| window200 | {{MODEL_NAME}} | {{CHUNK_DENSE_WIN_R5}} | {{CHUNK_DENSE_WIN_R10}} | {{CHUNK_DENSE_WIN_MRR}} |
| sentence200 | {{MODEL_NAME}} | {{CHUNK_DENSE_SENT_R5}} | {{CHUNK_DENSE_SENT_R10}} | {{CHUNK_DENSE_SENT_MRR}} |
