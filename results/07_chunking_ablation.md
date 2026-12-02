# Stage 2 chunking ablation

Arms: whole passage (control), 200-word windows 50% overlap, sentence chunks
up to ~200 words. Gold maps to ALL chunks of its gold passage. Arms are never
mixed in one headline. **Headline ranking is collapsed passage-level**: each
passage is ranked at its best chunk, so k means k passages in every arm.

Measured finding: 93.16% of passages (1,620 of 1,739)
are identical across arms (one chunk in every arm); only 119 passages
split into more than one chunk in any arm.

## Headline per arm (collapsed passage-level)

| Arm | Chunks | Retriever | Recall@5 | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- | --- |
| whole | 1,739 | BM25 | 0.7953 | 0.8422 | 0.6784 |
| whole | 1,739 | multilingual-e5-small | 0.8666 | 0.9001 | 0.7478 |
| window200 | 1,934 | BM25 | 0.7967 | 0.8440 | 0.6793 |
| window200 | 1,934 | multilingual-e5-small | 0.8694 | 0.9001 | 0.7509 |
| sentence200 | 1,895 | BM25 | 0.7946 | 0.8412 | 0.6771 |
| sentence200 | 1,895 | multilingual-e5-small | 0.8697 | 0.9047 | 0.7502 |

Are the arms within noise of each other? window200 vs whole: delta +0.0000 with 95% CI [-0.0035, +0.0035] includes 0 - the arms are within noise of each other on this sample. sentence200 vs whole: delta +0.0046 with 95% CI [+0.0011, +0.0085] excludes 0 - sentence200 is measurably above on this sample.

## Long passages only (119 passages that split into >1 chunk; n = 209 questions)

| Arm | Retriever | Recall@5 | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- |
| whole | BM25 | 0.7321 | 0.7751 | 0.5592 |
| whole | multilingual-e5-small | 0.7512 | 0.8278 | 0.5979 |
| window200 | BM25 | 0.7656 | 0.8134 | 0.5886 |
| window200 | multilingual-e5-small | 0.7895 | 0.8565 | 0.6645 |
| sentence200 | BM25 | 0.7703 | 0.8086 | 0.6042 |
| sentence200 | multilingual-e5-small | 0.7990 | 0.8947 | 0.6548 |

## SECONDARY (labeled): chunk-level k, NOT the headline

Here k means k chunks (a passage may occupy several ranks). Shown only for
completeness; the headline above is collapsed passage-level.

| Arm | Retriever | Recall@5 | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- |
| window200 | multilingual-e5-small | 0.8673 | 0.8980 | 0.7497 |
| sentence200 | multilingual-e5-small | 0.8680 | 0.9043 | 0.7498 |
