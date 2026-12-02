# Stage 3 efficiency (TEMPLATE - all values measured at run time)

Hardware: {{HW_DESC}}. Reranker: {{RERANKER_NAME}} @ {{RERANKER_REVISION}},
fp32, no quantization. Weights on disk: {{WEIGHTS_MB}} MB.

| Measure | N=20 | N=50 |
| --- | --- | --- |
| Mean rerank latency per query (ms, pairs scored = N) | {{LAT20_MS}} | {{LAT50_MS}} |
| Pairs scored per question | 20 | 50 |

Peak RSS during reranking: {{PEAK_RSS_MB}} MB (RAM budget ~1.2 GB class
machine). First-stage costs: see results/09_efficiency.md (stage 2).

Dropped / skipped (reasons recorded, no quantization):
{{DROPPED_LIST}}
