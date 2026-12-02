# Stage 2 efficiency

Hardware: {{HW_DESC}}. Model: {{MODEL_NAME}} @ {{MODEL_REVISION}}.

| Arm | Chunks | Texts encoded | Encode time (s, incremental*) | Index build (s) | Index size (MB) | Avg query (ms) | Peak RAM (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| whole | {{N_CHUNKS_WHOLE}} | {{NEW_WHOLE}} | {{ENC_WHOLE_S}} | {{IDX_WHOLE_S}} | {{IDX_WHOLE_MB}} | {{Q_WHOLE_MS}} | {{RAM_WHOLE_MB}} |
| window200 | {{N_CHUNKS_WIN}} | {{NEW_WIN}} | {{ENC_WIN_S}} | {{IDX_WIN_S}} | {{IDX_WIN_MB}} | {{Q_WIN_MS}} | {{RAM_WIN_MB}} |
| sentence200 | {{N_CHUNKS_SENT}} | {{NEW_SENT}} | {{ENC_SENT_S}} | {{IDX_SENT_S}} | {{IDX_SENT_MB}} | {{Q_SENT_MS}} | {{RAM_SENT_MB}} |

* Incremental in arm order whole -> window200 -> sentence200: only texts not
already encoded for an earlier arm were measured (93.16% of passages are
identical across arms, so window200 adds {{NEW_WIN}} new texts and
sentence200 adds {{NEW_SENT}}). Standalone-cold ESTIMATE at the measured
median {{MEDIAN_TEXT_S}} s/text: whole ~{{EST_WHOLE_S}} s, window200
~{{EST_WIN_S}} s, sentence200 ~{{EST_SENT_S}} s. The whole-arm figure
includes the one-time first-inference warmup (first batch 1.191 s vs
0.823 s median, ~0.4 s).

BM25 reference: index build {{BM25_IDX_S}} s, avg query {{BM25_Q_MS}} ms, index size {{BM25_IDX_MB}} MB.

Query encoding (2,833 questions, cold): {{ENC_QUERY_S}} s. All encode times measured on the run machine and config (fp32 ONNX, batch 8, no quantization); the final evaluation run reads the encode-once disk cache, so vectors are encoded exactly once across arms and re-runs. Index size is the in-RAM float64 matrix.

{{PEAK_RSS_LINE}}

Skipped: multilingual-e5-base (estimated need 1,746 MB > 1,024 MB RAM budget at batch size >= 8; quantization not allowed by the stage-2 decision); bge-m3 dropped (RAM, 2.27 GB weights).
