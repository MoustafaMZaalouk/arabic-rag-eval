# Stage 2 efficiency

Hardware: 1 vCPU (AMD EPYC 9655 96-Core Processor), 2,041,292 kB RAM total / ~1.6 GB available at run time, Linux sandbox. Model: multilingual-e5-small @ 614241f622f53c4eeff9890bdc4f31cfecc418b3.

| Arm | Chunks | Texts encoded | Encode time (s, incremental*) | Index build (s) | Index size (MB) | Avg query (ms) | Peak RAM (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| whole | 1,739 | 1,739 | 172.3 | 0.02 | 5.3 | 0.83 | 916 |
| window200 | 1,934 | 314 | 36.2 | 0.02 | 5.9 | 0.94 | 941 |
| sentence200 | 1,895 | 261 | 28.6 | 0.02 | 5.8 | 0.94 | 952 |

* Incremental in arm order whole -> window200 -> sentence200: only texts not
already encoded for an earlier arm were measured (93.16% of passages are
identical across arms, so window200 adds 314 new texts and
sentence200 adds 261). Standalone-cold ESTIMATE at the measured
median 0.103 s/text: whole ~179 s, window200
~199 s, sentence200 ~195 s. The whole-arm figure
includes the one-time first-inference warmup (first batch 1.191 s vs
0.823 s median, ~0.4 s).

BM25 reference: index build - s, avg query 1.93 (in-memory FTS5: build+search per arm, build not timed separately) ms, index size - (in-memory FTS5, not persisted) MB.

Query encoding (2,833 questions, cold): 14.4 s. All encode times measured on the run machine and config (fp32 ONNX, batch 8, no quantization); the final evaluation run reads the encode-once disk cache, so vectors are encoded exactly once across arms and re-runs. Index size is the in-RAM float64 matrix.

Measured peak RSS 1,196.7 MB during cold encoding (fp32 ONNX, batch 8) and 952 MB in the final evaluation run: this config does not run on a strict 1 GB machine.

Skipped: multilingual-e5-base (estimated need 1,746 MB > 1,024 MB RAM budget at batch size >= 8; quantization not allowed by the stage-2 decision); bge-m3 dropped (RAM, 2.27 GB weights).
