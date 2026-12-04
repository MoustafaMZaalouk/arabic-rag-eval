# Stage 3 efficiency

Reranker: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` @ `1427fd65`, fp32
ONNX, weights on disk 470,883,696 bytes, no quantization. Hardware: 1 CPU
sandbox (the same machine class as stages 1-2).

Latency and memory, as measured: 179.3 ms/pair on a 160-pair random sample
(batch 8, 1 CPU), peak RSS 1,275 MB; production run observed roughly 36 to
250 ms/pair depending on length; no complete log kept. No total scoring
time is reported: the production run was spread across sandbox cycles and
not logged end to end.

Truncation: 3.75% of pairs exceed 512 tokens and are truncated.

First-stage costs (BM25 indexing and e5-small encoding, including their
peak RSS) are unchanged from stage 2: results/09_efficiency.md.

Dropped or skipped during stage 3, reasons recorded: N=50 reranking for all
arms (compute and time limit; first-stage Recall@50 reported as ceiling
instead), quantization (never applied, fp32 only), larger multilingual
rerankers (RAM; see docs/RERANKER_CARDS.md).
