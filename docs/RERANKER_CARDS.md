# Reranker candidates (checked 2026-12-02 from Hugging Face API and model cards)

Budget: fits about 1.2 GB RAM at fp32, no quantization, free, multilingual with Arabic coverage on the card.

| Model | License | Params / fp32 weights | Arabic on card | Decision |
|---|---|---|---|---|
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 @ 1427fd65... | Apache-2.0 | 117.6M / 470.6 MB | yes (mMARCO, machine-translated, "ar" tag) | **Selected** |
| Alibaba-NLP/gte-multilingual-reranker-base | Apache-2.0 | 306M / ~1.22 GB | multilingual | Dropped: size |
| jinaai/jina-reranker-v2-base-multilingual | CC-BY-NC-4.0 | 278M | multilingual | Dropped: NC license, custom code |
| BAAI/bge-reranker-v2-m3 | Apache-2.0 | 568M / 2.27 GB | multilingual | Dropped: size |
| BAAI/bge-reranker-base | MIT | 278M | en/zh only | Dropped: no Arabic |
| amberoad/bert-multilingual-passage-reranking-msmarco | Apache-2.0 | ~670 MB | not covered | Not selected |

Selected model, measured here (fp32, torch 2.14 CPU, 1 thread, 512-token pairs, script `docs/rerank_probe.py`):
peak RSS 913 MB after load, 1063 MB at batch 8 (2.13 s per batch), 1219 MB at batch 20 (borderline). Use batch <= 8.
Latency is from a 1-CPU sandbox and is indicative only; the pipeline must re-measure on the target machine.

Caveats: training data is machine-translated MS MARCO, not native Arabic, so Arabic quality is unverified until our
own numbers exist. Output is a raw logit; rank by it. Tokenizer sha256 and params are in `src/stage3/rerankers.py`.
Indicative truncation at 512 tokens (query + gold passage only, 2,833 questions from a non-canonical build): 92 of 2,833 (3.2%),
median pair length 154 tokens. Real candidates include non-gold passages, so the pipeline must report its own rate.

## Verbatim license line (Dr. Hesham's requirement)

Card at pinned revision 1427fd652930e4ba29e8149678df786c240d8825 states
verbatim: `license: apache-2.0`. Card URL at the pinned revision:
https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/raw/1427fd652930e4ba29e8149678df786c240d8825/README.md
The card lists `ar` among its languages; the model was trained on
machine-translated mMARCO, so Arabic quality on native text is verified only
by this repository's own measurements, not by the card.
