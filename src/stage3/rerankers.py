"""Pinned free local cross-encoder rerankers for stage 3.
Card facts read from the Hugging Face API/cards on 2026-12-02. Measurements for the selected model
were taken on a 1-CPU, ~2 GB-visible sandbox (see notes); they are indicative, not a benchmark."""

RERANKERS = {
    "mmarco-mMiniLMv2-L12-H384-v1": {
        "hf_id": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "revision": "1427fd652930e4ba29e8149678df786c240d8825",
        "license": "Apache-2.0",
        "license_url": "https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "params": 117641603, "weights_bytes_fp32": 470592698,
        "max_seq_tokens": 512, "activation": "identity (raw logit; rank by logit)",
        "notes": ("XLMRobertaForSequenceClassification, 1 logit, 12 layers, hidden 384. Base: "
                  "nreimers/mMiniLMv2-L12-H384-distilled-from-XLMR-Large. Trained on mMARCO "
                  "(MACHINE-TRANSLATED MS MARCO, 14 languages incl. ar); card says it 'performs also well "
                  "for other languages'. Arabic quality on native text is UNVERIFIED until our own numbers exist. "
                  "tokenizer.json sha256 62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626. "
                  "Measured fp32 (torch 2.14 CPU, 1 thread, 512-token pairs): peak RSS 913 MB after load, "
                  "1063 MB at batch 8 (2.13 s/batch, ~0.27 s/pair), 1219 MB at batch 20. Use batch <= 8."),
    },
}

DROPPED_RERANKERS = {
    "Alibaba-NLP/gte-multilingual-reranker-base": {"license": "Apache-2.0",
        "reason": "Size: 305,959,681 params; fp32 is about 1.22 GB of weights alone (card ships F16, 611,934,706 B). Does not fit ~1.2 GB at fp32. No quantization."},
    "jinaai/jina-reranker-v2-base-multilingual": {"license": "CC-BY-NC-4.0",
        "reason": "Non-commercial license, requires custom code, 278M params."},
    "BAAI/bge-reranker-v2-m3": {"license": "Apache-2.0",
        "reason": "Size: 567.8M params, 2,271,071,852 B fp32 weights."},
    "BAAI/bge-reranker-base": {"license": "MIT",
        "reason": "Card lists only English and Chinese; no Arabic coverage."},
    "amberoad/bert-multilingual-passage-reranking-msmarco": {"license": "Apache-2.0",
        "reason": "English MS MARCO fine-tune of multilingual BERT, ~670 MB weights; Arabic not covered by the card."},
}

def list_rerankers():
    return RERANKERS
