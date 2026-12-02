"""Pinned free local dense models for stage 2 (interface: see STAGE2_INTERFACE.md).
Facts read from each model's Hugging Face page and files on 2026-12-02; no model
is loaded or run here. Prefix rule from the model cards: e5 models need
"query: " on queries and "passage: " on passages/chunks; bge-m3 needs none."""

def _e5(size, rev, dim, params, wbytes, tok):
    hf_id = "intfloat/multilingual-e5-" + size
    return {
        "hf_id": hf_id, "revision": rev, "license": "MIT",
        "license_url": "https://huggingface.co/" + hf_id,
        "dim": dim, "query_prefix": "query: ", "passage_prefix": "passage: ",
        "max_seq_tokens": 512, "params_m": float(params.replace(",", "")) / 1e6,
        "notes": ("mean pooling, L2-normalize; %s parameters; model.safetensors %s bytes; "
                  "tokenizer.json sha256 %s; card: omitting the prefixes degrades performance; "
                  "CPU: planned to run. Citation: Wang et al. 2024, arXiv:2402.05672.") % (params, wbytes, tok),
    }

MODELS = {
    "multilingual-e5-small": _e5("small", "614241f622f53c4eeff9890bdc4f31cfecc418b3", 384,
                                 "117,654,272", "470,641,600",
                                 "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
    # Ladder (Dr. Hesham, stage 2): e5-small is mandatory. e5-base runs ONLY if it encodes at batch size >= 8
    # within available RAM on the target machine; otherwise drop it and record the reason in the results.
    "multilingual-e5-base": _e5("base", "d128750597153bb5987e10b1c3493a34e5a4502a", 768,
                                "278,044,162", "1,112,201,288",
                                "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626"),
}

# Dropped from stage 2 (decision: Dr. Hesham). Recorded so results can state the reason.
DROPPED = {"bge-m3": {"hf_id": "BAAI/bge-m3", "revision": "5617a9f61b028005a4858fdac845db406aefb181",
                      "license": "MIT",
                      "reason": "RAM: the build machine has 1 CPU and about 1 GB of RAM and the weights are 2,271,145,830 bytes; "
                                "no quantization used. Not run, no result."}}

def list_models():
    return MODELS

def cache_key(model, kind, text):
    """Encode-once cache key: model repo + pinned revision + kind + sha256 of the PREFIXED text."""
    import hashlib
    m = MODELS[model]
    prefixed = (m["query_prefix"] if kind == "query" else m["passage_prefix"]) + text
    return hashlib.sha256(f"{m['hf_id']}@{m['revision']}\x00{kind}\x00{prefixed}".encode("utf-8")).hexdigest()
