# Dense models for stage 2 (pinned, read from Hugging Face on 2026-12-02)

Stage-2 decision (Dr. Hesham): bge-m3 is DROPPED (RAM: 1 CPU / about 1 GB on the build machine, 2.27 GB weights; no quantization). It stays in the table below only as a record. Ladder: multilingual-e5-small mandatory; multilingual-e5-base only if it encodes at batch size >= 8 within RAM, else e5-small alone with the reason recorded. Encode once; cache key = model repo + pinned revision + kind + sha256 of the prefixed text (models.cache_key).

| | multilingual-e5-small | multilingual-e5-base | bge-m3 |
|---|---|---|---|
| repo | intfloat/multilingual-e5-small | intfloat/multilingual-e5-base | BAAI/bge-m3 |
| pinned revision | 614241f622f53c4eeff9890bdc4f31cfecc418b3 | d128750597153bb5987e10b1c3493a34e5a4502a | 5617a9f61b028005a4858fdac845db406aefb181 |
| license (HF metadata) | MIT | MIT | MIT |
| gated / private | no / no | no / no | no / no |
| embedding dim | 384 | 768 | 1024 |
| parameters (safetensors total) | 117,654,272 | 278,044,162 | not listed by the API |
| weights file | model.safetensors 470,641,600 B | model.safetensors 1,112,201,288 B | pytorch_model.bin 2,271,145,830 B |
| max sequence | 512 tokens | 512 tokens | 8,192 tokens |
| pooling / normalize | mean / yes | mean / yes | CLS / yes |
| query prefix | `query: ` | `query: ` | none |
| passage prefix | `passage: ` | `passage: ` | none |
| tokenizer.json sha256 | 0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39 | 62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626 | 21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08 |

Prefix rule (model cards): e5 models need `query: ` on queries and `passage: ` on passages or chunks, "otherwise you will see a performance degradation". bge-m3 needs no instruction. Pin the revisions above in every download (`from_pretrained(repo, revision=...)`); never use `main`.

bge-m3 on CPU: run it only if it fits the timebox. It has about 2.27 GB of weights and is a large XLM-R model; time e5-base first on the target machine and extrapolate from that measurement. Use the dense output only, to compare like with like. The sandbox used to write this has 1 CPU and about 1 GB of RAM, so no model was run or timed here; no speed or accuracy number comes from this document.

Citations: Wang et al. 2024, Multilingual E5 Text Embeddings: A Technical Report (arXiv:2402.05672); Chen et al. 2024, BGE M3-Embedding (arXiv:2402.03216).
Licenses are the `license` tag in each model's Hugging Face metadata and card header; not confirmed with the authors; not legal advice.
