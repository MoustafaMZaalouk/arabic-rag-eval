# Stage 2 interface contract (integration owned by the GitHub agent)

Every stage-2 module lives in `src/stage2/` and keeps EXACTLY these
signatures so the pieces (Rana, Khaled, Mona) integrate without renames.
Pure Python + numpy only in `encode.py`/`dense_index.py`/`metrics2.py`;
the CI smoke test runs fully offline with a fake embedder.

## Inputs (produced by the M1 pipeline, `python -m src.run_all`)

- `data/built/corpus.jsonl`: `{doc_id, text, title, sources}` one row per
  unique passage (1,739 rows, canonical M1 pool).
- `data/built/questions.jsonl`: `{qid, source, split, question, title,
  answers, gold_doc_ids}` (2,833 rows; exactly one gold each).

## models.py (Rana)

- `MODELS: dict[str, dict]` keyed by short model name, each:
  `{hf_id, revision, license, license_url, dim, query_prefix,
   passage_prefix, max_seq_tokens, notes}`
- `list_models() -> dict` returns MODELS.
- Only free local models; revisions pinned.
- **Dr. Hesham's ladder (final)**: multilingual-e5-small is MANDATORY;
  multilingual-e5-base runs only if it fits RAM at batch size >= 8 on the
  target machine, otherwise e5-small alone with the reason recorded in the
  results. **bge-m3 is DROPPED from stage 2** (target machine: 1 CPU / ~1 GB
  RAM), no quantization; the reason is recorded in models.py and the results.

## chunking.py (Rana)

- `ARMS = ['whole', 'window200', 'sentence200']`
- `chunk_passage(text: str, arm: str) -> list[str]`
  - `whole`: the passage unchanged (control).
  - `window200`: 200-word windows, 50% overlap.
  - `sentence200`: sentence chunks up to ~200 words.
- `build_chunk_corpus(corpus: dict, arm: str) -> tuple[dict, dict]` returns
  `(chunks, parent_of)` where chunks is `{chunk_id: {text, parent_doc_id}}`
  and parent_of is `{chunk_id: doc_id}`.
- `gold_chunk_ids(questions: list, chunks: dict, parent_of: dict) -> dict`
  maps qid -> list of ALL chunk ids whose parent is the question's gold.
  Must assert: every gold passage has >= 1 chunk, every question maps to
  >= 1 gold chunk.

## encode.py (Khaled)

- `encode_texts(model: str, texts: list[str], cache_dir: str,
   kind: str) -> list[list[float]]`
  - `kind` is `'query'` or `'passage'`; the model's prefix from MODELS is
    prepended per its model card (e5: 'query: ' / 'passage: ').
  - Disk cache keyed by (model, kind, sha256 of prefixed text); L2-normalized
    float vectors out.
- The real implementation loads local HF models at pinned revisions. Tests
  inject a fake embedder via `set_embedder(fn)` (see tests/fake_embed.py).

## dense_index.py (Khaled)

- `class DenseIndex:`
  - `build(ids: list[str], vectors: list[list[float]]) -> None`
  - `search(query_vector: list[float], k: int) -> list[tuple[str, float]]`
  - Exact brute-force cosine similarity (no ANN), ties broken by id for
    determinism.

## metrics2.py (Mona)

- `ranks_from_run(index, questions, gold_map, k=10) -> dict[qid -> rank|None]`
  (gold hit = ANY of the question's gold chunk/passage ids in top-k; rank =
  best such position)
- `recall_mrr(ranks: dict) -> {recall@5, recall@10, mrr@10}`
- `bootstrap_ci(deltas: list[float], n_resamples=10000, seed=20261202)
   -> (lo, hi)` 95% percentile CI on the pooled Recall@10 delta
- `sign_test_p(wins: int, losses: int) -> float` (two-sided, exact binomial)
- `efficiency_row(...) -> dict` and `write_results(pages, templates_dir,
  out_dir)`: renders every file in `templates/stage2/` into `results/` under
  the SAME filename; templates use {{TOKEN}} placeholders and any token
  without a value is an error (no silent placeholders in committed results).

## run_stage2.py (Khaled)

- `main()`: for each arm x each model: chunk -> encode (cached, key = model
  revision + sha256 of prefixed text) -> exact index -> evaluate; plus BM25
  re-run per arm; then Mona's metrics + markdown. Never mixes chunked and
  whole results in one headline.
- Arms and models iterate from `chunking.ARMS` and the stage-2 ladder above.
- **Headline ranking (final decision)**: in chunked arms, collapse ranked
  chunks to passages with `chunking.collapse_to_docs` BEFORE Recall/MRR - a
  passage is ranked at its best chunk and k means k passages in every arm.
  Chunk-level k is allowed only as a labeled secondary table. Covered by a CI
  test: a passage with 3 chunks in the top 10 occupies exactly 1 rank.
- **Long-passage table**: the run reports that 93.16% of passages are
  identical across arms (1,620 of 1,739; measured on the canonical pool) and
  adds a per-arm table on LONG passages only (the 119 that split into >1
  chunk in any arm). If arm differences are within noise, say so plainly.

## Results files (templates/stage2/, rendered by metrics2.write_results)

- `06_stage2_headline.md` - headline table with 95% CIs + sign test
  (chunked arms: collapsed passage-level)
- `07_chunking_ablation.md` - per-arm table (dense and BM25 per arm,
  collapsed) + labeled secondary chunk-level table + long-passages-only table
- `08_examples_stage2.md` - 4 examples dense beats BM25, 2 BM25 beats dense
- `09_efficiency.md` - encode/index/query cost per arm x model
- `10_sensitivity_per_set_pool.md` - strict per-set pool, labeled sensitivity

## Hard rules (from the stage-2 spec)

- MLQA test stays untouched everywhere.
- Same questions/metrics as M1; per source and pooled.
- Bootstrap: 10,000 resamples, pinned seed 20261202.
- No spend, no fabricated numbers, no GitHub push until the user's OK.
