# Data card - milestone 1 (canonical)

Every dataset used by this pipeline, with its exact revision, download URL,
license and SHA-256 checksum. All checksums are verified by
`src/download_data.py`; a mismatch aborts the run.

## The one passage unit

Across all three sets, **one passage = the context string attached to a
question as distributed upstream**: one ARCD paragraph, one TyDiQA-GoldP
passage, or one MLQA paragraph. Nothing is re-chunked. Passages are
deduplicated in the pool by a SHA-1 hash of their normalized text
(punctuation-stripping normalizer, `src/arabic_norm.py`); a passage shared by
two sets is stored once and stays in the pool.

Canonical M1 composition and counts (computed by the pipeline):

| Source | Split(s) used | Questions | Distinct passages |
| --- | --- | --- | --- |
| ARCD | train + validation as ONE eval set | 1,395 | 460 |
| TyDiQA-GoldP Arabic | dev (validation file) | 921 | 842 |
| MLQA Arabic | dev only | 517 | 439 |
| **Pool (unique, after cross-set dedupe)** | | **2,833** | **1,739** |

Multi-source passages: 2 (the Manchester United pair, ARCD/TyDiQA) - see
`results/01_duplicate_report.md`. Holdout: MLQA Arabic test (5,335 questions)
is reserved untouched; 2 ARCD-train and 3 TyDiQA pool passages also appear in
it (disclosed in the gate report).

## Gold mapping

In all three upstream formats each question record is attached to exactly one
context, so every question has exactly one gold passage **by construction**.
`src/build_pool.py` asserts this invariant on every run (a question resolving
to two different passage ids aborts the pipeline). No multi-gold handling was
needed in milestone 1.

## Sources

### ARCD - Arabic Reading Comprehension Dataset

- Publisher: Mozannar et al. (WANLP 2019), https://github.com/husseinmozannar/SOQAL
- Download: Hugging Face mirror `hsseinmz/arcd`, pinned revision `cc6906b`
  - `plain_text/train-00000-of-00001.parquet` - sha256 `8167f99702ed6b2457ba74b044b2b04bce61e70ac3df5fe46c0386a31a307490` - 693 rows
  - `plain_text/validation-00000-of-00001.parquet` - sha256 `a74775a55a6b13d8430c2127be32efeb5c463a201c864b876d6eec29067072f8` - 702 rows
  - both files together are the evaluation set (1,395 questions); the upstream split is arbitrary and no training is done
- License: **MIT** (HF dataset card tag and the SOQAL repository LICENSE). Passage text derives from Wikipedia (CC BY-SA).
- Citation: Mozannar, El Hajal, Maamary, Hajj. 2019. Neural Arabic Question Answering. WANLP.

### TyDiQA-GoldP (Arabic subset)

- Publisher: Google Research, https://github.com/google-research-datasets/tydiqa
- Download: Hugging Face mirror `google-research-datasets/tydiqa`, pinned
  revision `da78f23f`, `secondary_task` (= the GoldP task)
  - `secondary_task/validation-00000-of-00001.parquet` - sha256 `38760fbfc8fa4d0765026d56cfbb65a39231ad8cf5afef40f9c962a26bd3f94d` - **Arabic dev rows used for evaluation**
  - `secondary_task/train-00000-of-00001.parquet` - sha256 `8139944554bcd89f6c4b167b93c9a63ec44a6d97b8caebe049061f78fcc0e786` - counted only, not in the pool
- License: **Apache-2.0** (dataset repository LICENSE); passage text derives from Wikipedia (CC BY-SA)
- **Arabic filter (reproducible in `src/qa_sets.py`)**: keep rows whose
  upstream `id` starts with `arabic-`. Row counts are **computed in code**
  from the pinned parquets on every run (`qa_sets.tydi_counts`) and recorded
  in `results/01_duplicate_report.json` under `tydi_filter_counts`:
  - validation (dev): **921 Arabic rows out of 5,077** total
  - train: **14,805 Arabic rows out of 49,881** total (train downloaded only
    so this count is reproducible; not used in M1)
- Note: Google's original `storage.googleapis.com/tydiqa` URLs returned 403
  access-denied for anonymous download on 2026-12-02; the pinned HF mirror
  above is the working source (identical GoldP data, parquet encoding).
- Citation: Clark et al. 2020. TyDi QA. TACL 8.

### MLQA (Arabic subset)

- Publisher: Facebook Research / UCL, https://github.com/facebookresearch/MLQA
- Download: official archive `https://dl.fbaipublicfiles.com/MLQA/MLQA_V1.zip`
  - sha256 `246e8089933d13007fe80684d5c5c0713d6834cf8b3b4a0ec7c66f0a0d2baac8`
  - file used: `MLQA_V1/dev/dev-context-ar-question-ar.json` - **517 questions, used for evaluation**
  - `MLQA_V1/test/test-context-ar-question-ar.json` (5,335 questions): untouched
    holdout, read only to measure pool/test passage leakage for the disclosure note
- License: dataset **CC BY-SA 3.0** (MLQA GitHub README, license section).
  The MLQA repository's own code LICENSE is **CC BY-NC 4.0** and covers their
  code only; **no MLQA code is used in this repository** - all evaluation
  code here is original to this project.
- Citation: Lewis et al. 2020. MLQA: Evaluating Cross-lingual Extractive Question Answering. ACL.

### Arabic Wikipedia - verified, planned for the harder stage (not in M1)

- Publisher: Wikimedia Foundation, https://dumps.wikimedia.org/arwiki/
- License: text available under **CC BY-SA 4.0** and GFDL
  (https://dumps.wikimedia.org/legal.html)
- Status: license verified, dumps index reachable. The 'latest' folder moves
  daily, so the M2 stage must pin a dated dump folder. Not used in M1 numbers.

## Reproducibility notes

- `./run_milestone1.sh` performs the whole pipeline from a fresh clone
  (venv + single dependency `pyarrow`).
- Question counts loaded by the pipeline: ARCD 1,395 (train 693 + validation
  702), TyDiQA Arabic dev 921, MLQA Arabic dev 517 (total 2,833).
- Ranking is deterministic (score ties broken by passage id).
- No private or restricted data is used anywhere; everything above is public
  research data.
