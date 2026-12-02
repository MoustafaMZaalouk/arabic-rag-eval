"""Warm the encode-once disk cache for all stage-2 arms + questions.

Progress is saved per batch by encode.encode_texts, so this script is safe
to re-run after a kill: cached vectors are never re-encoded. The final
measured run (run_stage2) then completes with 100% cache hits.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stage2 import chunking, encode  # noqa: E401

corpus = {r['doc_id']: r for r in
          (json.loads(l) for l in (ROOT / 'data' / 'built' / 'corpus.jsonl').read_text(encoding='utf-8').splitlines() if l.strip())}
questions = [json.loads(l) for l in (ROOT / 'data' / 'built' / 'questions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]

encode.load_real_embedder('multilingual-e5-small', backend='onnx',
                          model_dir='/downloads/e5-small-onnx', batch_size=8)
cache = str(ROOT / 'results' / 'embed_cache')
t0 = time.perf_counter()
for arm in chunking.ARMS:
    chunks, _ = chunking.build_chunk_corpus(corpus, arm)
    texts = [chunks[i]['text'] for i in sorted(chunks)]
    encode.encode_texts('multilingual-e5-small', texts, cache, 'passage', batch_size=8)
    print('arm %s: %d passages cached (%.0fs elapsed)' % (arm, len(texts), time.perf_counter() - t0), flush=True)
encode.encode_texts('multilingual-e5-small', [q['question'] for q in questions], cache, 'query', batch_size=8)
print('queries cached: %d' % len(questions), flush=True)
print('WARM_DONE total_seconds=%.1f' % (time.perf_counter() - t0), flush=True)
