"""Cold-encode timing for the stage-2 efficiency table (same config as the
final run: multilingual-e5-small fp32 ONNX, batch 8, 1 CPU).

Encodes every arm's texts and all questions WITHOUT using the disk cache,
appending one line per batch to results/encode_timing.jsonl:
  {kind, arm, n_texts, seconds}
Resume-safe: texts whose sha256(prefixed text) is already in the log are
skipped, so a killed run continues where it stopped. Per-arm encode_s for
the efficiency table = sum of batch seconds for that arm (+ query arm).
"""
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stage2 import chunking, encode  # noqa: E401

LOG = ROOT / 'results' / 'encode_timing.jsonl'
MODEL = 'multilingual-e5-small'

corpus = {r['doc_id']: r for r in
          (json.loads(l) for l in (ROOT / 'data' / 'built' / 'corpus.jsonl').read_text(encoding='utf-8').splitlines() if l.strip())}
questions = [json.loads(l) for l in (ROOT / 'data' / 'built' / 'questions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]

done = set()
if LOG.exists():
    for line in LOG.read_text(encoding='utf-8').splitlines():
        if line.strip():
            done.update(json.loads(line)['hashes'])

encode.load_real_embedder(MODEL, backend='onnx', model_dir='/downloads/e5-small-onnx', batch_size=8)


def run_unit(kind, arm, texts):
    prefix = 'query: ' if kind == 'query' else 'passage: '
    todo = [(t, hashlib.sha256((prefix + t).encode('utf-8')).hexdigest())
            for t in texts]
    todo = [(t, h) for t, h in todo if h not in done]
    for lo in range(0, len(todo), 8):
        batch = todo[lo:lo + 8]
        if not batch:
            break
        t0 = time.perf_counter()
        encode._EMBEDDER(MODEL, kind, [prefix + t for t, _ in batch])
        secs = time.perf_counter() - t0
        with open(LOG, 'a', encoding='utf-8') as f:
            f.write(json.dumps({'kind': kind, 'arm': arm, 'n_texts': len(batch),
                                'seconds': round(secs, 3),
                                'hashes': [h for _, h in batch]}) + '\n')
        done.update(h for _, h in batch)


for arm in chunking.ARMS:
    chunks, _ = chunking.build_chunk_corpus(corpus, arm)
    run_unit('passage', arm, [chunks[i]['text'] for i in sorted(chunks)])
    print('timed arm', arm, flush=True)
run_unit('query', 'all', [q['question'] for q in questions])
print('TIMING_DONE peak_rss_mb=%.1f' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), flush=True)
