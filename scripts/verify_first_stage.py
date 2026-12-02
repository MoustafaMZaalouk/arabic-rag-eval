"""Stage-3 pre-run gate (Dr. Hesham): re-derive first-stage rankings at depth
>= 50 from the BM25 index and the e5-small encode cache, then ASSERT the
re-derived top-10 equals the committed stage-2 rank files for every question
and both retrievers. Any mismatch stops the stage-3 run.

Also reports first-stage Recall@20 and Recall@50 per source (the rerank
ceilings for N=20 / N=50) to results/first_stage_depth.json.

    python3 scripts/verify_first_stage.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stage2 import chunking, dense_index, encode  # noqa: E401

K = 50
corpus = {r['doc_id']: r for r in
          (json.loads(l) for l in (ROOT / 'data' / 'built' / 'corpus.jsonl').read_text(encoding='utf-8').splitlines() if l.strip())}
questions = [json.loads(l) for l in (ROOT / 'data' / 'built' / 'questions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]

chunks, parent_of = chunking.build_chunk_corpus(corpus, 'whole')
ids = sorted(chunks)

# --- BM25 re-derivation (same code path as run_stage2._bm25_rank) ---
from src.arabic_norm import normalize  # noqa: E401
from src.bm25_index import BM25Index  # noqa: E401
bm = BM25Index(':memory:')
bm.build({i: {'norm': normalize(chunks[i]['text'])} for i in ids})
bm25_lists = {q['qid']: [pid for pid, _s in dense_index.collapse_to_parents(
    bm.search(q['question'], k=K * 4), parent_of, K)] for q in questions}

# --- e5 re-derivation from the encode-once cache (no re-encoding) ---
def _cache_only_guard(model, kind, texts):
    """Cache-only mode: ANY call means a text is missing from the encode-once
    cache. Hard-fail instead of silently writing zero vectors (which would
    also poison the cache). Run the stage-2 pipeline to complete the cache."""
    raise RuntimeError('encode cache miss in cache-only mode: %d texts '
                       '(e.g. %r) - run the stage-2 pipeline first'
                       % (len(texts), texts[0][:60]))
encode.set_embedder(_cache_only_guard, name='cache-only', model='*')
MODEL = 'multilingual-e5-small'
cache = str(ROOT / 'results' / 'embed_cache')
doc_vecs = encode.encode_texts(MODEL, [chunks[i]['text'] for i in ids], cache, 'passage')
q_vecs = encode.encode_texts(MODEL, [q['question'] for q in questions], cache, 'query')
idx = dense_index.DenseIndex()
idx.build(ids, doc_vecs)
e5_lists = {}
for q, qv in zip(questions, q_vecs):
    ranked = idx.search(qv, K * 4)
    collapsed = dense_index.collapse_to_parents(ranked, parent_of, K)
    e5_lists[q['qid']] = [pid for pid, _s in collapsed]

# --- assert equality with committed stage-2 rank files ---
def committed(path):
    rows = [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()][1:]
    return {r['qid']: [p for p, _s in r['ranked_passages']] for r in rows}

mismatches = 0
for label, derived, fname in [
        ('bm25', bm25_lists, 'bm25-fts5__whole.jsonl'),
        ('e5', e5_lists, 'multilingual-e5-small@614241f6+onnx-fp32__whole.jsonl')]:
    ref = committed(ROOT / 'results' / 'ranks' / fname)
    for qid, ref10 in ref.items():
        if derived[qid][:10] != ref10:
            mismatches += 1
            if mismatches <= 3:
                print('MISMATCH', label, qid, derived[qid][:3], 'vs', ref10[:3])
if mismatches:
    print('STOP: %d re-derivation mismatches - stage-3 run must not start' % mismatches)
    sys.exit(1)
print('GATE OK: re-derived top-10 equals committed stage-2 rank files for all %d questions, both retrievers' % len(questions))

# --- first-stage Recall@20 / @50 per source ---
def recall_at(lists, n):
    by_src = defaultdict(lambda: [0, 0])
    for q in questions:
        hit = q['gold_doc_ids'][0] in lists[q['qid']][:n]
        by_src[q['source']][0] += int(hit)
        by_src[q['source']][1] += 1
    out = {s: round(h / t, 4) for s, (h, t) in sorted(by_src.items())}
    tot_h = sum(h for h, _t in by_src.values())
    out['pooled'] = round(tot_h / len(questions), 4)
    return out

report = {'k': K,
          'bm25': {'recall@20': recall_at(bm25_lists, 20), 'recall@50': recall_at(bm25_lists, 50)},
          'e5': {'recall@20': recall_at(e5_lists, 20), 'recall@50': recall_at(e5_lists, 50)}}
(ROOT / 'results' / 'first_stage_depth.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
print(json.dumps(report, indent=1))
