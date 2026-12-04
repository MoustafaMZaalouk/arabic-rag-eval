"""Stage-3 runner (Khaled): rerank + RRF per docs/STAGE3_INTERFACE.md.

Arms (whole-passage arm only, passage level):
  bm25_rr  BM25 top-N reranked            N=20
  e5_rr    e5-small top-N reranked        N=20
  rrf      RRF(BM25, e5, k=60) control, NOT reranked
  rrf_rr   RRF top-N reranked             N=20 and N=50 (depth sensitivity)

Cascade: reranking replaces the order of the first-stage top-N by
cross-encoder logit; ranks below N keep first-stage order. Output top-10.

First-stage top-50 lists are RE-DERIVED from the BM25 index and the
encode-once e5 cache via the exact scripts/verify_first_stage.py code path
(the gate already asserted the derived top-10 equals committed stage-2 files).

Resume-safe: pair scores are disk-cached (rerank.score_pairs), so a killed or
timeboxed run loses nothing; --score-budget SECONDS exits cleanly when the
budget is spent and writes outputs only once every needed pair is scored.

    python3 -m src.stage3.run_stage3 [--score-budget 95] [--batch-size 8]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.stage2 import chunking, dense_index, encode  # noqa: E401
from src.stage3 import fusion, rerank, rerankers  # noqa: E401

MODEL = 'mmarco-mMiniLMv2-L12-H384-v1'
E5 = 'multilingual-e5-small'
K_FIRST = 50          # first-stage depth (gate: >= 50)
K_RRF = 60            # RRF constant (Cormack/Clarke/Buettcher 2009)
SEED = 20261202
CACHE = ROOT / 'results' / 'rerank_cache'
OUT = ROOT / 'results' / 'ranks3'
EFF = ROOT / 'results' / 'efficiency3.jsonl'
MODEL_DIR = str(ROOT / 'models' / 'mmarco-mMiniLMv2-L12-H384-v1')  # weights NOT committed; see docs/RERANKER_CARDS.md


def load_inputs():
    corpus = {r['doc_id']: r for r in (json.loads(l) for l in
              (ROOT / 'data' / 'built' / 'corpus.jsonl').read_text(encoding='utf-8').splitlines() if l.strip())}
    questions = [json.loads(l) for l in
                 (ROOT / 'data' / 'built' / 'questions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    return corpus, questions


def first_stage_lists(corpus, questions):
    """verify_first_stage.py code path: derived lists, asserted by the gate."""
    from src.arabic_norm import normalize
    from src.bm25_index import BM25Index
    chunks, parent_of = chunking.build_chunk_corpus(corpus, 'whole')
    ids = sorted(chunks)
    # cache-only guard (b6da0b3): ANY call to the embedder means a text is
    # missing from the encode-once cache. Hard-fail instead of writing zero
    # vectors into the cache; the STATS assert below is the belt-and-braces.
    def _cache_only_guard(model, kind, texts):
        raise RuntimeError('encode cache miss in cache-only mode: %d texts '
                           '(e.g. %r) - run the stage-2 pipeline first'
                           % (len(texts), texts[0][:60]))
    encode.set_embedder(_cache_only_guard, name='cache-only', model='*')
    encode.STATS['encoded_texts'] = 0
    bm = BM25Index(':memory:')
    bm.build({i: {'norm': normalize(chunks[i]['text'])} for i in ids})
    bm25_lists = {q['qid']: dense_index.collapse_to_parents(
        bm.search(q['question'], k=K_FIRST * 4), parent_of, K_FIRST) for q in questions}
    doc_vecs = encode.encode_texts(E5, [chunks[i]['text'] for i in ids],
                                   str(ROOT / 'results' / 'embed_cache'), 'passage')
    q_vecs = encode.encode_texts(E5, [q['question'] for q in questions],
                                 str(ROOT / 'results' / 'embed_cache'), 'query')
    idx = dense_index.DenseIndex()
    idx.build(ids, doc_vecs)
    e5_lists = {}
    for q, qv in zip(questions, q_vecs):
        collapsed = dense_index.collapse_to_parents(idx.search(qv, K_FIRST * 4), parent_of, K_FIRST)
        e5_lists[q['qid']] = collapsed
    if encode.STATS['encoded_texts']:
        raise SystemExit('STOP: embed cache incomplete (%d texts encoded); '
                         'refusing to continue' % encode.STATS['encoded_texts'])
    return chunks, bm25_lists, e5_lists


def needed_pairs(questions, lists_by_arm, arms, chunks):
    """Global deduped pair set over all reranked arms. Text = whole-arm chunk
    text (what the first stage saw)."""
    pairs = set()
    for arm, n in arms:
        if arm == 'rrf':
            continue
        lists = lists_by_arm[arm]
        for q in questions:
            for pid, _ in lists[q['qid']][:n]:
                pairs.add((q['question'], chunks['%s#whole:0' % pid]['text']))
    return sorted(pairs)


def pair_len(tok, pair):
    return len(tok.encode(pair[0], pair[1]).ids)


def _paths():
    rev8 = (rerankers.RERANKERS[MODEL]['revision'])[:8]
    return (CACHE / ('%s@%s' % (MODEL, rev8)),
            CACHE / ('%s@%s__n20_sorted_order.jsonl' % (MODEL, rev8)))


def _pair_hash(q, p):
    return hashlib.sha256(('%s\x00%s' % (q, p)).encode('utf-8')).hexdigest()


def score_from_order(args, cdir, order_path):
    """Resume path: reuse the persisted length-sorted pair order so a call
    spends its budget on inference, not on re-deriving the first-stage lists
    and re-tokenizing 100k+ pairs. Scoring order never changes results (every
    score is keyed by hash). Returns 'complete' when nothing is left."""
    t_start = time.perf_counter()
    order = [tuple(json.loads(line)) for line in
             order_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    cur_path = order_path.with_suffix('.cursor')
    if cur_path.exists():
        cur = int(cur_path.read_text().strip() or 0)
    else:
        # one-time: locate the first unscored pair, then never re-scan
        cur = 0
        while cur < len(order) and (cdir / ('%s.npy' % _pair_hash(*order[cur]))).exists():
            cur += 1
        cur_path.write_text('%d' % cur)
    todo = order[cur:]
    print('order file: cursor %d/%d, %d pairs left (setup %.0fs)'
          % (cur, len(order), len(todo), time.perf_counter() - t_start), flush=True)
    if not todo:
        return 'complete'
    if args.max_pairs:
        todo = todo[:args.max_pairs]
    rerank.load_real_reranker(MODEL, model_dir=args.model_dir, batch_size=args.batch_size)
    i = 0
    while i < len(todo):
        slice_ = todo[i:i + 400]
        rerank.score_pairs(MODEL, slice_, str(CACHE), batch_size=args.batch_size)
        i += len(slice_)
        cur_path.write_text('%d' % (cur + i))
        if args.score_budget and time.perf_counter() - t_start > args.score_budget:
            print('TIMEBOX: scored %d this call (cursor %d/%d); rerun to resume'
                  % (i, cur + i, len(order)), flush=True)
            return 'incomplete'
    print('slice done: scored %d this call (cursor %d/%d); STATS %s'
          % (i, cur + i, len(order), rerank.STATS), flush=True)
    return 'incomplete'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--score-budget', type=float, default=0,
                    help='seconds; exit after budget spent (0 = no limit)')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--max-pairs', type=int, default=0,
                    help='score at most N pairs this call (0 = no limit)')
    ap.add_argument('--model-dir', default=MODEL_DIR)
    args = ap.parse_args()
    t_start = time.perf_counter()

    cdir, order_path = _paths()
    if order_path.exists():
        if score_from_order(args, cdir, order_path) == 'incomplete':
            return
        print('pair cache complete; assembling outputs', flush=True)

    corpus, questions = load_inputs()
    chunks, bm25_lists, e5_lists = first_stage_lists(corpus, questions)
    rrf_lists = {q['qid']: fusion.rrf([bm25_lists[q['qid']], e5_lists[q['qid']]],
                                      k_rrf=K_RRF, k=K_FIRST) for q in questions}
    lists_by_arm = {'bm25_rr': bm25_lists, 'e5_rr': e5_lists, 'rrf': rrf_lists, 'rrf_rr': rrf_lists}
    # Dr. Hesham's cut (Dec 4): N=50 depth sensitivity dropped (compute/time limit)
    arms = [('bm25_rr', 20), ('e5_rr', 20), ('rrf', 20), ('rrf_rr', 20)]

    pairs = needed_pairs(questions, lists_by_arm, arms, chunks)

    def missing(ps):
        out = []
        for q, p in ps:
            h = hashlib.sha256(('%s\x00%s' % (q, p)).encode('utf-8')).hexdigest()
            if not (cdir / ('%s.npy' % h)).exists():
                out.append((q, p))
        return out

    todo = missing(pairs)
    print('unique pairs needed: %d; cached: %d; to score: %d'
          % (len(pairs), len(pairs) - len(todo), len(todo)), flush=True)

    if todo:
        rerank.load_real_reranker(MODEL, model_dir=args.model_dir,
                                  batch_size=args.batch_size)
        # length-sorted slices: padding within a batch stays tight (~2x faster)
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(Path(args.model_dir) / 'tokenizer.json'))
        tok.enable_truncation(max_length=rerankers.RERANKERS[MODEL]['max_seq_tokens'])
        todo.sort(key=lambda pr: pair_len(tok, pr))
        order_path.parent.mkdir(parents=True, exist_ok=True)  # fresh-clone fix: cache dir may not exist yet
        with open(order_path, 'w', encoding='utf-8') as f:
            for q, p in todo:
                f.write(json.dumps([q, p], ensure_ascii=False) + '\n')
        print('wrote sorted order file: %s (%d pairs)' % (order_path, len(todo)), flush=True)
        i = 0
        while i < len(todo):
            slice_ = todo[i:i + 400]
            rerank.score_pairs(MODEL, slice_, str(CACHE), batch_size=args.batch_size)
            i += len(slice_)
            if i % 2000 < 400:
                print('scored %d/%d (%.0fs elapsed)' % (i, len(todo), time.perf_counter() - t_start), flush=True)
            if args.score_budget and time.perf_counter() - t_start > args.score_budget:
                print('TIMEBOX: scored %d/%d this call; rerun to resume' % (i, len(todo)), flush=True)
                return
        print('all pairs scored; STATS %s' % rerank.STATS, flush=True)

    # ---- assemble outputs (only when every pair is cached) ----
    OUT.mkdir(parents=True, exist_ok=True)
    rerank.set_reranker(lambda m, ps: [float(__import__('numpy').load(
        cdir / ('%s.npy' % hashlib.sha256(('%s\x00%s' % (q, p)).encode('utf-8')).hexdigest())))
        for q, p in ps], name='cache-read', model=MODEL)

    eff_rows = []
    for arm, n in arms:
        first = 'rrf' if arm.startswith('rrf') else ('bm25' if arm == 'bm25_rr' else 'e5')
        lists = lists_by_arm[arm]
        trunc = sum(1 for q in questions
                    if q['gold_doc_ids'][0] not in [p for p, _ in lists[q['qid']][:n]]) / len(questions)
        rows = []
        t0 = time.perf_counter()
        for q in questions:
            fs = lists[q['qid']]
            topn = fs[:n]
            rest = fs[n:]
            gold = q['gold_doc_ids'][0]
            rank_fs = ([p for p, _ in fs].index(gold) + 1) if gold in [p for p, _ in fs] else None
            if arm == 'rrf':
                final = topn + rest
            else:
                pair_q = [(q['question'], chunks['%s#whole:0' % pid]['text']) for pid, _ in topn]
                scores = rerank.score_pairs(MODEL, pair_q, str(CACHE), batch_size=args.batch_size)
                final = rerank.rerank(topn, scores, k=n) + rest
            pids = [p for p, _ in final]
            rows.append({'qid': q['qid'], 'source': q['source'], 'gold_pid': gold,
                         'rank_first_stage': rank_fs,
                         'rank_final': (pids.index(gold) + 1) if gold in pids else None,
                         'ranked_passages': [[p, round(s, 6)] for p, s in final[:10]]})
        dt = time.perf_counter() - t0
        header = {'type': 'header', 'arm': arm, 'N': n, 'first_stage': first,
                  'reranker': None if arm == 'rrf' else rerank.run_key(MODEL),
                  'reranker_revision': None if arm == 'rrf' else rerankers.RERANKERS[MODEL]['revision'],
                  'k_rrf': K_RRF if first == 'rrf' else None, 'seed': SEED,
                  'n_questions': len(rows), 'gold_outside_first_stage_top20': round(trunc, 4),
                  'cascade': 'rerank reorders top-N only; below N keeps first-stage order'}
        path = OUT / ('%s__N%d.jsonl' % (arm, n))
        with open(path, 'w', encoding='utf-8') as f:
            f.write(json.dumps(header, ensure_ascii=False) + '\n')
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        eff_rows.append({'arm': arm, 'N': n, 'questions': len(rows),
                         'pairs_reranked_per_q': n if arm != 'rrf' else 0,
                         'assemble_seconds': round(dt, 1),
                         'gold_outside_first_stage_top20': round(trunc, 4)})
        print('wrote %s (trunc %.4f)' % (path.name, trunc), flush=True)

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    eff_rows.append({'machine': platform.platform(), 'python': platform.python_version(),
                     'cpu_count': __import__('os').cpu_count(),
                     'peak_rss_mb_assembly': round(peak, 1),
                     'rerank_stats': dict(rerank.STATS),
                     'model_size_bytes': (Path(args.model_dir) / 'model.onnx').stat().st_size,
                     'note': 'per-pair model latency measured live in the scoring pass '
                             '(rerank.STATS.score_seconds / scored_pairs); assembly reads cache'})
    with open(EFF, 'a', encoding='utf-8') as f:
        for r in eff_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('DONE: ranks3 files + efficiency3.jsonl', flush=True)


if __name__ == '__main__':
    main()
