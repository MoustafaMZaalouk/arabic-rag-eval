"""Stage-2 runner (Khaled): arms x models, dense vs BM25, cached, exact.

    python -m src.stage2.run_stage2 [--arms whole,window200,sentence200]
        [--models multilingual-e5-small,multilingual-e5-base]
        [--backend onnx|st] [--model-dir DIR] [--pool full|strict]
        [--ram-budget-mb 1024] [--limit N] [--seed 20261202]

Reads the M1 build (run `python -m src.run_all` first):
  data/built/corpus.jsonl     {doc_id, text, title, sources}
  data/built/questions.jsonl  {qid, source, split, question, title, answers,
                               gold_doc_ids}

Per (arm x retriever/model) writes results/ranks/<key>__<arm>[__strict].jsonl:
  header row then one row per question with BOTH the collapsed passage-level
  ranking (headline, stage-2 decision 1) and the raw chunk ranking
  (secondary table input). Chunked and whole arms are never mixed in one
  file or headline.

Model ladder (stage-2 decision 3): bge-m3 dropped (RAM). A model runs only
if its fp32 weights plus runtime fit the RAM budget at batch size >= 8;
otherwise it is skipped and the reason is recorded in efficiency.jsonl and
stdout. Encode once: all encoding goes through encode.encode_texts' cache
(model revision + kind + prefixed-text hash).

Efficiency rows (timings, counts, peak RSS) append to
results/efficiency.jsonl; metrics2 renders the markdown tables.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.stage2 import chunking, dense_index, encode, metrics2, models  # noqa: E401

RESULTS = ROOT / 'results'
K = 10
OVERFETCH = 4  # for strict-pool filtering


def _load_jsonl(path: Path) -> list:
    if not path.exists():
        raise SystemExit(f'missing {path}; run the M1 pipeline (python -m src.run_all) first')
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]


def _mem_available_mb() -> int:
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) // 1024
    return 0


def _fits_ram(spec: dict, budget_mb: int) -> tuple[bool, str]:
    """fp32 weights x1.3 (runtime overhead) + 300MB interpreter/tokenizer."""
    need = spec['params_m'] * 4 * 1.3 + 300
    ok = need <= min(budget_mb, _mem_available_mb())
    return ok, ('estimated need %.0f MB vs budget %d MB / available %d MB'
                % (need, budget_mb, _mem_available_mb()))


def _bm25_rank(items: dict, item_ids: list, questions: list, k: int) -> list:
    from src.arabic_norm import normalize
    from src.bm25_index import BM25Index
    idx = BM25Index(':memory:')
    idx.build({i: {'norm': normalize(items[i]['text'])} for i in item_ids})
    return [idx.search(q['question'], k=k * OVERFETCH) for q in questions]


def _write_ranks(name: str, header: dict, rows: list) -> str:
    out = RESULTS / 'ranks'
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{name}.jsonl'
    with open(path, 'w', encoding='utf-8') as f:
        f.write(json.dumps(header, ensure_ascii=False) + '\n')
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    return str(path)


def _eff_row(**kw) -> dict:
    """Integration adapter: Khaled's call sites -> Mona's efficiency_row shape.
    Core fields shaped by metrics2.efficiency_row; run key, totals, skip
    reasons and encoder stats ride along as extra keys."""
    core = metrics2.efficiency_row(
        arm=kw.get('arm'), retriever=kw.get('retriever'),
        pool_passages=kw.get('candidates'),
        encode_s=kw.get('doc_encode_seconds'),
        index_s=kw.get('index_secs'),
        query_s_total=(kw.get('query_encode_seconds')
                       if kw.get('query_encode_seconds') is not None
                       else kw.get('total_seconds')),
        queries=kw.get('questions'), peak_mb=kw.get('peak_rss_mb'),
        notes=kw.get('skipped'))
    for k in ('run', 'total_seconds', 'search_seconds', 'encoder_stats'):
        if k in kw:
            core[k] = kw[k]
    return core


def run_arm(arm: str, corpus: dict, questions: list, gold_map: dict,
            retriever: str, key: str, pool: str, seed: int,
            dense=None, extra_header: dict | None = None) -> dict:
    """One (arm x retriever). dense = (index, query_vectors) when dense."""
    chunks, parent_of = chunking.build_chunk_corpus(corpus, arm)
    item_ids = sorted(chunks)
    qids = [q['qid'] for q in questions]
    t0 = time.perf_counter()
    if retriever == 'bm25':
        ranked_chunks = _bm25_rank(chunks, item_ids, questions, K)
        index_secs = None
    else:
        index, q_vecs = dense
        t1 = time.perf_counter()
        ranked_chunks = [index.search(qv, K * OVERFETCH) for qv in q_vecs]
        index_secs = time.perf_counter() - t1
    rows = []
    for q, ranked in zip(questions, ranked_chunks):
        collapsed = dense_index.collapse_to_parents(ranked, parent_of, K * OVERFETCH)
        if pool == 'strict':
            collapsed = [(p, s) for p, s in collapsed
                         if q['source'] in corpus.get(p, {}).get('sources', [])]
        collapsed = collapsed[:K]
        gold_pid = q['gold_doc_ids'][0]
        pids = [p for p, _ in collapsed]
        rows.append({
            'qid': q['qid'], 'source': q['source'],
            'gold_pid': gold_pid, 'gold_chunk_ids': gold_map.get(q['qid'], []),
            'rank_passage': (pids.index(gold_pid) + 1) if gold_pid in pids else None,
            'ranked_passages': [[p, round(s, 6)] for p, s in collapsed],
            'ranked_chunks': [[c, round(s, 6)] for c, s in ranked[:K]],
        })
    stats = arm_stats(corpus, chunks, parent_of)
    header = {'type': 'header', 'retriever': retriever, 'key': key, 'arm': arm,
              'pool': pool, 'k': K, 'seed': seed, 'n_questions': len(rows),
              'n_candidates': len(item_ids),
              'note': ('retriever fetched k*OVERFETCH (4x) chunk candidates; '
                       'ranked_passages is the collapsed passage-level top-10 (headline), '
                       'ranked_chunks is the raw chunk-level list truncated at 10 '
                       '(secondary-table input only)'),
              **(extra_header or {})}
    path = _write_ranks(f"{key}__{arm}" + ('__strict' if pool == 'strict' else ''),
                        header, rows)
    return {'path': path, 'rows': rows, 'stats': stats, 'index_secs': index_secs,
            'search_secs': time.perf_counter() - t0}


def arm_stats(corpus: dict, chunks: dict, parent_of: dict) -> dict:
    """Stage-2 decision 2: how many passages survive chunking unchanged."""
    per_doc = {}
    for cid, entry in chunks.items():
        per_doc.setdefault(parent_of[cid], []).append(entry['text'])
    identical = sum(1 for d, ts in per_doc.items()
                    if len(ts) == 1 and ts[0] == corpus[d]['text'])
    multi = sum(1 for ts in per_doc.values() if len(ts) > 1)
    return {'passages': len(per_doc), 'chunks': len(chunks),
            'passages_unchanged': identical,
            'pct_unchanged': round(100.0 * identical / max(1, len(per_doc)), 1),
            'passages_multi_chunk': multi}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', default=','.join(chunking.ARMS))
    ap.add_argument('--models', default='')
    ap.add_argument('--backend', default='onnx')
    ap.add_argument('--model-dir', default=None)
    ap.add_argument('--pool', default='full', choices=['full', 'strict'])
    ap.add_argument('--ram-budget-mb', type=int, default=1024)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=20261202)
    args = ap.parse_args()

    corpus = {r['doc_id']: r for r in _load_jsonl(ROOT / 'data' / 'built' / 'corpus.jsonl')}
    questions = _load_jsonl(ROOT / 'data' / 'built' / 'questions.jsonl')
    if args.limit:
        questions = questions[:args.limit]

    arms = [a.strip() for a in args.arms.split(',') if a.strip()]
    eff_path = RESULTS / 'efficiency.jsonl'
    eff_path.parent.mkdir(parents=True, exist_ok=True)
    summary = []

    for arm in arms:
        chunks, parent_of = chunking.build_chunk_corpus(corpus, arm)
        gold_map = chunking.gold_chunk_ids(questions, chunks, parent_of)

        t0 = time.perf_counter()
        r = run_arm(arm, corpus, questions, gold_map, 'bm25', 'bm25-fts5',
                    args.pool, args.seed)
        eff = _eff_row(run=f'bm25-fts5__{arm}', arm=arm, retriever='bm25',
                       candidates=r['stats']['chunks'], questions=len(r['rows']),
                       total_seconds=round(time.perf_counter() - t0, 2),
                       peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))
        with open(eff_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(eff, ensure_ascii=False) + '\n')
        summary.append((arm, 'bm25', r['path'], r['stats']))

        for model in ([m.strip() for m in args.models.split(',') if m.strip()] or
                      sorted(models.list_models())):
            spec = models.list_models()[model]
            if spec.get('dropped'):
                row = _eff_row(run=f'{model}__{arm}', arm=arm, retriever='dense',
                               skipped=spec.get('dropped'))
                with open(eff_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
                print(f'skip {model}: {spec["dropped"]}')
                continue
            # If the model is already loaded in this process (covers()==True),
            # the RAM question is settled by measurement, not estimate: checking
            # MemAvailable again would double-count the loaded weights.
            ok, why = _fits_ram(spec, args.ram_budget_mb)
            if not ok and not encode.covers(model):
                reason = ('skipped: does not fit RAM at batch>=8 (%s); '
                          'quantization not allowed by the stage-2 decision' % why)
                row = _eff_row(run=f'{model}__{arm}', arm=arm, retriever='dense',
                               skipped=reason)
                with open(eff_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
                print(f'skip {model}: {reason}')
                continue
            t0 = time.perf_counter()
            if not encode.covers(model):
                encode.load_real_embedder(model, backend=args.backend,
                                          model_dir=args.model_dir,
                                          batch_size=args.batch_size)
            texts = [chunks[i]['text'] for i in sorted(chunks)]
            dp = encode.encode_texts(model, texts, str(RESULTS / 'embed_cache'), 'passage')
            t_docs = time.perf_counter() - t0
            t0 = time.perf_counter()
            dq = encode.encode_texts(model, [q['question'] for q in questions],
                                     str(RESULTS / 'embed_cache'), 'query')
            t_queries = time.perf_counter() - t0
            idx = dense_index.DenseIndex()
            idx.build(sorted(chunks), dp)
            key = encode.run_key(model)
            r = run_arm(arm, corpus, questions, gold_map, 'dense', key, args.pool,
                        args.seed, dense=(idx, dq))
            eff = _eff_row(run=f'{key}__{arm}', arm=arm, retriever='dense',
                           candidates=r['stats']['chunks'], questions=len(r['rows']),
                           doc_encode_seconds=round(t_docs, 2),
                           query_encode_seconds=round(t_queries, 2),
                           search_seconds=round(r['search_secs'], 2),
                           total_seconds=round(t_docs + t_queries + r['search_secs'], 2),
                           peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                           encoder_stats=dict(encode.STATS))
            with open(eff_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(eff, ensure_ascii=False) + '\n')
            summary.append((arm, key, r['path'], r['stats']))

    print(json.dumps([{'arm': a, 'retriever': m, 'ranks': p, 'stats': s}
                      for a, m, p, s in summary], ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
