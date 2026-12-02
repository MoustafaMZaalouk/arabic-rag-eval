"""Milestone 1 pipeline, in order:

1. download + checksum-verify the pinned raw data
2. load the canonical evaluation sets (ARCD all, TyDiQA Arabic dev, MLQA Arabic dev)
3. build the deduplicated gold-passage pool (stored once, never excluded)
4. HARD GATE: cross-set duplicate + holdout-leakage report (committed before any retrieval numbers)
5. build the BM25 index
6. evaluate and write results + worked examples
"""

import os

from src import bm25_index, build_pool, download_data, duplicate_report, evaluate, examples, qa_sets

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, 'results')
DB_PATH = os.path.join(ROOT, 'data', 'bm25.sqlite')


def main() -> None:
    print('== step 1/6: download + verify data')
    download_data.download_all()

    print('== step 2/6: load canonical evaluation sets')
    questions = qa_sets.load_all()
    per_source_q = {}
    for q in questions:
        per_source_q[q['source']] = per_source_q.get(q['source'], 0) + 1
    print('questions:', per_source_q, 'total', len(questions))

    print('== step 3/6: build passage pool')
    built = build_pool.build_pool(questions)
    pool, questions = built['pool'], built['questions']
    print('unique passages:', len(pool), '| per source:', build_pool.per_source_counts(pool))

    print('== step 4/6: HARD GATE - duplicate + leakage report')
    report = duplicate_report.compute_report(
        pool, questions, qa_sets.mlqa_test_passage_hashes(), qa_sets.tydi_counts())
    duplicate_report.write_report(report, RESULTS_DIR)
    print('pairwise overlap:', report['pairwise_overlap'])
    print('multi-source passages:', report['multi_source_passages'],
          '| holdout leakage:', report['mlqa_test_holdout_leakage']['by_source'])

    print('== step 5/6: build BM25 index')
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    index = bm25_index.BM25Index(DB_PATH)
    index.build(pool)

    print('== step 6/6: evaluate + examples')
    results = evaluate.evaluate(index, questions, report)
    evaluate.write_results(results, RESULTS_DIR)
    examples.write_examples(index, questions, pool, RESULTS_DIR)
    index.close()
    print('per-query run file:', os.path.join(RESULTS_DIR, '05_per_query.jsonl'))

    # Stage-2 data contract: persist the pool and questions as jsonl so the
    # stage-2 pipeline consumes files, not in-memory state. Pure serialization;
    # does not affect any M1 number.
    built_dir = os.path.join(ROOT, 'data', 'built')
    os.makedirs(built_dir, exist_ok=True)
    import json as _json
    with open(os.path.join(built_dir, 'corpus.jsonl'), 'w', encoding='utf-8') as f:
        for pid in sorted(pool):
            e = pool[pid]
            f.write(_json.dumps({'doc_id': pid, 'text': e['text'], 'title': e['title'],
                                 'sources': sorted(e['sources'])}, ensure_ascii=False, sort_keys=True) + '\n')
    with open(os.path.join(built_dir, 'questions.jsonl'), 'w', encoding='utf-8') as f:
        for q in sorted(questions, key=lambda x: (x['source'], x['qid'])):
            f.write(_json.dumps({'qid': q['qid'], 'source': q['source'], 'split': q['split'],
                                 'question': q['question'], 'title': q['title'], 'answers': q['answers'],
                                 'gold_doc_ids': [q['gold_pid']]}, ensure_ascii=False, sort_keys=True) + '\n')
    print('stage-2 inputs written to', built_dir)
    for source, m in sorted(results['per_source'].items()):
        print(source, m)
    print('pooled', results['overall'])
    print('wrote results to', RESULTS_DIR)


if __name__ == '__main__':
    main()
