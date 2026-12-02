"""Evaluate the BM25 baseline: Recall@5, Recall@10 and MRR@10 per source set
and pooled.

Candidate pool (canonical rule): every unique passage of the pool is a
candidate for every question. Multi-source passages are stored once and stay
in the pool; nothing is excluded, so every question is scored ('zero
excluded'). Questions whose gold passage is shared with another set are
counted as informational 'shared_gold' per source.
"""

import json
import os
from collections import defaultdict

K_VALUES = (5, 10)
MRR_K = 10


def _metrics(rows):
    n = len(rows)
    if n == 0:
        return {'n': 0, 'recall@5': None, 'recall@10': None, 'mrr@10': None}
    return {
        'n': n,
        'recall@5': round(sum(r['hit@5'] for r in rows) / n, 4),
        'recall@10': round(sum(r['hit@10'] for r in rows) / n, 4),
        'mrr@10': round(sum(r['rr@10'] for r in rows) / n, 4),
    }


def evaluate(index, questions: list, report: dict) -> dict:
    per_set = defaultdict(list)
    for q in questions:
        ranked = index.search(q['question'], k=max(K_VALUES))
        pids = [pid for pid, _ in ranked]
        try:
            rank = pids.index(q['gold_pid']) + 1
        except ValueError:
            rank = None
        per_set[q['source']].append({
            'qid': q['qid'],
            'gold_pid': q['gold_pid'],
            'rank': rank,
            'top10': pids,
            'hit@5': rank is not None and rank <= 5,
            'hit@10': rank is not None and rank <= 10,
            'rr@10': (1.0 / rank) if (rank is not None and rank <= MRR_K) else 0.0,
        })

    shared_gold = defaultdict(int)
    for p in report.get('pairwise_overlap', []):
        a, b = p['pair']
        shared_gold[a] += p['questions_in_%s_with_shared_gold' % a]
        shared_gold[b] += p['questions_in_%s_with_shared_gold' % b]

    out = {'per_source': {}, 'overall': {}, 'rows': []}
    all_rows = []
    for source in sorted(per_set):
        rows = per_set[source]
        out['per_source'][source] = _metrics(rows)
        out['per_source'][source]['shared_gold_questions'] = shared_gold.get(source, 0)
        all_rows.extend(rows)
    out['rows'] = [
        {'qid': r['qid'], 'source': s, 'gold_pid': r['gold_pid'], 'rank': r['rank'], 'top10': r['top10']}
        for s in sorted(per_set) for r in sorted(per_set[s], key=lambda x: x['qid'])
    ]
    out['overall'] = _metrics(all_rows)
    out['overall']['shared_gold_questions'] = sum(shared_gold.values())
    out['excluded'] = 0
    out['notes'] = (
        'Candidate pool: all unique passages; multi-source passages stored '
        'once and never excluded (zero questions excluded). '
        'shared_gold_questions is informational, from 01_duplicate_report.'
    )
    return out


def write_results(results: dict, results_dir: str) -> None:
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, '02_milestone1_results.json'), 'w', encoding='utf-8') as f:
        json.dump({k: v for k, v in results.items() if k != 'rows'}, f, ensure_ascii=False, indent=2)
    # committed per-query run file: qid, source, gold_pid, rank, top-10 pids
    with open(os.path.join(results_dir, '05_per_query.jsonl'), 'w', encoding='utf-8') as f:
        for row in results['rows']:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    lines = [
        '# Milestone 1 results: BM25 baseline over the gold-passage pool',
        '',
        'Pool: union of the gold passages of the three evaluation sets only '
        '(see README: this setting overestimates open-domain retrieval).',
        '',
        '| Set | Questions | Recall@5 | Recall@10 | MRR@10 | shared-gold (info) |',
        '| --- | --- | --- | --- | --- | --- |',
    ]
    for source, m in sorted(results['per_source'].items()):
        lines.append('| %s | %d | %s | %s | %s | %d |' % (
            source, m['n'], m['recall@5'], m['recall@10'], m['mrr@10'], m['shared_gold_questions']))
    o = results['overall']
    lines.append('| **pooled** | %d | %s | %s | %s | %d |' % (
        o['n'], o['recall@5'], o['recall@10'], o['mrr@10'], o['shared_gold_questions']))
    lines.append('')
    with open(os.path.join(results_dir, '02_milestone1_results.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
