"""Cross-set duplicate and leakage report. Hard gate: it runs BEFORE any
retrieval numbers are produced, and its output is committed as a results file.

Design (canonical): multi-source passages are stored once and stay in the
pool for every question; nothing is excluded. This report is therefore
informational - it discloses:
  1. exact cross-set passage overlap (normalized-text hash) with the count of
     questions whose gold passage is shared with another set;
  2. holdout leakage: how many pool passages (by source) also appear in the
     untouched MLQA Arabic test split.
"""

import json
import os
from collections import defaultdict

SOURCES = ['arcd', 'tydiqa', 'mlqa']


def compute_report(pool: dict, questions: list, test_hashes: set, tydi_filter_counts: dict = None) -> dict:
    by_source = defaultdict(set)
    for pid, entry in pool.items():
        for s in entry['sources']:
            by_source[s].add(pid)

    gold_of = {}
    for q in questions:
        gold_of[q['qid']] = (q['source'], q['gold_pid'])

    pairs = []
    for i, a in enumerate(SOURCES):
        for b in SOURCES[i + 1:]:
            overlap = by_source[a] & by_source[b]
            pairs.append({
                'pair': [a, b],
                'shared_passages': len(overlap),
                'pct_of_%s' % a: round(100.0 * len(overlap) / max(1, len(by_source[a])), 2),
                'pct_of_%s' % b: round(100.0 * len(overlap) / max(1, len(by_source[b])), 2),
                'questions_in_%s_with_shared_gold' % a: sum(
                    1 for s, g in gold_of.values() if s == a and g in overlap),
                'questions_in_%s_with_shared_gold' % b: sum(
                    1 for s, g in gold_of.values() if s == b and g in overlap),
            })

    multi = [entry for entry in pool.values() if len(entry['sources']) > 1]
    multi_disclosure = [{
        'pid': e['pid'],
        'sources': sorted(e['sources']),
        'title': e['title'],
        'text_preview': e['text'][:160],
    } for e in sorted(multi, key=lambda x: x['pid'])]

    leakage_by_source = {}
    for s in SOURCES:
        leakage_by_source[s] = sum(
            1 for pid in by_source[s] if pool[pid]['norm'] in test_hashes)

    return {
        'passage_unit': 'context string attached to each question as distributed upstream (not re-chunked)',
        'dedup_rule': 'punctuation-stripping normalizer (src/arabic_norm.py); multi-source passages stored once, never excluded',
        'passages_per_source': {s: len(by_source[s]) for s in SOURCES},
        'total_unique_passages': len(pool),
        'multi_source_passages': len(multi),
        'multi_source_disclosure': multi_disclosure,
        'pairwise_overlap': pairs,
        'mlqa_test_holdout_leakage': {
            'note': 'pool passages also present in the untouched MLQA Arabic test split (holdout), by contributing source',
            'by_source': leakage_by_source,
        },
        'tydi_filter_counts': tydi_filter_counts or {},
    }


def write_report(report: dict, results_dir: str) -> None:
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, '01_duplicate_report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    lines = [
        '# Cross-set duplicate and leakage report (hard gate, runs before retrieval)',
        '',
        'Dedupe rule: %s.' % report['dedup_rule'],
        '',
        '| Sources | Shared passages | % of first set | % of second set | Qs in first with shared gold | Qs in second with shared gold |',
        '| --- | --- | --- | --- | --- | --- |',
    ]
    for p in report['pairwise_overlap']:
        a, b = p['pair']
        lines.append('| %s / %s | %d | %.2f%% | %.2f%% | %d | %d |' % (
            a, b, p['shared_passages'], p['pct_of_%s' % a], p['pct_of_%s' % b],
            p['questions_in_%s_with_shared_gold' % a], p['questions_in_%s_with_shared_gold' % b]))
    lines += [
        '',
        'Distinct passages per source (multi-source counted once per source): '
        + ', '.join('%s %d' % kv for kv in sorted(report['passages_per_source'].items())),
        'Total unique passages in pool: %d' % report['total_unique_passages'],
        'Passages appearing in more than one source: %d' % report['multi_source_passages'],
        '',
        '## Multi-source passages (disclosed)',
        '',
    ]
    for m in report['multi_source_disclosure']:
        lines.append('- `%s` (%s) title: %s - "%s..."' % (
            m['pid'], ', '.join(m['sources']), m['title'], m['text_preview']))
    tf = report.get('tydi_filter_counts') or {}
    if tf:
        lines += [
            '',
            '## TyDiQA Arabic filter counts (computed from the pinned parquets)',
            '',
        ] + ['- %s: %d Arabic rows of %d total' % (k, v['arabic_rows'], v['all_rows'])
             for k, v in sorted(tf.items())]
    lines += [
        '',
        '## Holdout leakage (MLQA Arabic test, untouched)',
        '',
        report['mlqa_test_holdout_leakage']['note'] + ': '
        + ', '.join('%s %d' % kv for kv in sorted(report['mlqa_test_holdout_leakage']['by_source'].items())),
        '',
    ]
    with open(os.path.join(results_dir, '01_duplicate_report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
