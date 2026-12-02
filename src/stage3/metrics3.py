"""Stage-3 metrics (owner: Mona): reranker comparison CIs/tables, failure
taxonomy statistics, per-question CSV.

Builds on the stage-2 contract (metrics2): metric definitions, paired
bootstrap and exact sign test are reused unchanged so stage-2 and stage-3
numbers stay comparable. Rank files keep the stage-2 per-question JSONL shape
(header row + one row per question with ranked_passages / gold_pid /
gold_chunk_ids).

The taxonomy category list is CONFIG below: priority-ordered (label, rule)
pairs over per-question features. It is a draft pending the stage-3 spec /
Rana's sample design; swapping the config changes labels, never the
statistics machinery. Every rule is a pure function of the question, its gold
passage and its ranks, so every count is reproducible from committed files.
"""

import csv
import json
import math
import random
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.stage2.metrics2 import (recall_mrr, recall_mrr_by_source, bootstrap_ci,
                                 sign_test_p, recall10_deltas, wins_losses,
                                 BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)

try:
    from src.arabic_norm import normalize
except ImportError:  # standalone testing without the repo
    def normalize(t):
        return ' '.join(t.split())


# ---------- rank files ----------

def load_rank_file(path):
    """Stage-2/3 rank JSONL -> (header, {qid: row})."""
    header, rows = None, {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('type') == 'header':
                header = r
            else:
                rows[r['qid']] = r
    return header, rows


def rank_passage(row):
    """Collapsed passage-level rank of the gold (None = not in top 10,
    the metrics2 convention)."""
    ids = [p for p, _ in row['ranked_passages']]
    return ids.index(row['gold_pid']) + 1 if row['gold_pid'] in ids else None


def merged_ranks(rows_by_system):
    """{system: {qid: row}} -> {qid: {system: passage-level rank}}.
    Asserts every system scored the same question set."""
    systems = list(rows_by_system)
    base = set(rows_by_system[systems[0]])
    for s in systems[1:]:
        if set(rows_by_system[s]) != base:
            raise ValueError('system %s scored a different question set' % s)
    return {q: {s: rank_passage(rows_by_system[s][q]) for s in systems} for q in base}


# ---------- comparison tables (reranker vs baselines) ----------

def comparison_rows(ranks_by_system, baseline, key='recall@10',
                    resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """One row per system: pooled metrics, delta CI vs baseline, sign test.
    ranks_by_system: {system: {qid: rank}}. Returns list of dicts."""
    out = []
    base = ranks_by_system[baseline]
    for system, ranks in sorted(ranks_by_system.items()):
        m = recall_mrr(ranks)
        row = {'system': system, **m}
        if system != baseline:
            deltas = recall10_deltas(ranks, base)
            lo, hi = bootstrap_ci(deltas, n_resamples=resamples, seed=seed)
            w, l = wins_losses(ranks, base)
            row.update({'delta_recall@10': round(sum(deltas) / len(deltas), 4),
                        'delta_ci': (round(lo, 4), round(hi, 4)),
                        'sign': {'wins': w, 'losses': l, 'p': sign_test_p(w, l)}})
        out.append(row)
    return out


def comparison_markdown(rows, baseline):
    lines = ['| system | n | Recall@5 | Recall@10 | MRR@10 | delta R@10 vs %s | 95%% CI | sign p |'
             % baseline,
             '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in rows:
        if r['system'] == baseline:
            lines.append('| %s | %d | %.4f | %.4f | %.4f | - | - | - |' % (
                r['system'], r['n'], r['recall@5'], r['recall@10'], r['mrr@10']))
        else:
            st = r['sign']
            p = '<0.000001' if st['p'] < 1e-6 else '%g' % st['p']
            lines.append('| %s | %d | %.4f | %.4f | %.4f | %+.4f | [%+.4f, %+.4f] | %s (%d/%d) |' % (
                r['system'], r['n'], r['recall@5'], r['recall@10'], r['mrr@10'],
                r['delta_recall@10'], r['delta_ci'][0], r['delta_ci'][1], p,
                st['wins'], st['losses']))
    return '\n'.join(lines)


# ---------- failure taxonomy ----------

def wilson_ci(x, n, z=1.959964):
    """Wilson score interval for a proportion (standard 95% z)."""
    if n == 0:
        return (None, None)
    p = x / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(center - half, 4), round(center + half, 4))


def question_features(question, gold_text):
    """Feature dict for one question + its gold passage (normalized tokens)."""
    q_tok = normalize(question['question']).split()
    p_tok = normalize(gold_text).split()
    shared = set(q_tok) & set(p_tok)
    return {'shared_tokens': len(shared),
            'question_words': len(q_tok),
            'passage_words': len(p_tok)}


# Priority-ordered: first matching rule wins. Draft labels pending the spec.
CONFIG = [
    ('no_lexical_overlap', lambda f, rank: rank is None and f['shared_tokens'] == 0),
    ('low_lexical_overlap', lambda f, rank: rank is None and f['shared_tokens'] <= 2),
    ('long_passage', lambda f, rank: rank is None and f['passage_words'] > 200),
    ('other_miss', lambda f, rank: rank is None),
    ('retrieved', lambda f, rank: rank is not None),
]


def categorize(features, rank, config=CONFIG):
    for label, rule in config:
        if rule(features, rank):
            return label
    raise ValueError('taxonomy config has no catch-all rule')


def taxonomy_stats(labels_by_system, questions, exclude=('retrieved',)):
    """{system: {qid: label}} -> per system: counts + Wilson CIs per category,
    overall and per source. Denominator for a category rate = all questions
    (so rates sum to 1 within a system, including 'retrieved')."""
    source_of = {q['qid']: q['source'] for q in questions}
    out = {}
    for system, labels in sorted(labels_by_system.items()):
        by_cat = defaultdict(int)
        by_src_cat = defaultdict(lambda: defaultdict(int))
        n_by_src = defaultdict(int)
        for qid, label in labels.items():
            by_cat[label] += 1
            src = source_of[qid]
            by_src_cat[src][label] += 1
            n_by_src[src] += 1
        n = len(labels)
        out[system] = {
            'n': n,
            'categories': {c: {'count': x, 'rate': round(x / n, 4),
                               'wilson95': wilson_ci(x, n)}
                           for c, x in sorted(by_cat.items())},
            'per_source': {s: {'n': n_by_src[s],
                               'categories': {c: {'count': x,
                                                  'rate': round(x / n_by_src[s], 4),
                                                  'wilson95': wilson_ci(x, n_by_src[s])}
                                              for c, x in sorted(cats.items())}}
                           for s, cats in sorted(by_src_cat.items())},
        }
    return out


def taxonomy_markdown(stats, order):
    lines = []
    for system, s in sorted(stats.items()):
        lines += ['### %s (n=%d)' % (system, s['n']), '',
                  '| category | count | rate | Wilson 95% CI |', '| --- | --- | --- | --- |']
        for cat in order:
            if cat in s['categories']:
                d = s['categories'][cat]
                lines.append('| %s | %d | %.4f | [%s, %s] |' % (
                    cat, d['count'], d['rate'], d['wilson95'][0], d['wilson95'][1]))
        lines.append('')
    return '\n'.join(lines)


# ---------- per-question CSV ----------

def write_csv(path, questions, gold_text_of, ranks_by_system, labels_by_system):
    """One row per question: source, question, features, per-system rank,
    per-system taxonomy label. The analysis CSV for the team."""
    fields = ['qid', 'source', 'split', 'question', 'answers',
              'shared_tokens', 'question_words', 'passage_words']
    systems = sorted(ranks_by_system)
    fields += ['%s_rank' % s for s in systems] + ['%s_label' % s for s in systems]
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for q in questions:
            feats = question_features(q, gold_text_of(q))
            row = {'qid': q['qid'], 'source': q['source'], 'split': q['split'],
                   'question': q['question'], 'answers': ' | '.join(q['answers']),
                   **feats}
            for s in systems:
                row['%s_rank' % s] = ranks_by_system[s].get(q['qid'])
                row['%s_label' % s] = labels_by_system[s].get(q['qid'])
            w.writerow(row)
    return path


# ---------- frozen stage-3 taxonomy (labels file input) ----------

FROZEN_TAXONOMY = ['gold_too_narrow', 'underspecified', 'lexical_morphological',
                   'near_duplicate_passages', 'entity_number_confusion', 'other']


def load_labels(path):
    """Read human/LLM-assigned failure labels: JSONL or CSV with qid + label
    (label must be one of FROZEN_TAXONOMY or 'retrieved'). Returns
    {qid: label}. Labeling is done per the stage-3 sample design; this module
    never invents labels, it only consumes and aggregates them."""
    out = {}
    with open(path, encoding='utf-8') as f:
        first = f.readline()
        f.seek(0)
        if first.lstrip().startswith('{'):
            rows = (json.loads(l) for l in f)
        else:
            rows = csv.DictReader(f)
        for r in rows:
            label = r['label']
            if label not in FROZEN_TAXONOMY and label != 'retrieved':
                raise ValueError('unknown taxonomy label %r for %s' % (label, r['qid']))
            if r['qid'] in out:
                raise ValueError('duplicate label for %s' % r['qid'])
            out[r['qid']] = label
    return out


def first_stage_vs_final(rows):
    """Reranker effect per question: {qid: (rank_first_stage, rank_final)}
    from rank rows carrying both fields. None = absent from that top-10."""
    out = {}
    for qid, r in rows.items():
        out[qid] = (r.get('rank_first_stage'), r.get('rank_final'))
    return out


# ---------- deep first-stage recall (k > 10) ----------

def recall_at(ranks, k):
    """Fraction of questions with a gold hit at rank <= k (None = miss).
    Works for any k, so deep first-stage rank files (top-20/50) use the same
    definition as the top-10 headline."""
    n = len(ranks)
    if n == 0:
        return None
    return round(sum(1 for r in ranks.values() if r is not None and r <= k) / n, 4)


def recall_deep_report(ranks, questions, ks=(5, 10, 20, 50)):
    """Per-source and pooled recall at several depths, for the re-derived
    first-stage rankings (Hesham stage-3 call 1: Recall@20 and @50 per source)."""
    source_of = {q['qid']: q['source'] for q in questions}
    by_src = defaultdict(dict)
    for qid, r in ranks.items():
        by_src[source_of[qid]][qid] = r
    out = {s: {('recall@%d' % k): recall_at(r, k) for k in ks}
           for s, r in sorted(by_src.items())}
    out['pooled'] = {('recall@%d' % k): recall_at(ranks, k) for k in ks}
    return out


# ---------- taxonomy labeling sample (fixed before results are seen) ----------

def stratified_sample(rows, key_fn, n, seed):
    """Deterministic stratified sample of question rows for the labeling pass.

    rows: iterable of dicts (must contain 'qid'). key_fn(row) -> stratum.
    n: total sample size, allocated proportionally by largest remainder.
    seed: pinned int. Selection per stratum uses Random(f'{seed}:{stratum}')
    over qids sorted ascending, so the sample is fixed the moment this is
    committed and does not depend on dict or file ordering. Returns qids
    sorted. Commit the call (strata, n, seed) BEFORE results are seen.
    """
    strata = defaultdict(list)
    for r in rows:
        strata[key_fn(r)].append(r['qid'])
    total = sum(len(v) for v in strata.values())
    raw = {k: n * len(v) / total for k, v in strata.items()}
    alloc = {k: int(math.floor(x)) for k, x in raw.items()}
    for k, _ in sorted(((k, raw[k] - alloc[k]) for k in raw),
                       key=lambda t: (-t[1], t[0]))[:n - sum(alloc.values())]:
        alloc[k] += 1
    out = []
    for k in sorted(alloc):
        qids = sorted(strata[k])
        take = min(alloc[k], len(qids))
        out.extend(random.Random('%s:%s' % (seed, k)).sample(qids, take))
    return sorted(out)
