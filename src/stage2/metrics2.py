"""Stage-2 metrics (owner: Mona). Exact signatures per templates/stage2
interface contract; metric definitions identical to Milestone 1.

Definitions
  Recall@k : fraction of questions with ANY gold id in the top k
  MRR@10   : mean 1/rank of the first gold id in the top 10 (0 if none)
Gold is matched by id identity. In chunked arms a question's gold is the set
of chunk ids whose parent is its gold passage (chunking.gold_chunk_ids).

Statistics
  bootstrap_ci: paired percentile bootstrap over per-question deltas,
  deterministic under the pinned seed (stdlib random only - the same numbers
  with or without numpy installed, so CI and the pipeline agree).
  sign_test_p: exact two-sided binomial on wins/losses (ties dropped by the
  caller), integer math via math.comb - no scipy.

Determinism: bootstrap_ci(deltas) called twice on the same list returns the
same (lo, hi). The seed is pinned module state, not a global RNG.
"""

import json
import math
import os
import random
import re

K_VALUES = (5, 10)
MRR_K = 10
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261202

_TOKEN = re.compile(r'\{\{[A-Z0-9_]+\}\}')


# ---------- ranking ----------

def ranks_from_run(index, questions, gold_map, k=10, parent_of=None, fetch_k=500):
    """Score every question against an index; return {qid: rank|None}.

    index: an object with .search(query, k) -> [(doc_id, score), ...]
           (BM25Index, or an adapter exposing search(question_text, k) over a
           DenseIndex), or a plain callable (question_text, k) -> [(id, score)].
    questions: list of question dicts (uses 'qid' and 'question').
    gold_map: chunk level - {qid: [all gold chunk ids]}; with parent_of set
           (collapsed passage-level headline) - {qid: [gold passage ids]}.
    rank is 1-based; None when no gold id appears in the top k.

    Collapsed mode (parent_of given): the retriever is queried fetch_k deep,
    the chunk ranking is collapsed so each passage holds exactly one rank
    (its best chunk's position), and the top k PASSAGES are scored. fetch_k
    must exceed k by enough to survive chunk duplication (pool chunks here
    number in the low thousands; 500 is ample for k=10).
    """
    ranks = {}
    for q in questions:
        golds = set(gold_map[q['qid']])
        depth = fetch_k if parent_of is not None else k
        ranked = index(q['question'], depth) if callable(index) else index.search(q['question'], k=depth)
        if parent_of is not None:
            ranked = collapse_ranking(ranked, parent_of, k)
        rank = None
        for pos, (doc_id, _score) in enumerate(ranked[:k], start=1):
            if doc_id in golds:
                rank = pos
                break
        ranks[q['qid']] = rank
    return ranks


# ---------- metrics ----------

def recall_mrr(ranks):
    """Pooled metrics for {qid: rank|None}: micro average over questions."""
    n = len(ranks)
    if n == 0:
        return {'n': 0, 'recall@5': None, 'recall@10': None, 'mrr@10': None}
    rs = list(ranks.values())
    return {
        'n': n,
        'recall@5': round(sum(1 for r in rs if r is not None and r <= 5) / n, 4),
        'recall@10': round(sum(1 for r in rs if r is not None and r <= 10) / n, 4),
        'mrr@10': round(sum((1.0 / r) if (r is not None and r <= MRR_K) else 0.0
                            for r in rs) / n, 4),
    }


def recall_mrr_by_source(ranks, questions):
    """{source: recall_mrr(...)} plus 'pooled', preserving M1 definitions."""
    source_of = {q['qid']: q['source'] for q in questions}
    by_source = {}
    for qid, rank in ranks.items():
        by_source.setdefault(source_of[qid], {})[qid] = rank
    out = {s: recall_mrr(r) for s, r in sorted(by_source.items())}
    out['pooled'] = recall_mrr(ranks)
    return out


# ---------- paired comparisons ----------

def _check_paired(ranks_a, ranks_b):
    if set(ranks_a) != set(ranks_b):
        raise ValueError('paired comparison needs identical qid sets '
                         '(%d vs %d)' % (len(ranks_a), len(ranks_b)))


def recall10_deltas(ranks_a, ranks_b):
    """Per-question recall@10 outcomes of A minus B, aligned by qid (sorted).
    Feed straight into bootstrap_ci for the pooled Recall@10 delta CI."""
    _check_paired(ranks_a, ranks_b)
    def hit(r):
        return 1.0 if (r is not None and r <= 10) else 0.0
    return [hit(ranks_a[q]) - hit(ranks_b[q]) for q in sorted(ranks_a)]


def wins_losses(ranks_a, ranks_b, k=10):
    """(wins, losses) for the sign test: A hits@k and B misses, and reverse."""
    _check_paired(ranks_a, ranks_b)
    def hit(r):
        return r is not None and r <= k
    wins = sum(1 for q in ranks_a if hit(ranks_a[q]) and not hit(ranks_b[q]))
    losses = sum(1 for q in ranks_a if hit(ranks_b[q]) and not hit(ranks_a[q]))
    return wins, losses


def bootstrap_ci(deltas, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """95% percentile CI on the mean of per-question deltas.

    Exact method (so third parties match bit-for-bit): a FRESH
    random.Random(seed) is created per call. Each of the n_resamples
    (default 10,000) resamples draws rng.choices(deltas, k=n) - i.i.d.
    uniform resampling with replacement from the per-question deltas -
    and its statistic is the plain arithmetic mean. The n_resamples means
    are sorted ascending; the interval is
    [means[int(0.025 * n_resamples)], means[min(n_resamples - 1, int(0.975 * n_resamples))]]
    (indices 250 and 9,750 at the default). Stdlib only, no numpy, so the
    CI is byte-identical between CI and pipeline runs.
    """
    n = len(deltas)
    if n == 0:
        raise ValueError('bootstrap_ci needs at least one delta')
    rng = random.Random(seed)
    means = []
    for _ in range(n_resamples):
        means.append(sum(rng.choices(deltas, k=n)) / n)
    means.sort()
    lo = means[int(0.025 * n_resamples)]
    hi = means[min(n_resamples - 1, int(0.975 * n_resamples))]
    return lo, hi


def sign_test_p(wins, losses):
    """Exact two-sided sign test p-value (binomial, ties already excluded)."""
    m = wins + losses
    if m == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(m, i) for i in range(0, k + 1))
    return min(1.0, 2 * tail / (1 << m))


# ---------- efficiency + results rendering ----------

def efficiency_row(arm, retriever, pool_passages=None, encode_s=None,
                   index_s=None, query_s_total=None, queries=None,
                   peak_mb=None, notes=None):
    """One efficiency-table row. Values are recorded by the pipeline; this
    function only shapes the row (None renders as '-' downstream)."""
    return {'arm': arm, 'retriever': retriever, 'pool_passages': pool_passages,
            'encode_s': encode_s, 'index_s': index_s,
            'query_s_total': query_s_total, 'queries': queries,
            'peak_mb': peak_mb, 'notes': notes}


def render_template(text, mapping):
    """Substitute {{TOKEN}} placeholders. Any surviving token is an error."""
    def sub(m):
        tok = m.group(0)[2:-2]
        if tok not in mapping:
            raise KeyError('template token %s has no value' % m.group(0))
        return str(mapping[tok])
    out = _TOKEN.sub(sub, text)
    if '{{' in out:
        raise ValueError('unrendered template token remains')
    return out


def write_results(pages, templates_dir, out_dir):
    """Render every template in templates/stage2/ into results/.

    pages: {template_filename: {TOKEN: replacement_text}}. Output filenames
    equal template filenames (06_stage2_headline.md, 07_chunking_ablation.md,
    08_examples_stage2.md, 09_efficiency.md, 10_sensitivity_per_set_pool.md).
    Missing template files raise; tokens without values raise (no silent
    placeholders in committed results).
    """
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for name in sorted(os.listdir(templates_dir)):
        with open(os.path.join(templates_dir, name), encoding='utf-8') as f:
            text = f.read()
        rendered = render_template(text, pages.get(name, {}))
        path = os.path.join(out_dir, name)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(rendered)
        written.append(path)
    return written


# ---------- table builders (produce the replacement text for templates) ----------

def metric_table(rows, sources=('pooled',)):
    """Markdown table lines for [(label, metrics_dict)] rows."""
    lines = ['| retriever | n | Recall@5 | Recall@10 | MRR@10 |',
             '| --- | --- | --- | --- | --- |']
    for label, m in rows:
        lines.append('| %s | %d | %s | %s | %s |' % (
            label, m['n'], m['recall@5'], m['recall@10'], m['mrr@10']))
    return '\n'.join(lines)


def efficiency_table(rows):
    lines = ['| arm | retriever | pool | encode s | index s | query s total | queries | peak MB |',
             '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in rows:
        v = lambda x: '-' if x is None else x
        lines.append('| %s | %s | %s | %s | %s | %s | %s | %s |' % (
            v(r['arm']), v(r['retriever']), v(r['pool_passages']), v(r['encode_s']),
            v(r['index_s']), v(r['query_s_total']), v(r['queries']), v(r['peak_mb'])))
    return '\n'.join(lines)


# ---------- collapsed passage-level ranking (chunked-arm headline) ----------

def collapse_ranking(ranked, parent_of, k):
    """Collapse a chunk-level ranking to passage level: each passage appears
    once, at the position of its best-ranked chunk; ties keep retrieval order
    (deterministic, since retrievers break ties by id upstream).
    ranked: [(chunk_id, score), ...] best-first. parent_of: {chunk_id: doc_id}.
    Returns [(doc_id, score), ...] truncated to k passages.
    """
    seen = set()
    out = []
    for chunk_id, score in ranked:
        doc_id = parent_of.get(chunk_id, chunk_id)  # whole arm: chunk == passage
        if doc_id in seen:
            continue
        seen.add(doc_id)
        out.append((doc_id, score))
        if len(out) >= k:
            break
    return out


def filter_ranks(ranks, qids):
    """Restrict {qid: rank} to a qid subset (e.g., long-passage questions)."""
    keep = set(qids)
    return {q: r for q, r in ranks.items() if q in keep}


def noise_statement(delta, lo, hi, label_a, label_b):
    """Plain-language read of a paired delta CI, for results text."""
    if lo <= 0 <= hi:
        return ('%s vs %s: delta %+.4f with 95%% CI [%+.4f, %+.4f] includes 0 - '
                'the arms are within noise of each other on this sample.'
                % (label_a, label_b, delta, lo, hi))
    direction = 'above' if lo > 0 else 'below'
    return ('%s vs %s: delta %+.4f with 95%% CI [%+.4f, %+.4f] excludes 0 - '
            '%s is measurably %s on this sample.'
            % (label_a, label_b, delta, lo, hi, label_a, direction))
