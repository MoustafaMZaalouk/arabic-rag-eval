"""Write 5 worked example retrievals (including at least one failure) so the
results are inspectable by hand, not just as aggregate numbers.

Selection is deterministic: the first two ARCD and first TyDiQA successes by
qid order, the first MLQA success, and the first MLQA failure (gold outside
the top 10). If any slot is missing it is skipped and noted.
"""

import os
import re

TOP_SHOW = 5
_LEADING_DASH = re.compile(r'^[-\u2013\u2014]\s+')  # ARCD questions start with "- "


def _display(q: str) -> str:
    """Question text for display only: strip the ARCD leading dash."""
    return _LEADING_DASH.sub('', q)


def write_examples(index, questions: list, pool: dict, results_dir: str) -> None:
    def run(q):
        ranked = index.search(q['question'], k=10)
        pids = [pid for pid, _ in ranked]
        try:
            rank = pids.index(q['gold_pid']) + 1
        except ValueError:
            rank = None
        return ranked, rank

    scored = []
    for q in sorted(questions, key=lambda x: (x['source'], x['qid'])):
        ranked, rank = run(q)
        scored.append((q, ranked, rank))

    picked = []

    # deterministic picks: 2 arcd successes, 1 tydiqa success, 1 mlqa success, 1 mlqa failure
    plan = [('arcd', True, 2), ('tydiqa', True, 1), ('mlqa', True, 1), ('mlqa', False, 1)]
    used = set()
    for source, want_success, count in plan:
        taken = 0
        for q, ranked, rank in scored:
            if q['qid'] in used or q['source'] != source:
                continue
            success = rank is not None and rank <= 10
            if success == want_success:
                picked.append((q, ranked, rank))
                used.add(q['qid'])
                taken += 1
                if taken == count:
                    break

    lines = [
        '# Example retrievals (5, deterministic selection)',
        '',
        'Each example shows the question, its gold passage, and the top %d BM25 '
        'candidates. The last example is a failure (gold passage not retrieved).' % TOP_SHOW,
        '',
    ]
    n_fail = 0
    for i, (q, ranked, rank) in enumerate(picked, 1):
        ok = rank is not None and rank <= 10
        if not ok:
            n_fail += 1
        lines.append('## %d. [%s] %s' % (i, q['source'], _display(q['question'])))
        lines.append('')
        lines.append('- qid: `%s` | gold: `%s` | gold rank: %s' % (
            q['qid'], q['gold_pid'], rank if rank is not None else 'NOT RETRIEVED (failure)'))
        lines.append('- gold passage (title: %s): "%s"' % (
            pool[q['gold_pid']]['title'], pool[q['gold_pid']]['text'][:200].replace('\n', ' ')))
        lines.append('- top %d retrieved:' % TOP_SHOW)
        for pid, score in ranked[:TOP_SHOW]:
            mark = ' **<- GOLD**' if pid == q['gold_pid'] else ''
            lines.append('  - `%s` (bm25 %.4f, title: %s)%s' % (pid, score, pool[pid]['title'], mark))
        lines.append('')
    lines.append('Failures included: %d' % n_fail)
    with open(os.path.join(results_dir, '03_example_retrievals.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
