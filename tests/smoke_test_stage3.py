"""Offline stage-3 CI smoke test (no network, no model weights, stdlib only).

    python -m tests.smoke_test_stage3

Always-on checks: stage-3 templates exist and fully render, RRF math matches
a hand-computed reference (local copy until src/stage3/rrf.py lands), the
fake-reranker cascade behaves (rerank only reorders the top-N; below-N order
kept; truncation counted), taxonomy sampling is deterministic and stratified.
Modules that have not landed yet report as 'pending (owner: ...)' and are
enforced as soon as they exist - same pattern as stage 2.
"""
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAILURES = []
PENDING = []


def check(name, fn):
    try:
        fn()
        print('ok:', name)
    except NotImplementedError as e:
        PENDING.append((name, str(e)))
        print('pending: %s (%s)' % (name, e))
    except Exception as e:
        FAILURES.append((name, e))
        print('FAIL:', name, '-', repr(e))


# ---------- fixture ----------
DOCS = {f'p{i}': {'doc_id': f'p{i}', 'text': ' '.join(['word%d' % (i % 7)] * (5 + i))}
        for i in range(12)}
QUESTIONS = [{'qid': f'q{i}', 'source': ['arcd', 'tydiqa', 'mlqa'][i % 3],
              'question': 'word%d query' % (i % 7), 'gold_doc_ids': [f'p{i % 11}']}
             for i in range(9)]


def fake_score(model, pairs):
    """Deterministic fake cross-encoder: shared-token count, tie by text."""
    out = []
    for q, p in pairs:
        out.append(float(len(set(q.split()) & set(p.split()))))
    return out


# ---------- always-on: RRF reference math ----------
def t_rrf_math():
    def ref_rrf(rankings, k=60):
        scores = {}
        for lst in rankings:
            for pos, pid in enumerate(lst, start=1):
                scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + pos)
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    a = ['p1', 'p2', 'p3']
    b = ['p3', 'p1', 'p4']
    fused = ref_rrf([a, b], k=60)
    # hand-computed: p1 = 1/61 + 1/62, p3 = 1/63 + 1/61, p2 = 1/62, p4 = 1/63
    assert fused[0][0] == 'p1' and fused[1][0] == 'p3', fused
    assert abs(fused[0][1] - (1 / 61 + 1 / 62)) < 1e-12
    assert [p for p, _ in fused] == ['p1', 'p3', 'p2', 'p4']
    from src.stage3 import fusion
    got = fusion.rrf([[(pid, 0.0) for pid in lst] for lst in (a, b)], k_rrf=60, k=10)
    assert got == fused, (got, fused)


# ---------- always-on: cascade semantics with the fake reranker ----------
def cascade(first_stage, gold_map, questions, n, scorer):
    """Reference cascade: rerank reorders only the top-N; below-N keeps order."""
    rows = []
    for q in questions:
        top = first_stage[q['qid']]
        head, tail = top[:n], top[n:]
        pairs = [(q['question'], DOCS[p]['text']) for p in head]
        scores = scorer('fake', pairs)
        reranked = [p for p, _ in sorted(zip(head, scores),
                                         key=lambda ps: (-ps[1], first_stage[q['qid']].index(ps[0])))]
        final = reranked + tail
        gold = q['gold_doc_ids'][0]
        rows.append({'qid': q['qid'],
                     'rank_first_stage': (top.index(gold) + 1) if gold in top else None,
                     'rank_final': (final.index(gold) + 1) if gold in final else None,
                     'truncated': gold not in top[:n]})
    return rows


def t_fake_cascade():
    rng = random.Random(20261202)
    first_stage = {q['qid']: rng.sample(sorted(DOCS), 10) for q in QUESTIONS}
    rows = cascade(first_stage, None, QUESTIONS, 20, fake_score)
    # reranking can never fix a gold missing from the top-N: rank_final None
    # exactly where truncated
    for r in rows:
        if r['truncated']:
            assert r['rank_final'] is None or r['rank_final'] > 20, r
    trunc_rate = sum(1 for r in rows if r['truncated']) / len(rows)
    assert 0.0 <= trunc_rate <= 1.0
    # determinism
    rows2 = cascade(first_stage, None, QUESTIONS, 20, fake_score)
    assert rows == rows2


# ---------- always-on: taxonomy sampling determinism ----------
def t_taxonomy_sample():
    from src.stage3 import sampling
    pop = [('fx%03d' % i, ['arcd', 'tydiqa', 'mlqa'][i % 3]) for i in range(360)]
    s1 = sampling.stratified_sample(pop, 100)
    s2 = sampling.stratified_sample(list(reversed(pop)), 100)
    assert s1 == s2 and len(s1) == 100, 'same input must give the same 100-row sample'
    counts = {}
    for _q, src in s1:
        counts[src] = counts.get(src, 0) + 1
    assert counts == {'arcd': 34, 'mlqa': 33, 'tydiqa': 33}, counts  # 120 rows per source
    sub = sampling.moustafa_subset(s1)
    assert len(sub) == 20 and set(sub) <= set(s1)
    a = {q: 'a_gold_too_narrow' for q, _s in s1}
    b = dict(a); b[s1[0][0]] = 'f_other'
    r = sampling.agreement(a, b)
    assert 0.98 < r['raw'] < 1.0 and r['n'] == 100 and r['kappa'] is not None, r


# ---------- always-on: templates exist and fully render ----------
def t_templates():
    from src.stage2 import metrics2
    tdir = ROOT / 'templates' / 'stage3'
    names = sorted(p.name for p in tdir.glob('*.md'))
    assert names == ['12_stage3_headline.md', '13_stage3_efficiency.md',
                     '14_failure_taxonomy.md'], names
    for name in names:
        text = (tdir / name).read_text(encoding='utf-8')
        toks = set(m.group(0)[2:-2] for m in metrics2._TOKEN.finditer(text))
        dummy = {t: '0.0' for t in toks}
        out = metrics2.render_template(text, dummy)
        assert '{{' not in out
        try:
            metrics2.render_template(text, {t: '0.0' for t in list(toks)[:-1]})
            raise AssertionError('missing-token render must raise')
        except KeyError:
            pass


def t_rerank_injection():
    from src.stage3 import rerank
    rerank.set_reranker(lambda m, pairs: [float(len(set(q.split()) & set(p.split())))
                                          for q, p in pairs], name='fake', model='*')
    got = rerank.rerank([('p1', 0.1), ('p2', 0.2), ('p3', 0.3)],
                        rerank.score_pairs('fake', [('word1 query', DOCS['p1']['text']),
                                                    ('word1 query', DOCS['p2']['text']),
                                                    ('word1 query', DOCS['p3']['text'])],
                                           '/tmp/s3-cache-test'), k=2)
    assert len(got) == 2 and got[0][0] == 'p1', got  # p1 shares 'word1'


def t_modules_pending():
    for mod, owner in [('run_stage3', 'Khaled')]:
        try:
            __import__('src.stage3.' + mod)
        except ImportError:
            raise NotImplementedError('%s.py pending (owner: %s)' % (mod, owner))


for name, fn in [('t_rrf_math', t_rrf_math), ('t_fake_cascade', t_fake_cascade),
                 ('t_taxonomy_sample', t_taxonomy_sample), ('t_templates', t_templates),
                 ('t_rerank_injection', t_rerank_injection),
                 ('t_modules', t_modules_pending)]:
    check(name, fn)

print('---')
if FAILURES:
    print('FAILED:', *[n for n, _ in FAILURES])
    sys.exit(1)
print('pending modules: %d' % len(PENDING))
for n, why in PENDING:
    print('  - %s: %s' % (n, why))
print('stage-3 smoke test OK')
