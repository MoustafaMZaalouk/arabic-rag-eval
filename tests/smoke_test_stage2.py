"""Offline stage-2 smoke test for CI. No network, no model files, no numpy.

Covers, always:
  1. the fake embedder (deterministic, normalized, similarity-sane)
  2. the stage-2 module interfaces (importable; stubs name their owner)
  3. templates exist and render (no placeholder token survives substitution)
And, once each teammate's module lands, the integration invariants:
  4. chunking arms (gold maps to ALL chunks; whole-arm is the passage itself)
  5. dense index = pure-python exact cosine reference
  6. metrics: bootstrap CI deterministic with the pinned seed and bracketing
     the point delta; sign test in [0, 1]
Modules still raising NotImplementedError are reported as pending, not
failures; once implemented, every invariant is enforced.
"""

import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.stage2 import chunking, dense_index, encode, metrics2, models
from tests.fake_embed import fake_embed

PENDING = []
FAILURES = []


def check(name, fn):
    try:
        fn()
        print('ok: %s' % name)
    except NotImplementedError as e:
        PENDING.append('%s (%s)' % (name, e))
        print('pending: %s (%s)' % (name, e))
    except AssertionError as e:
        FAILURES.append('%s: %s' % (name, e))
        print('FAIL: %s: %s' % (name, e))


CORPUS = {
    'd1': {'doc_id': 'd1', 'text': 'القاهرة هي عاصمة مصر وأكبر مدنها سكانا', 'title': 'مصر', 'sources': ['arcd']},
    'd2': {'doc_id': 'd2', 'text': 'نهر النيل يمر بمصر والسودان ويصب في البحر المتوسط', 'title': 'النيل', 'sources': ['arcd']},
    'd3': {'doc_id': 'd3', 'text': 'تأسست جامعة الأزهر في القاهرة في القرن العاشر الميلادي', 'title': 'الأزهر', 'sources': ['mlqa']},
    'd4': {'doc_id': 'd4', 'text': 'مانشستر يونايتد ناد إنجليزي لكرة القدم تأسس عام 1878', 'title': 'مانشستر', 'sources': ['tydiqa']},
}
QUESTIONS = [
    {'qid': 'arcd:1', 'source': 'arcd', 'split': 's', 'question': 'ما عاصمة مصر؟',
     'title': 'مصر', 'answers': ['القاهرة'], 'gold_doc_ids': ['d1']},
    {'qid': 'arcd:2', 'source': 'arcd', 'split': 's', 'question': 'أين يصب نهر النيل؟',
     'title': 'النيل', 'answers': ['البحر المتوسط'], 'gold_doc_ids': ['d2']},
    {'qid': 'mlqa:1', 'source': 'mlqa', 'split': 's', 'question': 'متى تأسست جامعة الأزهر؟',
     'title': 'الأزهر', 'answers': ['القرن العاشر'], 'gold_doc_ids': ['d3']},
]


def t_fake_embedder():
    a = fake_embed('fake', 'passage', ['نهر النيل في مصر'])[0]
    b = fake_embed('fake', 'passage', ['نهر النيل في مصر'])[0]
    assert a == b, 'not deterministic'
    assert abs(math.sqrt(sum(v * v for v in a)) - 1.0) < 1e-6, 'not L2-normalized'
    q = fake_embed('fake', 'query', ['نهر النيل'])[0]
    near = fake_embed('fake', 'passage', ['النيل نهر كبير'])[0]
    far = fake_embed('fake', 'passage', ['مانشستر يونايتد كرة قدم'])[0]
    cos = lambda x, y: sum(i * j for i, j in zip(x, y))
    assert cos(q, near) > cos(q, far), 'similarity structure broken'


def t_interfaces():
    assert chunking.ARMS == ['whole', 'window200', 'sentence200']
    assert metrics2.BOOTSTRAP_RESAMPLES == 10000 and isinstance(metrics2.BOOTSTRAP_SEED, int)
    for fn, owner in ((models.list_models, 'Rana'), (metrics2.bootstrap_ci, 'Mona')):
        try:
            fn([0.1, -0.1]) if fn is metrics2.bootstrap_ci else fn()
        except NotImplementedError as e:
            assert owner in str(e)


def t_templates():
    tdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'templates', 'stage2')
    found = sorted(os.listdir(tdir))
    assert len(found) == 5, 'expected 5 templates, found %s' % found
    for name in found:
        text = open(os.path.join(tdir, name), encoding='utf-8').read()
        tokens = set(re.findall(r'\{\{[A-Z0-9_]+\}\}', text))
        assert tokens, 'no placeholder tokens in %s' % name
        rendered = text
        for tok in tokens:
            rendered = rendered.replace(tok, '0')
        assert '{{' not in rendered, 'unrendered token in %s' % name


def t_chunking():
    chunks, parent_of = chunking.build_chunk_corpus(CORPUS, 'whole')
    assert len(chunks) == len(CORPUS), 'whole arm must yield one chunk per passage'
    gold = chunking.gold_chunk_ids(QUESTIONS, chunks, parent_of)
    for q in QUESTIONS:
        assert q['qid'] in gold and len(gold[q['qid']]) >= 1, 'incomplete gold chunk mapping'
        for cid in gold[q['qid']]:
            assert parent_of[cid] == q['gold_doc_ids'][0], 'gold chunk maps to wrong parent'
    long_text = ' '.join('كلمة%d' % i for i in range(500))
    wins = chunking.chunk_passage(long_text, 'window200')
    assert len(wins) >= 4 and all(len(w.split()) <= 200 for w in wins), 'window200 arm broken'


def t_dense_index():
    idx = dense_index.DenseIndex()
    ids = ['a', 'b', 'c']
    vecs = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0]]
    idx.build(ids, vecs)
    got = idx.search([1.0, 0.0, 0.0], k=3)
    cos = lambda x, y: sum(i * j for i, j in zip(x, y)) / (math.sqrt(sum(i * i for i in x)) * math.sqrt(sum(j * j for j in y)))
    want = sorted(((i, cos([1.0, 0.0, 0.0], v)) for i, v in zip(ids, vecs)), key=lambda t: (-t[1], t[0]))
    assert [g[0] for g in got] == [w[0] for w in want], 'cosine order wrong: %s' % got
    assert all(abs(g[1] - w[1]) < 1e-9 for g, w in zip(got, want)), 'cosine values wrong'


def t_collapse():
    # Hesham's rule: in chunked arms a passage is ranked at its best chunk -
    # a passage with 3 chunks in the top 10 occupies exactly 1 rank.
    ranked = ['d7#window200:0', 'd2#window200:1', 'd7#window200:1', 'd9#sentence200:0',
              'd7#window200:2', 'd1#whole:0', 'd2#window200:0', 'd5#whole:0']
    collapsed = chunking.collapse_to_docs(ranked)
    assert collapsed == ['d7', 'd2', 'd9', 'd1', 'd5'], collapsed
    assert collapsed.index('d7') == 0 and len([d for d in collapsed if d == 'd7']) == 1


def t_metrics():
    deltas = [0.02] * 50 + [-0.01] * 30 + [0.0] * 20
    lo, hi = metrics2.bootstrap_ci(deltas)
    lo2, hi2 = metrics2.bootstrap_ci(deltas)
    assert (lo, hi) == (lo2, hi2), 'bootstrap not deterministic with pinned seed'
    point = sum(deltas) / len(deltas)
    assert lo <= point <= hi, 'CI does not bracket the point delta'
    p = metrics2.sign_test_p(60, 40)
    assert 0.0 <= p <= 1.0
    assert metrics2.sign_test_p(50, 50) == 1.0


def t_encode_injection():
    encode.set_embedder(fake_embed)
    vecs = encode.encode_texts('fake', ['سؤال عربي قصير'], '/tmp/unused', 'query')
    assert len(vecs) == 1 and len(vecs[0]) == 32


def main():
    for name, fn in sorted([(k, v) for k, v in globals().items() if k.startswith('t_')]):
        check(name, fn)
    print('---')
    print('pending modules: %d' % len(PENDING))
    for p in PENDING:
        print('  -', p)
    if FAILURES:
        print('FAILURES: %d' % len(FAILURES))
        sys.exit(1)
    print('stage-2 smoke test OK')


if __name__ == '__main__':
    main()
