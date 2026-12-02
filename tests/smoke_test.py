"""Offline smoke test for CI: builds a tiny fixture pool, runs the duplicate
gate, the BM25 index and the evaluator, and checks the invariants of the
canonical design (multi-source passages stored once, never excluded). No
network, no large downloads, finishes in seconds.
"""

import os
import tempfile

from src import bm25_index, build_pool, duplicate_report, evaluate, examples

QUESTIONS = [
    {'source': 'arcd', 'split': 'validation', 'qid': 'validation:a1', 'question': 'من هو حمزة بن عبد المطلب؟',
     'title': 't1', 'passage': 'حمزة بن عبد المطلب هو عم النبي محمد وأحد الصحابة.', 'answers': ['عم النبي محمد']},
    {'source': 'arcd', 'split': 'train', 'qid': 'train:a2', 'question': 'ما عاصمة مصر؟',
     'title': 't2', 'passage': 'القاهرة هي عاصمة جمهورية مصر العربية وأكبر مدنها.', 'answers': ['القاهرة']},
    {'source': 'tydiqa', 'split': 'dev', 'qid': 'arabic-1', 'question': 'كم عدد سكان القاهرة؟',
     'title': 't3', 'passage': 'يبلغ عدد سكان مدينة القاهرة نحو عشرة ملايين نسمة.', 'answers': ['عشرة ملايين']},
    # cross-set duplicate: same passage text, gold for questions from two sets
    {'source': 'tydiqa', 'split': 'dev', 'qid': 'arabic-2', 'question': 'أين يقع نهر النيل؟',
     'title': 't4', 'passage': 'نهر النيل يقع في شمال شرق أفريقيا ويمر بمصر.', 'answers': ['شمال شرق أفريقيا']},
    {'source': 'mlqa', 'split': 'dev', 'qid': 'm1', 'question': 'أين يمر نهر النيل؟',
     'title': 't4', 'passage': 'نهر النيل يقع في شمال شرق أفريقيا ويمر بمصر!', 'answers': ['شمال شرق أفريقيا']},
    {'source': 'mlqa', 'split': 'dev', 'qid': 'm2', 'question': 'متى تأسست جامعة الأزهر؟',
     'title': 't5', 'passage': 'تأسست جامعة الأزهر في القاهرة في القرن العاشر الميلادي.', 'answers': ['القرن العاشر']},
]


def main() -> None:
    tmp = tempfile.mkdtemp()
    built = build_pool.build_pool([dict(q) for q in QUESTIONS])
    pool, questions = built['pool'], built['questions']

    # duplicate (punctuation-stripping normalizer): the Nile passage is one pool entry with two sources
    nile = [e for e in pool.values() if 'النيل' in e['norm']]
    assert len(nile) == 1 and nile[0]['sources'] == {'tydiqa', 'mlqa'}, 'duplicate merge failed'

    report = duplicate_report.compute_report(pool, questions, test_hashes=set())
    duplicate_report.write_report(report, tmp)
    assert report['multi_source_passages'] == 1
    pair = [p for p in report['pairwise_overlap'] if p['pair'] == ['tydiqa', 'mlqa']][0]
    assert pair['shared_passages'] == 1
    assert pair['questions_in_tydiqa_with_shared_gold'] == 1
    assert pair['questions_in_mlqa_with_shared_gold'] == 1

    index = bm25_index.BM25Index(os.path.join(tmp, 't.sqlite'))
    index.build(pool)
    results = evaluate.evaluate(index, questions, report)
    evaluate.write_results(results, tmp)
    examples.write_examples(index, questions, pool, tmp)

    # canonical: nothing is excluded; the shared gold stays retrievable from BOTH sets
    assert results['excluded'] == 0
    assert results['per_source']['tydiqa']['recall@5'] == 1.0
    assert results['per_source']['mlqa']['recall@5'] == 1.0
    assert results['per_source']['tydiqa']['shared_gold_questions'] == 1
    assert results['per_source']['mlqa']['shared_gold_questions'] == 1
    o = results['overall']
    assert o['n'] == 6 and o['recall@10'] == 1.0 and 0.0 < o['mrr@10'] <= 1.0
    index.close()
    assert os.path.exists(os.path.join(tmp, '03_example_retrievals.md'))
    print('smoke test OK:', o)


if __name__ == '__main__':
    main()
