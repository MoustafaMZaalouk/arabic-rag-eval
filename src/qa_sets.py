"""Load the canonical Milestone 1 evaluation sets into one common record shape.

Canonical composition (Dr. Hesham's M1 definition):
  - ARCD train+validation treated as ONE evaluation set (1,395 questions).
    The upstream HF split is arbitrary and no training is done, so both files
    are evaluation data here.
  - TyDiQA-GoldP Arabic dev rows only (921; upstream id prefix 'arabic-').
  - MLQA Arabic DEV only (517). The MLQA Arabic TEST split (5,335 questions)
    is reserved as an untouched holdout and is never evaluated in M1; it is
    read only to measure pool/test passage leakage for the disclosure note.

Every question record:
    source   : 'arcd' | 'tydiqa' | 'mlqa'
    split    : upstream split name
    qid      : upstream question id (unique within its source)
    question : question text
    title    : Wikipedia article title the passage comes from
    passage  : the gold passage text (the one passage unit used across all sets)
    answers  : list of gold answer strings
"""

import json
import os

from src.arabic_norm import normalize

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'raw')


def _load_parquet_rows(path):
    import pyarrow.parquet as pq  # lazy: smoke tests run without pyarrow
    table = pq.read_table(path)
    cols = {name: table.column(name).to_pylist() for name in table.column_names}
    return [dict(zip(cols.keys(), values)) for values in zip(*cols.values())]


def load_arcd(data_dir: str = DATA_DIR) -> list:
    out = []
    for fname, split in (('arcd-train.parquet', 'train'), ('arcd-validation.parquet', 'validation')):
        for r in _load_parquet_rows(os.path.join(data_dir, fname)):
            out.append({
                'source': 'arcd',
                'split': split,
                'qid': '%s:%s' % (split, r['id']),
                'question': r['question'],
                'title': r['title'],
                'passage': r['context'],
                'answers': list(r['answers']['text']),
            })
    return out


def load_tydiqa(data_dir: str = DATA_DIR) -> list:
    """TyDiQA-GoldP, Arabic dev rows only: upstream id prefix 'arabic-'."""
    rows = _load_parquet_rows(os.path.join(data_dir, 'tydiqa-goldp-validation.parquet'))
    out = []
    for r in rows:
        if not str(r['id']).startswith('arabic-'):
            continue
        out.append({
            'source': 'tydiqa',
            'split': 'dev',
            'qid': str(r['id']),
            'question': r['question'],
            'title': r['title'],
            'passage': r['context'],
            'answers': list(r['answers']['text']),
        })
    return out


def _read_mlqa_split(data_dir: str, split: str) -> list:
    path = os.path.join(data_dir, 'mlqa', 'MLQA_V1', split, '%s-context-ar-question-ar.json' % split)
    with open(path, encoding='utf-8') as f:
        doc = json.load(f)
    out = []
    for article in doc['data']:
        for para in article['paragraphs']:
            for qa in para['qas']:
                out.append({
                    'source': 'mlqa',
                    'split': split,
                    'qid': str(qa['id']),
                    'question': qa['question'],
                    'title': article['title'],
                    'passage': para['context'],
                    'answers': [a['text'] for a in qa['answers']],
                })
    return out


def load_mlqa(data_dir: str = DATA_DIR) -> list:
    """MLQA Arabic dev only. Test is an untouched holdout (see mlqa_test_hashes)."""
    return _read_mlqa_split(data_dir, 'dev')


def mlqa_test_passage_hashes(data_dir: str = DATA_DIR) -> set:
    """Normalized-text hashes of MLQA Arabic TEST passages (holdout).

    Used ONLY for the leakage disclosure: how many pool passages also appear
    in the untouched test split. Never used for training or evaluation.
    """
    return {normalize(q['passage']) for q in _read_mlqa_split(data_dir, 'test')}


def tydi_counts(data_dir: str = DATA_DIR) -> dict:
    """TyDiQA-GoldP Arabic row counts, computed in code from the pinned
    parquets (validation and train). Recorded in the gate report; the train
    file is downloaded only so these counts are reproducible."""
    out = {}
    for name, fname in (('validation', 'tydiqa-goldp-validation.parquet'),
                        ('train', 'tydiqa-goldp-train.parquet')):
        import pyarrow.parquet as pq
        ids = pq.read_table(os.path.join(data_dir, fname), columns=['id']).column('id').to_pylist()
        out[name] = {
            'all_rows': len(ids),
            'arabic_rows': sum(1 for i in ids if str(i).startswith('arabic-')),
        }
    return out


def load_all(data_dir: str = DATA_DIR) -> list:
    questions = load_arcd(data_dir) + load_tydiqa(data_dir) + load_mlqa(data_dir)
    seen = set()
    for q in questions:
        key = (q['source'], q['qid'])
        if key in seen:
            raise ValueError('duplicate question id within source: %r' % (key,))
        seen.add(key)
    return questions
