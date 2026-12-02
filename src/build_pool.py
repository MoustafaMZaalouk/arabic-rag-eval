"""Build the passage pool and attach a gold passage id to every question.

The passage unit (one definition, used for all three sets): the context string
attached to each question as distributed upstream - one ARCD paragraph, one
TyDiQA-GoldP passage, or one MLQA paragraph. Nothing is re-chunked.

Passages are deduplicated across the whole pool by a hash of their normalized
text using the punctuation-stripping normalizer (src/arabic_norm.py). A
passage that appears in more than one set is stored ONCE: it stays in the
pool as a single candidate and remains the gold of questions from both sets.
Nothing is excluded from any question's candidate pool.

Gold mapping: in all three upstream formats each question is attached to
exactly one context, so each question has exactly one gold passage by
construction. This module asserts that invariant instead of assuming it.
"""

import hashlib

from src.arabic_norm import normalize


def _pid(norm_text: str) -> str:
    return 'p_' + hashlib.sha1(norm_text.encode('utf-8')).hexdigest()[:12]


def build_pool(questions: list) -> dict:
    """Return {'pool': pid -> {...}, 'questions': questions with gold_pid}."""
    pool = {}
    for q in questions:
        norm = normalize(q['passage'])
        if not norm:
            raise ValueError('empty passage after normalization: %s %s' % (q['source'], q['qid']))
        pid = _pid(norm)
        if pid in pool:
            pool[pid]['sources'].add(q['source'])
        else:
            pool[pid] = {
                'pid': pid,
                'text': q['passage'],
                'norm': norm,
                'title': q['title'],
                'sources': {q['source']},
            }
        # Gold-mapping invariant: exactly one gold passage per question.
        if 'gold_pid' in q and q['gold_pid'] != pid:
            raise ValueError('multi-gold question: %s %s' % (q['source'], q['qid']))
        q['gold_pid'] = pid
    return {'pool': pool, 'questions': questions}


def per_source_counts(pool: dict) -> dict:
    """Distinct passages attributed to each source (a multi-source passage counts once per source)."""
    counts = {}
    for entry in pool.values():
        for s in entry['sources']:
            counts[s] = counts.get(s, 0) + 1
    return counts
