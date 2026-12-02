"""Deterministic stratified sampling for the failure taxonomy (stage 3). Pure stdlib."""
import hashlib, math
from collections import defaultdict

SEED = 20261202
CATEGORIES = ["a_gold_too_narrow", "b_underspecified", "c_lexical_morphological",
              "d_near_duplicate", "e_entity_number", "f_other"]

def _key(seed, salt, qid):
    return hashlib.sha256(("%s|%s|%s" % (seed, salt, qid)).encode("utf-8")).hexdigest()

def allocate(counts, total, floor=0):
    """Largest-remainder proportional allocation; each stratum gets min(count, max(floor, share))."""
    n = sum(counts.values())
    if n <= total:
        return dict(counts)
    raw = {s: c * total / n for s, c in counts.items()}
    out = {s: min(counts[s], max(floor, int(math.floor(r)))) for s, r in raw.items()}
    rem = sorted(counts, key=lambda s: (-(raw[s] - math.floor(raw[s])), s))
    i = 0
    while sum(out.values()) < total and i < 10 * len(rem):
        s = rem[i % len(rem)]; i += 1
        if out[s] < counts[s]:
            out[s] += 1
    while sum(out.values()) > total:  # floors can overshoot
        s = max(out, key=lambda k: (out[k] - floor, k))
        if out[s] <= floor: break
        out[s] -= 1
    return out

def stratified_sample(items, total=100, seed=SEED, salt="taxonomy", floor=0):
    """items: iterable of (qid, source). Returns sorted list of (qid, source). Same input -> same output."""
    by = defaultdict(list)
    for qid, src in set(items):
        by[src].append(qid)
    alloc = allocate({s: len(v) for s, v in by.items()}, total, floor)
    out = []
    for s, qids in by.items():
        qids.sort(key=lambda q: _key(seed, salt, q))
        out += [(q, s) for q in qids[:alloc[s]]]
    return sorted(out)

def moustafa_subset(sample, total=20, seed=SEED):
    """Deterministic stratified 20 from the 100, different salt."""
    return stratified_sample(sample, total, seed, "moustafa20")

def blinded_rows(subset, questions, corpus):
    """Rows for his sheet: no team label, no category. questions: qid->dict; corpus: doc_id->text."""
    rows = []
    for qid, src in subset:
        q = questions[qid]
        rows.append({"qid": qid, "question": q["question"], "answers": q.get("answers"),
                     "gold_passages": [corpus[g] for g in q["gold_doc_ids"] if g in corpus],
                     "category": ""})
    return rows

def agreement(a, b):
    """a, b: dict qid->category. Returns raw agreement, Cohen's kappa, n (small-sample caveat applies)."""
    ids = sorted(set(a) & set(b)); n = len(ids)
    if n == 0:
        return {"n": 0, "raw": None, "kappa": None}
    po = sum(a[i] == b[i] for i in ids) / n
    cats = set(a[i] for i in ids) | set(b[i] for i in ids)
    pe = sum((sum(a[i] == c for i in ids) / n) * (sum(b[i] == c for i in ids) / n) for c in cats)
    kappa = None if pe == 1 else (po - pe) / (1 - pe)
    return {"n": n, "raw": po, "kappa": kappa,
            "caveat": "n is small; kappa has a very wide interval, report with raw agreement"}
