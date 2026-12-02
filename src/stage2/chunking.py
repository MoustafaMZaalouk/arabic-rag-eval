"""Chunking arms for the stage-2 ablation. Pure text processing; no models.

Words = whitespace-separated tokens of the cleaned passage (stated unit; this is
NOT model tokens). Arms:
  whole   control: one chunk = the whole passage
  window200  windows of 200 words, stride 100 (50% overlap); the last window ends at
          the passage end; a passage of <=200 words stays one chunk
  sentence200 sentences packed greedily into chunks of <=200 words; a single sentence
          longer than 200 words is hard-split into <=200-word pieces (no overlap).
          Sentence ends: . ! ? and Arabic ؟ ۔ followed by whitespace, or a newline.
          ASSUMPTION: "sentence chunks up to ~200 words" read as greedy packing.
chunk_id = "<doc_id>#<arm>:<index>" (deterministic). Gold: a question's gold
passage maps to ALL chunks of that passage (gold_chunk_ids). To keep k meaning
"k passages" in every arm, use collapse_to_docs() on a ranked chunk-id list before
Recall/MRR (a doc is ranked at its best chunk); choice flagged for review."""
import json, re
from collections import defaultdict

WIN, STRIDE = 200, 100
_SENT = re.compile(r"(?<=[.!?\u061F\u06D4])\s+|\n+")

def words(text): return text.split()

def _chunk(doc_id, arm, i, ws, start):
    return {"chunk_id": f"{doc_id}#{arm}:{i}", "doc_id": doc_id, "arm": arm, "index": i,
            "start_word": start, "n_words": len(ws), "text": " ".join(ws)}

def chunk_whole(doc_id, text):
    ws = words(text)
    return [_chunk(doc_id, "whole", 0, ws, 0)] if ws else []

def chunk_windows(doc_id, text, win=WIN, stride=STRIDE):
    ws = words(text); n = len(ws)
    if not ws: return []
    if n <= win: return [_chunk(doc_id, "window200", 0, ws, 0)]
    out, s, i = [], 0, 0
    while True:
        e = min(s + win, n)
        out.append(_chunk(doc_id, "window200", i, ws[s:e], s)); i += 1
        if e == n: break
        s += stride
    return out

def chunk_sentences(doc_id, text, cap=WIN):
    sents = [s for s in _SENT.split(text) if s and s.strip()]
    out, cur, cur_start, pos, i = [], [], 0, 0, 0
    def flush():
        nonlocal cur, i, cur_start
        if cur:
            out.append(_chunk(doc_id, "sentence200", i, cur, cur_start)); i += 1; cur = []
    for s in sents:
        sw = words(s)
        if not sw: continue
        if len(sw) > cap:                      # very long sentence: hard split
            flush()
            for k in range(0, len(sw), cap):
                piece = sw[k:k + cap]
                out.append(_chunk(doc_id, "sentence200", i, piece, pos + k)); i += 1
            pos += len(sw); cur_start = pos; continue
        if cur and len(cur) + len(sw) > cap:
            flush(); cur_start = pos
        if not cur: cur_start = pos
        cur += sw; pos += len(sw)
    flush()
    return out

_FN = {"whole": chunk_whole, "window200": chunk_windows, "sentence200": chunk_sentences}
ARMS = ["whole", "window200", "sentence200"]      # interface: list of arm names

def assert_chunks(doc_id, text, chunks):
    """Raises AssertionError on any violation: >=1 chunk, unique ids, every chunk a
    contiguous word run of the passage at its start_word, all words covered."""
    ws = words(text)
    assert chunks, f"no chunks for {doc_id}"
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)
    covered = [False] * len(ws)
    for c in chunks:
        cw = words(c["text"])
        assert ws[c["start_word"]:c["start_word"] + len(cw)] == cw, f"{c['chunk_id']} not a contiguous run"
        assert c["n_words"] == len(cw) and c["doc_id"] == doc_id
        for j in range(c["start_word"], c["start_word"] + len(cw)): covered[j] = True
    assert all(covered), f"{doc_id}: words not covered by chunks"

def chunk_passage(text, arm):
    """Interface: list of chunk texts for one passage."""
    if arm not in _FN: raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    return [c["text"] for c in _FN[arm]("x", text)]

def build_chunk_corpus(corpus, arm):
    """Interface. corpus: {doc_id: {doc_id, text, ...}}.
    Returns (chunks {chunk_id: {text, parent_doc_id}}, parent_of {chunk_id: doc_id}).
    Runs the structural assertions on every passage (coverage, contiguity)."""
    if arm not in _FN: raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    chunks, parent_of = {}, {}
    for doc_id in sorted(corpus):
        text = corpus[doc_id]["text"]
        cs = _FN[arm](doc_id, text)
        assert_chunks(doc_id, text, cs)
        for c in cs:
            chunks[c["chunk_id"]] = {"text": c["text"], "parent_doc_id": doc_id}
            parent_of[c["chunk_id"]] = doc_id
    return chunks, parent_of

def gold_chunk_ids(questions, chunks, parent_of):
    """Interface. qid -> list of ALL chunk ids whose parent is the question's gold passage.
    Asserts every gold passage has >=1 chunk and every question maps to >=1 gold chunk."""
    by_doc = defaultdict(list)
    for cid in sorted(chunks): by_doc[parent_of[cid]].append(cid)
    g = {}
    for q in questions:
        ids = []
        for d in q["gold_doc_ids"]:
            assert by_doc.get(d), f"{q['qid']}: gold passage {d} has no chunks"
            ids += by_doc[d]
        assert ids, f"{q['qid']}: no gold chunks"
        assert all(parent_of[i] in q["gold_doc_ids"] for i in ids)
        g[q["qid"]] = ids
    return g

def collapse_to_docs(ranked_chunk_ids):
    """First occurrence of each doc in a ranked chunk list (doc ranked at its best chunk)."""
    seen, out = set(), []
    for cid in ranked_chunk_ids:
        d = cid.split("#", 1)[0]
        if d not in seen: seen.add(d); out.append(d)
    return out

def long_passage_ids(corpus):
    """Passages that split into more than one chunk in ANY arm (for the long-passages-only table)."""
    out = set()
    for doc_id, r in corpus.items():
        if any(len(_FN[a](doc_id, r["text"])) > 1 for a in ARMS):
            out.add(doc_id)
    return out

def top_k_passages(ranked_chunk_ids, k):
    """Headline unit: rank passages by best chunk; k = passages (a passage with several chunks in the list takes ONE rank)."""
    return collapse_to_docs(ranked_chunk_ids)[:k]

def answer_survival(questions, chunks, parent_of, norm):
    """Per source: share of questions whose normalized answer string lies wholly inside
    at least one gold chunk. Chunking can split an answer; this measures how often."""
    by_doc = defaultdict(list)
    for cid, c in chunks.items(): by_doc[parent_of[cid]].append(c["text"])
    tot, ok = defaultdict(int), defaultdict(int)
    for q in questions:
        tot[q["source"]] += 1
        texts = [t for d in q["gold_doc_ids"] for t in by_doc.get(d, [])]
        ans = [norm(a) for a in q["answers"] if a.strip()]
        if any(a and a in norm(t) for t in texts for a in ans): ok[q["source"]] += 1
    return {s: {"questions": tot[s], "answer_inside_a_gold_chunk": ok[s]} for s in tot}

def write_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
