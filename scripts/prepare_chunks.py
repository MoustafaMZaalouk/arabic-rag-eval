#!/usr/bin/env python3
"""Chunk statistics and gold-chunk check for the three stage-2 arms.
  python scripts/prepare_chunks.py [--built data/built] [--results results] [--tokenizer tokenizer.json]
Reads corpus.jsonl and questions.jsonl, builds every arm through src.stage2.chunking (which
asserts coverage and gold mapping), and writes results/chunking_stats.json (aggregate counts only).
--tokenizer: the pinned e5 tokenizer.json (sha256 in src/stage2/models.py notes); optional,
needs the `tokenizers` package; without it token statistics are skipped."""
import argparse, collections, json, re, statistics as st, sys, unicodedata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.stage2 import chunking as C

_DIAC = re.compile("[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
def norm(s): return " ".join(_DIAC.sub("", unicodedata.normalize("NFKC", s)).split()).lower()

ap = argparse.ArgumentParser(); ap.add_argument("--built", default="data/built")
ap.add_argument("--results", default="results"); ap.add_argument("--tokenizer")
a = ap.parse_args(); b = Path(a.built)
corpus = {}
for l in open(b / "corpus.jsonl", encoding="utf-8"):
    r = json.loads(l); corpus[r["doc_id"]] = r
qs = [json.loads(l) for l in open(b / "questions.jsonl", encoding="utf-8")]
tok = None
if a.tokenizer:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer); tok.no_truncation()
long_ids = C.long_passage_ids(corpus)
long_qs = [q for q in qs if any(d in long_ids for d in q["gold_doc_ids"])]
stats = {"passages": len(corpus), "questions": len(qs), "arms": {},
         "long_passages": {"definition": "passages that split into more than one chunk in any arm",
                           "count": len(long_ids), "share_of_passages": round(len(long_ids) / len(corpus), 4),
                           "identical_across_arms_share": round(1 - len(long_ids) / len(corpus), 4),
                           "questions_with_long_gold": len(long_qs),
                           "questions_with_long_gold_by_source": dict(collections.Counter(q["source"] for q in long_qs))}}
for arm in C.ARMS:
    chunks, parent_of = C.build_chunk_corpus(corpus, arm)
    g = C.gold_chunk_ids(qs, chunks, parent_of)
    words = [len(c["text"].split()) for c in chunks.values()]
    s = {"chunks": len(chunks), "words_median": st.median(words), "words_max": max(words),
         "gold_chunks_per_question_max": max(len(v) for v in g.values()),
         "answer_survival": C.answer_survival(qs, chunks, parent_of, norm)}
    if tok:
        n = [len(e.ids) for e in tok.encode_batch(["passage: " + c["text"] for c in chunks.values()])]
        s.update(tokens_median=st.median(n), tokens_max=max(n), chunks_over_512_tokens=sum(x > 512 for x in n))
    stats["arms"][arm] = s
Path(a.results).mkdir(exist_ok=True)
(Path(a.results) / "chunking_stats.json").write_text(json.dumps(stats, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
print(json.dumps(stats, ensure_ascii=False)[:600])
