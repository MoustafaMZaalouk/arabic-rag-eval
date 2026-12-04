"""Stage-3 cross-encoder reranker (Khaled).

Contract-shaped to mirror stage-2 encode.py:
  set_reranker(fn, name=..., model=...)   inject fn(model, pairs) -> [logit]
  score_pairs(model, pairs, cache_dir, batch_size=8) -> [float]
      pairs: [(query_text, passage_text)]; raw logits out (monotonic, so
      ranking is unaffected by any squashing; we store raw).
  rerank(candidates, scores, k) -> [(id, logit)] sorted, ties by id.

Pair-score disk cache: <cache_dir>/<model@rev8>/<sha256(q \x00 p)>.npy -
score once, reuse across arms, retrievers and reruns. Real backend: fp32
ONNX cross-encoder (lazy onnxruntime), same RAM regime as stage 2; model
registry and pins live in models3.py (Rana); this module reads it lazily
and tolerates it being absent during early testing.
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

try:
    from . import rerankers as _models
except ImportError:
    try:
        from src.stage3 import rerankers as _models
    except ImportError:
        _models = None

_RERANKER = None
_BACKEND_NAME = None
_LOADED_MODEL = None
STATS = {'scored_pairs': 0, 'cache_hits': 0, 'score_seconds': 0.0}


def set_reranker(fn, name: str = 'injected', model: str = '*') -> None:
    global _RERANKER, _BACKEND_NAME, _LOADED_MODEL
    _RERANKER, _BACKEND_NAME, _LOADED_MODEL = fn, name, model


def covers(model: str) -> bool:
    return _RERANKER is not None and _LOADED_MODEL in ('*', model)


def _rev8(model: str) -> str:
    if _models is None:
        return 'nopin'
    return (_models.RERANKERS.get(model, {}).get('revision') or 'nopin')[:8]


def run_key(model: str) -> str:
    return '%s@%s+%s' % (model, _rev8(model), _BACKEND_NAME or 'unset')


def load_real_reranker(model: str, model_dir: str, max_tokens: int = 512,
                       batch_size: int = 8) -> None:
    """fp32 ONNX cross-encoder. model_dir holds model.onnx + tokenizer.json
    downloaded at the pinned revision (rerankers.py owns the pin table)."""
    import numpy as np
    import onnxruntime
    from tokenizers import Tokenizer
    md = Path(model_dir)
    tok = Tokenizer.from_file(str(md / 'tokenizer.json'))
    tok.enable_truncation(max_length=max_tokens)
    tok.enable_padding()
    import onnxruntime as _ort
    opts = _ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = onnxruntime.InferenceSession(str(md / 'model.onnx'), sess_options=opts,
                                        providers=['CPUExecutionProvider'])

    def fn(model_, pairs):
        enc = tok.encode_batch([list(p) for p in pairs])  # pair encoding
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        inputs = {'input_ids': ids, 'attention_mask': mask}
        names = {i.name for i in sess.get_inputs()}
        if 'token_type_ids' in names:
            tt = np.array([e.type_ids for e in enc], dtype=np.int64)
            inputs['token_type_ids'] = tt
        logits = sess.run(None, inputs)[0]
        return logits.reshape(len(pairs), -1)[:, -1].astype('float64').tolist()

    def batched(model_, pairs):
        out = []
        for lo in range(0, len(pairs), batch_size):
            out.extend(fn(model_, pairs[lo:lo + batch_size]))
        return out

    set_reranker(batched, name='onnx-fp32', model=model)


def score_pairs(model: str, pairs: list, cache_dir: str, batch_size: int = 8) -> list:
    if _RERANKER is None:
        raise NotImplementedError('Khaled: no reranker set; set_reranker or load_real_reranker')
    cdir = Path(cache_dir) / ('%s@%s' % (model, _rev8(model)))
    cdir.mkdir(parents=True, exist_ok=True)
    scores: list = [None] * len(pairs)
    miss_i, miss_p = [], []
    for i, (q, p) in enumerate(pairs):
        h = hashlib.sha256(('%s\x00%s' % (q, p)).encode('utf-8')).hexdigest()
        f = cdir / ('%s.npy' % h)
        hit = False
        if f.exists():
            import numpy as np
            try:
                scores[i] = float(np.load(f))
                hit = True
                STATS['cache_hits'] += 1
            except Exception:
                # a killed process can leave a truncated .npy; re-score it
                STATS['truncated_cache_entries'] = STATS.get('truncated_cache_entries', 0) + 1
        if not hit:
            miss_i.append(i)
            miss_p.append((q, p))
    import numpy as np
    for lo in range(0, len(miss_p), batch_size):
        bp, bi = miss_p[lo:lo + batch_size], miss_i[lo:lo + batch_size]
        t0 = time.perf_counter()
        got = _RERANKER(model, bp)
        STATS['score_seconds'] += time.perf_counter() - t0
        STATS['scored_pairs'] += len(bp)
        for i, orig_i in enumerate(bi):
            h = hashlib.sha256(('%s\x00%s' % bp[i]).encode('utf-8')).hexdigest()
            # atomic write: a killed run must never leave a truncated score file
            tmp = cdir / ('%s.tmp%d' % (h, os.getpid()))
            with open(tmp, 'wb') as fh:
                np.save(fh, np.asarray(got[i], dtype=np.float32))
            os.replace(tmp, cdir / ('%s.npy' % h))
            scores[orig_i] = float(got[i])
    return scores


def rerank(candidates: list, scores: list, k: int = 10) -> list:
    """candidates: [(id, first_stage_score)]; scores parallel to candidates.
    Returns [(id, logit)] best-first, deterministic (ties by id)."""
    order = sorted(zip([c[0] for c in candidates], scores),
                   key=lambda t: (-t[1], t[0]))
    return order[:k]
