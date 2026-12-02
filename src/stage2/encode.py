"""Stage-2 encoding pipeline (Khaled).

Contract (see STAGE2_INTERFACE.md):
  set_embedder(fn)                        inject embedder fn(model, kind, texts)
  encode_texts(model, texts, cache_dir, kind) -> list[list[float]]

kind is 'query' or 'passage'; the model's prefix from models.MODELS is
prepended per its model card (e5: 'query: ' / 'passage: '; bge-m3: none).
Disk cache keyed by (model, kind, sha256 of the PREFIXED text), one .npy per
text under <cache_dir>/<model@rev8>/<kind>/. 'Encode once': re-runs, arm
switches and aborted runs never re-encode the same string.

Backends (real embedder, lazy-loaded):
  'onnx'  - fp32 ONNX weights shipped by the authors at the pinned revision
            (default; fits the 1-CPU/~1GB timebox for e5-small). Quantized
            int8 weights are NOT used for reported numbers (stage-2 decision).
  'st'    - sentence-transformers fp32, for machines with more RAM.
Tests inject tests/fake_embed.fake_embed via set_embedder (offline CI).

Reported numbers must record the backend: the run key returned by
run_key() is written into every rank-file header by run_stage2.
"""
from __future__ import annotations

import hashlib
import math
import os
import time
from pathlib import Path

try:
    from . import models as _models
except ImportError:  # standalone import in tests
    from src.stage2 import models as _models  # type: ignore

_EMBEDDER = None          # injected via set_embedder, or lazy real backend
_BACKEND_NAME = None
_LOADED_MODEL = None      # model the current embedder serves ('*' = any, e.g. tests)
STATS = {'encoded_texts': 0, 'cache_hits': 0, 'encode_seconds': 0.0}


def set_embedder(fn, name: str = 'injected', model: str = '*') -> None:
    global _EMBEDDER, _BACKEND_NAME, _LOADED_MODEL
    _EMBEDDER, _BACKEND_NAME, _LOADED_MODEL = fn, name, model


def _prefix(model: str, kind: str) -> str:
    spec = _models.MODELS.get(model, {})
    return spec.get('%s_prefix' % kind, '')


def _rev8(model: str) -> str:
    return (_models.MODELS.get(model, {}).get('revision') or 'nopin')[:8]


def covers(model: str) -> bool:
    return _EMBEDDER is not None and _LOADED_MODEL in ('*', model)


def run_key(model: str) -> str:
    return '%s@%s+%s' % (model, _rev8(model), _BACKEND_NAME or 'unset')


class _OnnxE5:
    """fp32 ONNX inference: tokenize -> session -> mean pool -> L2 norm."""
    def __init__(self, model: str, model_dir: str):
        import numpy as np  # lazy
        import onnxruntime
        from tokenizers import Tokenizer
        spec = _models.MODELS[model]
        md = Path(model_dir)
        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 1))
        self._np = np
        self.sess = onnxruntime.InferenceSession(
            str(md / 'model.onnx'), sess_options=opts, providers=['CPUExecutionProvider'])
        self.tok = Tokenizer.from_file(str(md / 'tokenizer.json'))
        self.tok.enable_truncation(max_length=spec.get('max_seq_tokens', 512))
        self.tok.enable_padding()

    def __call__(self, model: str, kind: str, texts: list) -> list:
        np = self._np
        enc = self.tok.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        inputs = {'input_ids': ids, 'attention_mask': mask}
        names = {i.name for i in self.sess.get_inputs()}
        if 'token_type_ids' in names:
            inputs['token_type_ids'] = np.zeros_like(ids)
        hidden = self.sess.run(None, inputs)[0]
        m = mask[..., None].astype(np.float64)
        pooled = (hidden * m).sum(1) / m.sum(1).clip(min=1e-9)
        return pooled.tolist()


def load_real_embedder(model: str, backend: str = 'onnx', model_dir: str | None = None,
                       batch_size: int = 8):
    """Build the real embedder for `model`. Batches inside the closure."""
    if backend == 'onnx':
        if not model_dir:
            raise ValueError('onnx backend needs model_dir with fp32 model.onnx + tokenizer.json')
        sess = _OnnxE5(model, model_dir)
        def fn(model_, kind, texts):
            out = []
            for lo in range(0, len(texts), batch_size):
                out.extend(sess(model_, kind, texts[lo:lo + batch_size]))
            return out
        set_embedder(fn, name='onnx-fp32', model=model)
    elif backend == 'st':
        spec = _models.MODELS[model]
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(spec['hf_id'], revision=spec['revision'], device='cpu')
        def fn(model_, kind, texts):
            return st.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                             normalize_embeddings=False).astype('float64').tolist()
        set_embedder(fn, name='st-fp32', model=model)
    else:
        raise ValueError('unknown backend %r' % backend)


def _l2(vecs: list) -> list:
    out = []
    for v in vecs:
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / n for x in v])
    return out


def encode_texts(model: str, texts: list, cache_dir: str, kind: str,
                 batch_size: int = 16) -> list:
    if kind not in ('query', 'passage'):
        raise ValueError("kind must be 'query' or 'passage'")
    if _EMBEDDER is None:
        raise NotImplementedError('Khaled: no embedder set; call set_embedder or load_real_embedder')
    prefix = _prefix(model, kind)
    cdir = Path(cache_dir) / ('%s@%s' % (model, _rev8(model))) / kind
    cdir.mkdir(parents=True, exist_ok=True)
    vecs: list = [None] * len(texts)
    miss_i, miss_t = [], []
    for i, t in enumerate(texts):
        h = hashlib.sha256((prefix + t).encode('utf-8')).hexdigest()
        p = cdir / ('%s.npy' % h)
        if p.exists():
            import numpy as np
            vecs[i] = np.load(p).tolist()
            STATS['cache_hits'] += 1
        else:
            miss_i.append(i); miss_t.append(prefix + t)
    import numpy as np
    for lo in range(0, len(miss_t), batch_size):          # save per batch: a
        bt, bi = miss_t[lo:lo + batch_size], miss_i[lo:lo + batch_size]  # killed run resumes
        t0 = time.perf_counter()
        enc = _l2(_EMBEDDER(model, kind, bt))
        STATS['encode_seconds'] += time.perf_counter() - t0
        STATS['encoded_texts'] += len(bt)
        for i, orig_i in enumerate(bi):
            np.save(cdir / ('%s.npy' % hashlib.sha256(bt[i].encode('utf-8')).hexdigest()),
                    np.asarray(enc[i], dtype=np.float32))
            vecs[orig_i] = enc[i]
    return vecs
