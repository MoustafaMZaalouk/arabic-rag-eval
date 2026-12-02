"""Deterministic fake embedder for the offline stage-2 CI smoke test.

Same interface as the real encoding pipeline (model, kind, texts) ->
L2-normalized float vectors. Vectors derive from sha256(model|kind|text) so
runs are reproducible and need no network, no model files, no numpy.

Similarity structure is intentional: texts that share more tokens get
similar vectors (hashed bag-of-words with per-token sign), so the fake dense
retriever returns sensible rankings on the fixture.
"""

import hashlib
import math
import re

DIM = 32
_TOK = re.compile(r'\w+', re.UNICODE)


def _token_hashes(text: str) -> list:
    return [hashlib.sha256(t.encode('utf-8')).digest() for t in _TOK.findall(text.lower())]


def fake_embed(model: str, kind: str, texts: list) -> list:
    out = []
    salt = hashlib.sha256(('%s|%s' % (model, kind)).encode('utf-8')).digest()
    for text in texts:
        vec = [0.0] * DIM
        for digest in _token_hashes(text):
            mixed = bytes(a ^ b for a, b in zip(digest, salt))
            for i in range(DIM):
                byte = mixed[i % len(mixed)]
                vec[i] += (1.0 if byte & 1 else -1.0) * (byte / 255.0 + 0.5)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        out.append([v / norm for v in vec])
    return out
