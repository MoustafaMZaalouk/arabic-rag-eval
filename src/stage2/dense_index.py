"""Stage-2 exact dense index (Khaled).

class DenseIndex:
  build(ids, vectors) -> None
  search(query_vector, k) -> list[tuple[str, float]]

Exact brute-force cosine (no ANN). float64 internally so results match a
pure-python reference to <1e-9. Ties broken by id (deterministic).

collapse_to_parents() implements the stage-2 headline rule for chunk arms:
rank each PASSAGE by its best chunk; a passage with 3 chunks in the top 10
occupies exactly 1 rank. Chunk-level lists stay available for the labeled
secondary table via DenseIndex.search directly.
"""
from __future__ import annotations


class DenseIndex:
    def __init__(self):
        self.ids: list = []
        self.mat = None  # (N, D) float64, L2-normalized rows

    def build(self, ids: list, vectors: list) -> None:
        import numpy as np
        if len(ids) != len(vectors):
            raise ValueError('ids/vectors length mismatch')
        mat = np.asarray(vectors, dtype=np.float64)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        self.mat = mat / norms
        self.ids = list(ids)

    def search(self, query_vector: list, k: int) -> list:
        import numpy as np
        if self.mat is None or not self.ids:
            return []
        q = np.asarray(query_vector, dtype=np.float64)
        n = np.linalg.norm(q) or 1.0
        scores = (self.mat @ (q / n)).tolist()
        order = sorted(range(len(self.ids)), key=lambda i: (-scores[i], self.ids[i]))
        return [(self.ids[i], float(scores[i])) for i in order[:k]]


def collapse_to_parents(ranked: list, parent_of: dict, k: int) -> list:
    """Chunk-level ranked [(chunk_id, score)] -> passage-level [(doc_id, score)],
    each passage at its best chunk's position. Deterministic."""
    seen = set()
    out = []
    for cid, score in ranked:
        pid = parent_of.get(cid, cid)
        if pid in seen:
            continue
        seen.add(pid)
        out.append((pid, score))
        if len(out) >= k:
            break
    return out
