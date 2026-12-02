"""Stage-3 rank fusion (Khaled). Reciprocal Rank Fusion over first-stage
rank files. Pure Python, deterministic (ties broken by id).

RRF score(id) = sum over rankings of 1 / (k_rrf + rank), rank 1-based.
k_rrf=60 is the standard constant from the original RRF paper
(Cormack, Clarke, Buettcher 2009); recorded in every output header.
"""
from __future__ import annotations


def rrf(rankings: list[list], k_rrf: int = 60, k: int = 10) -> list:
    """rankings: list of ranked [(id, score), ...] lists (first stage scores
    are ignored; only positions matter). Returns fused [(id, rrf_score)]."""
    acc: dict = {}
    for ranking in rankings:
        for rank, (doc_id, _score) in enumerate(ranking, start=1):
            acc[doc_id] = acc.get(doc_id, 0.0) + 1.0 / (k_rrf + rank)
    order = sorted(acc.items(), key=lambda kv: (-kv[1], kv[0]))
    return [(doc_id, score) for doc_id, score in order[:k]]


def fuse_many(per_q_rankings: dict, arms: list, k_rrf: int = 60, k: int = 10) -> dict:
    """per_q_rankings: {arm: {qid: [(id, score)]}}; arms: which to fuse.
    Returns {qid: fused_ranking}."""
    out = {}
    for qid in per_q_rankings[arms[0]]:
        out[qid] = rrf([per_q_rankings[a][qid] for a in arms], k_rrf=k_rrf, k=k)
    return out
