"""稠密检索与分数融合。"""
from __future__ import annotations

import numpy as np


class DenseIndex:
    def __init__(self, embs: np.ndarray, pids: list[str]):
        self.embs = np.asarray(embs, dtype=np.float32)
        self.embs /= (np.linalg.norm(self.embs, axis=1, keepdims=True) + 1e-9)
        self.pids = pids

    def search_batch(self, queries: np.ndarray, k: int = 100):
        q = np.asarray(queries, dtype=np.float32)
        q /= (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
        sims = q @ self.embs.T                       # (n_q, N)
        k = min(k, sims.shape[1])
        idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        out = []
        for i in range(sims.shape[0]):
            order = idx[i][np.argsort(-sims[i, idx[i]])]
            out.append([(self.pids[j], float(sims[i, j])) for j in order])
        return out

    def search(self, query: np.ndarray, k: int = 100):
        return self.search_batch(query[None, :], k)[0]


def rrf_fuse(runs: list[list[tuple[str, float]]], k: int = 60, topk: int = 100):
    """Reciprocal Rank Fusion：只看名次不看分数，适合两类分数尺度不一致的检索器。"""
    acc: dict[str, float] = {}
    for run in runs:
        for rank, (pid, _) in enumerate(run, 1):
            acc[pid] = acc.get(pid, 0.0) + 1.0 / (k + rank)
    return sorted(acc.items(), key=lambda x: -x[1])[:topk]
