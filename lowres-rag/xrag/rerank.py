"""句级 late-interaction 重排（MaxSim）。

一阶段的段落向量是「整段的平均」，会把关键句稀释在背景描述里。
这里把段落切成句子分别编码，用问题与「最相关的两三句」的相似度重排——
这就是 ColBERT 式 late interaction 的轻量版，不需要额外训练一个重排器。
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str, min_words: int = 4) -> list[str]:
    parts = [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]
    return [s for s in parts if len(s.split()) >= min_words] or [text]


class SentenceIndex:
    def __init__(self, pids: list[str], texts: list[str]):
        self.pids = pids
        self.sents: list[str] = []
        self.owner: list[int] = []
        for i, t in enumerate(texts):
            for s in split_sentences(t):
                self.sents.append(s)
                self.owner.append(i)
        self.owner = np.asarray(self.owner, dtype=np.int32)
        self.by_pid: dict[str, list[int]] = defaultdict(list)
        for j, o in enumerate(self.owner):
            self.by_pid[pids[o]].append(j)
        self.embs: np.ndarray | None = None

    def __len__(self):
        return len(self.sents)

    def set_embeddings(self, embs: np.ndarray):
        e = np.asarray(embs, dtype=np.float32)
        e /= (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
        self.embs = e

    def maxsim(self, q_vec: np.ndarray, pids: list[str], topn: int = 2) -> list[float]:
        """每个候选段落取与问题最相似的 topn 句，求均值。"""
        q = np.asarray(q_vec, dtype=np.float32)
        q /= (np.linalg.norm(q) + 1e-9)
        out = []
        for pid in pids:
            idx = self.by_pid.get(pid)
            if not idx:
                out.append(0.0)
                continue
            sims = self.embs[idx] @ q
            k = min(topn, len(sims))
            out.append(float(np.sort(sims)[-k:].mean()))
        return out

    def best_sentence(self, q_vec: np.ndarray, pid: str) -> tuple[str, float]:
        idx = self.by_pid.get(pid) or []
        if not idx:
            return "", 0.0
        q = np.asarray(q_vec, dtype=np.float32)
        q /= (np.linalg.norm(q) + 1e-9)
        sims = self.embs[idx] @ q
        j = int(np.argmax(sims))
        return self.sents[idx[j]], float(sims[j])

    def top_sentences(self, q_vec: np.ndarray, pid: str,
                      k: int = 3) -> list[tuple[str, float]]:
        """段落内与问题最相似的 k 句。生成器需要在不止一句里找答案：
        最相似的那句常常是「介绍这个人是谁」，而答案在下一句。"""
        idx = self.by_pid.get(pid) or []
        if not idx:
            return []
        q = np.asarray(q_vec, dtype=np.float32)
        q /= (np.linalg.norm(q) + 1e-9)
        sims = self.embs[idx] @ q
        order = np.argsort(-sims)[:k]
        return [(self.sents[idx[j]], float(sims[j])) for j in order]
