"""BM25 检索器（纯 Python + numpy，无外部依赖）。

分词方案：词 + 字符 4-gram 混合。
- 词项负责「同语言」匹配；
- 字符 n-gram 负责跨语言时仅存的锚点（人名、地名这类借词在两种语言里写法常常相近）。
低资源语言的问题与英文文档之间几乎没有共同词项，所以跨语言 BM25 的分数
天然接近零——这正是「单语 RAG 直接迁移会失效」的第一层证据。
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

_WORD = re.compile(r"[0-9a-zA-Z\u00c0-\u024f']+")


def tokenize_mixed(text: str) -> list[str]:
    s = (text or "").lower()
    out: list[str] = []
    for w in _WORD.findall(s):
        out.append(w)
        if len(w) >= 4:
            pad = f"#{w}#"
            for i in range(len(pad) - 3):
                out.append("c:" + pad[i:i + 4])
    return out


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        self.doc_len = [0] * self.n
        for i, d in enumerate(docs):
            toks = tokenize_mixed(d)
            self.doc_len[i] = len(toks)
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            for t, c in tf.items():
                self.postings[t][i] = c
        self.avg_len = (sum(self.doc_len) / self.n) if self.n else 1.0
        self.idf = {
            t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5))
            for t, p in self.postings.items()
        }

    def scores(self, query: str) -> list[tuple[int, float]]:
        q = tokenize_mixed(query)
        acc: dict[int, float] = defaultdict(float)
        for t in q:
            pl = self.postings.get(t)
            if not pl:
                continue
            idf = self.idf[t]
            for i, tf in pl.items():
                dl = self.doc_len[i] or 1
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avg_len)
                acc[i] += idf * tf * (self.k1 + 1) / denom
        return sorted(acc.items(), key=lambda x: -x[1])

    def topk(self, query: str, k: int = 100) -> list[tuple[int, float]]:
        return self.scores(query)[:k]
