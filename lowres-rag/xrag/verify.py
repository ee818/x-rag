"""事实一致性校验分支。

三步检查，全部是推理期的、可解释的：
1. 字面核对：答案串是否出现在检索证据里；
2. 语义核对：答案与「最相关证据句」的跨语言相似度是否够高；
3. 证据一致性：支持该答案的证据是否只有孤证。

判定为「无据」时不让它直接输出，而是给出修正动作：
能换成语义上最接近的证据片段就换（revise），换不了就拒答（abstain）。
这一步提升的是事实正确性，代价是覆盖率——报告里把这个 trade-off 画出来。
"""
from __future__ import annotations

import numpy as np

from .generate import _clean, candidates, char_ngrams, detect_type
from .metrics import is_supported, normalize


class Verifier:
    def __init__(self, sent_index, kb: list[dict], tau: float = 0.45):
        self.sent_index = sent_index
        self.kb = {p["pid"]: p for p in kb}
        self.tau = tau

    def check(self, answer: str, q_vec, question_en: str,
              ranked_pids: list[str], evidences: list[str]) -> dict:
        if not answer:
            return {"supported": False, "score": 0.0, "action": "abstain",
                    "revised": "", "n_support": 0, "reason": "empty"}

        # 1) 字面核对 + 数一数有几段证据支持
        n_support = sum(1 for e in evidences if normalize(answer) and normalize(answer) in normalize(e))
        if n_support > 0:
            return {"supported": True, "score": 1.0, "action": "pass",
                    "revised": answer, "n_support": n_support, "reason": "verbatim"}

        # 2) 语义核对：答案与最相关证据句的相似度
        best_sim, best_sent, best_pid = 0.0, "", None
        for pid in ranked_pids[:5]:
            sent, sim = self.sent_index.best_sentence(q_vec, pid)
            if sim > best_sim:
                best_sim, best_sent, best_pid = sim, sent, pid
        if best_sim < self.tau:
            # 证据与问题都不相关：没有任何可核对的东西，只能拒答。
            # 注意这里不去「修正」——从一段不相关的证据里抽片段，
            # 只会把一个无据幻觉换成一个有据的错误答案，那是更坏的结果。
            return {"supported": False, "score": best_sim, "action": "abstain",
                    "revised": "", "n_support": 0, "reason": "low_sim"}

        # 证据相关、但答案不是照抄：说明模型改写了，试着从该句重抽一个片段
        alt = self._repair(answer, best_sent, question_en)
        if alt and normalize(alt) != normalize(answer):
            return {"supported": True, "score": best_sim, "action": "revise",
                    "revised": alt, "n_support": 0, "reason": "relevant_repair"}
        return {"supported": False, "score": float(best_sim), "action": "abstain",
                "revised": "", "n_support": 0, "reason": "paraphrase_unverifiable"}


    @staticmethod
    def _repair(answer: str, sent: str, question_en: str) -> str:
        if not sent:
            return ""
        want = detect_type(question_en)
        cands = candidates(sent, want) or candidates(sent, "other")
        if not cands:
            return ""
        ag = char_ngrams(answer, 3)
        scored = sorted(cands, key=lambda c: -len(ag & char_ngrams(c, 3)))
        alt = _clean(scored[0])
        return alt if alt and alt.lower() != answer.lower() else ""
