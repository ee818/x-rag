"""受控的接地式生成器。

真实的大模型在 CPU 上跑不动，这里用一个「类型约束的抽取式生成器」作为可控代理：
它只在证据句里挑一个片段，绝不自由发挥——因此它不会凭空造事实，
只会「抽错」。真正的幻觉来自另一种配置：没有证据时的参数化猜测。

为了让「答案类型」这一信息可用，问题类型取自英文译文里的疑问词
（how many / when / who / where …）。这一步是一个可以被小分类器替代的先验，
报告里把它单列为假设，并做了「不给类型先验」的消融。
"""
from __future__ import annotations

import re

from .data import _norm_ws

TYPE_RULES = [
    (re.compile(r"\bhow many\b|\bhow much\b|\bnumber of\b", re.I), "number"),
    (re.compile(r"\bwhat year\b|\bin what year\b|\bwhen\b|\bwhich year\b", re.I), "date"),
    (re.compile(r"\bwho\b|\bwhom\b|\bwhose\b", re.I), "person"),
    (re.compile(r"\bwhere\b|\bwhich (?:country|city|town|region|state|province|"
                r"constituency|district|continent)\b", re.I), "place"),
    (re.compile(r"\bwhich (?:organization|company|party|team|club|university)\b", re.I), "org"),
]

CAND = re.compile(
    r"\b(?:[A-Z][A-Za-z'’\-\.]+(?:\s+(?:of|the|and|de|da|al|bin|binti)?\s*[A-Z][A-Za-z'’\-\.]+){0,4}"
    r"|\d{1,4}(?:[.,]\d+)?\s?(?:%|percent)?)\b")

STOP_START = {"The", "A", "An", "In", "On", "At", "He", "She", "It", "They", "His",
              "Her", "Their", "This", "That", "These", "Those", "After", "Before",
              "During", "Since", "However", "Also", "But", "And", "As", "For",
              "From", "With", "By", "When", "While", "Although", "Because"}


def detect_type(question_en: str) -> str:
    for pat, t in TYPE_RULES:
        if pat.search(question_en or ""):
            return t
    return "other"


def char_ngrams(s: str, n: int = 4) -> set[str]:
    s = re.sub(r"[^a-z0-9]", "", (s or "").lower())
    if len(s) <= n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def _clean(span: str) -> str:
    s = _norm_ws(span)
    s = re.sub(r"^(?:the|a|an)\s+", "", s, flags=re.I)
    s = re.sub(r"[’']s$", "", s)
    s = s.strip(" ,.;:()[]\"'")
    return s


def candidates(sent: str, want: str) -> list[str]:
    out = []
    for m in CAND.finditer(sent):
        span = _clean(m.group(0))
        if not span or len(span.split()) > 6:
            continue
        first = span.split()[0]
        if first in STOP_START:
            # 「The Battle of X」这类可以保留后半段
            parts = span.split()
            if len(parts) > 2:
                span = _clean(" ".join(parts[1:]))
            else:
                continue
        is_num = bool(re.fullmatch(r"\d{1,4}(?:[.,]\d+)?\s?(?:%|percent)?", span))
        is_year = bool(re.fullmatch(r"1[5-9]\d{2}|20\d{2}", span))
        if want == "number" and not is_num:
            continue
        if want == "date" and not (is_year or is_num):
            continue
        if want in ("person", "place", "org") and is_num:
            continue
        out.append(span)
    # 去重保序
    seen, uniq = set(), []
    for s in out:
        if s.lower() not in seen:
            seen.add(s.lower())
            uniq.append(s)
    return uniq


class ExtractiveGenerator:
    """从证据里抽答案；没有证据或抽不出时退化为「参数记忆」（即幻觉来源）。"""

    def __init__(self, kb: list[dict], sent_index, use_type: bool = True):
        self.kb = {p["pid"]: p for p in kb}
        self.sent_index = sent_index
        self.use_type = use_type
        self.titles = [(p["pid"], p["title"]) for p in kb if p.get("title")]
        self._title_grams = [(pid, char_ngrams(t)) for pid, t in self.titles]

    # ---------------------------------------------------------------- 无证据
    def answer_without_evidence(self, question: str, question_en: str) -> dict:
        qg = char_ngrams(question, 3)
        best, best_s = None, -1.0
        for pid, grams in self._title_grams:
            if not grams:
                continue
            inter = len(qg & grams)
            if inter == 0:
                continue
            score = inter / (len(grams) ** 0.5 + 1e-6)
            if score > best_s:
                best, best_s = pid, score
        if best is None:
            return {"answer": "", "pid": None, "sent": "", "score": 0.0, "mode": "abstain"}
        # 只用标题里的实体，不知道它做过什么 —— 这正是「记得名字、记错事实」
        return {"answer": _clean(self.kb[best]["title"]), "pid": best,
                "sent": "", "score": best_s, "mode": "parametric"}

    # ---------------------------------------------------------------- 有证据
    def answer(self, question: str, question_en: str, q_vec, ranked_pids: list[str],
               topk_evi: int = 5) -> dict:
        """在候选段落里找答案片段。

        早期实现只看「与问题最相似的那一句」，而且同一句内所有候选共享同一个
        句子相似度，选谁几乎等于按出现顺序取第一个——实测在有正确证据时只有
        3.5% 答对。现在改成：每段取最相似的 3 句，候选各自带先验打分，
        句相似度仍是主项，候选形状（是否缩写、词数、位置、与问题的字符重叠）
        作为小权重修正。校准过程见 scripts/tune_extractor.py。
        """
        want = detect_type(question_en) if self.use_type else "other"
        qg = char_ngrams(question, 3)
        best = {"answer": "", "pid": None, "sent": "", "score": -1.0, "mode": "abstain"}
        for rank, pid in enumerate(ranked_pids[:topk_evi]):
            for sent, sim in self.sent_index.top_sentences(q_vec, pid, k=3):
                toks = sent.split()
                for cand in candidates(sent, want):
                    cg = char_ngrams(cand, 3)
                    pos = len(sent[:sent.find(cand)].split()) if cand in sent else len(toks) // 2
                    score = (sim
                             + 0.03 * min(len(qg & cg) / (len(cg) ** 0.5 + 1e-6), 2.0)
                             + 0.04 * (len(cand.split()) >= 2)
                             - 0.06 * bool(re.fullmatch(r"[A-Z]{2,5}", cand))
                             + 0.03 * (1.0 - pos / max(1, len(toks)))
                             - 0.02 * rank)
                    if score > best["score"]:
                        best = {"answer": cand, "pid": pid, "sent": sent,
                                "score": float(score), "mode": "grounded"}
        if best["mode"] == "abstain":
            # 抽不出符合类型的片段：退回参数记忆（这是幻觉的主要来源）
            return self.answer_without_evidence(question, question_en)
        return best
