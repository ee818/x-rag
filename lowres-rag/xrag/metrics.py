"""评测指标：答案匹配、检索排序、以及「幻觉」的操作化定义。

幻觉在这里不靠人工判断，而是用一条可复核的规则：生成出来的答案串
能否在检索到的证据里找到。找不到 → 无据生成（extrinsic hallucination）；
找到了但和金标不符 → 检索/接地错误，不算幻觉。
"""
from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter

ARTICLES = {"a", "an", "the"}

_NUM_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
    "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40",
    "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80",
    "ninety": "90", "hundred": "100", "thousand": "1000",
}

_PUNCT = set(string.punctuation) | {"“", "”", "‘", "’", "—", "–", "·", "、", "，", "。", "；", "："}


def normalize(text: str) -> str:
    """小写、去标点、去冠词、压缩空白，并把英文数字词换成阿拉伯数字。"""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).lower()
    s = "".join(" " if ch in _PUNCT else ch for ch in s)
    s = re.sub(r"\s+", " ", s).strip()
    toks = [t for t in s.split(" ") if t and t not in ARTICLES]
    toks = [_NUM_WORDS.get(t, t) for t in toks]
    return " ".join(toks)


def tokenize(text: str) -> list[str]:
    return [t for t in normalize(text).split(" ") if t]


def exact_match(pred: str, golds: list[str]) -> float:
    p = normalize(pred)
    return float(any(p == normalize(g) for g in golds))


def f1_score(pred: str, golds: list[str]) -> float:
    p_tok = tokenize(pred)
    best = 0.0
    for g in golds:
        g_tok = tokenize(g)
        if not p_tok or not g_tok:
            continue
        common = Counter(p_tok) & Counter(g_tok)
        same = sum(common.values())
        if same == 0:
            continue
        prec, rec = same / len(p_tok), same / len(g_tok)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def recall_at_k(ranked_pids: list[str], gold_pid: str, k: int) -> float:
    return float(gold_pid in ranked_pids[:k])


def mrr(ranked_pids: list[str], gold_pid: str) -> float:
    for i, pid in enumerate(ranked_pids, 1):
        if pid == gold_pid:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked_pids: list[str], gold_pid: str, k: int) -> float:
    import math
    for i, pid in enumerate(ranked_pids[:k], 1):
        if pid == gold_pid:
            return 1.0 / math.log2(i + 1)
    return 0.0


# ------------------------------------------------------------------ 幻觉判定

ABSTAIN_PAT = re.compile(
    r"^(unknown|i don't know|i do not know|not (?:mentioned|stated|available)|"
    r"cannot (?:be )?(?:determined|answer)|no answer|n/?a|none)\b", re.I)


def is_abstain(pred: str) -> bool:
    return bool(ABSTAIN_PAT.match(normalize(pred)))


def is_supported(pred: str, evidences: list[str]) -> bool:
    """答案是否在证据文本中「字面可寻」。

    用归一化后的子串匹配，允许答案跨越标点被切开后的差异。
    这是严格定义：改写型答案（seven → 7 除外）会被判为不支撑，
    因此它衡量的是「可核对性」而不是「语义正确性」。
    """
    p = normalize(pred)
    if not p or len(p) > 80:
        return False
    for e in evidences:
        if p and p in normalize(e):
            return True
    return False


def support_span(pred: str, evidences: list[str]) -> tuple[int, int]:
    """返回支撑该答案的证据编号与段落内起始位置，用于指认依据。"""
    p = normalize(pred)
    for i, e in enumerate(evidences):
        pos = normalize(e).find(p)
        if pos >= 0:
            return i, pos
    return -1, -1


_STOP = {"of", "the", "a", "an", "and", "in", "on", "at", "to", "for", "by",
         "was", "is", "are", "were", "be", "been", "as", "with", "from", "that"}


def is_supported_loose(pred: str, evidences: list[str], cover: float = 0.8) -> bool:
    """宽松版接地判定：答案的实词有 cover 以上出现在证据里。

    大模型会改写（"seven"→"7"、"Webuye constituency"→"Webuye"），
    严格子串匹配会把这类正确答案误判成幻觉，所以对照实验用这版。
    """
    p = [t for t in tokenize(pred) if t not in _STOP]
    if not p:
        return False
    ev = set()
    for e in evidences:
        ev.update(tokenize(e))
    hit = sum(1 for t in p if t in ev)
    return hit / len(p) >= cover



def micro_avg(rows: list[dict], key: str) -> float:
    if not rows:
        return 0.0
    return sum(r.get(key, 0.0) for r in rows) / len(rows)
