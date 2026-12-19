"""抽取器候选打分的校准实验。

背景：最初的实现只在「与问题最相似的那一句」里取候选，且同一句内所有候选
共享同一个句子相似度，选谁几乎等于按出现顺序取第一个。实测在给定 gold
段落的条件下只有 3.5% 答对——瓶颈不在检索，在候选选择。

这里把「候选选择」单独拿出来量：固定 gold 段落，看不同打分规则能把
条件准确率推到多少。所有规则只在训练 split（豪萨/约鲁巴/契维）上校准，
测试集不参与调参。

    PYTHONPATH=. python scripts/tune_extractor.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from xrag.data import DATA, load_all
from xrag.generate import CAND, STOP_START, _clean, char_ngrams, detect_type
from xrag.metrics import normalize

ROOT = Path(__file__).resolve().parents[1]
TYPE_ID = {"number": 0, "date": 1, "person": 2, "place": 3, "org": 4, "other": 5}


def split_sents(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def ent_grams(q: str) -> set[str]:
    """问题里的大写词串 → 字符 3-gram，用来判断候选是不是「问题已经提到的实体」。"""
    g = set()
    for m in re.finditer(r"\b[A-Z][A-Za-z'’\-\.]{1,}(?:\s+[A-Z][A-Za-z'’\-\.]{1,})*", q or ""):
        g |= char_ngrams(m.group(0), 3)
    return g


def cands_with_feats(sent: str, question: str, question_en: str, want: str) -> list[dict]:
    toks = sent.split()
    qg = char_ngrams(question, 3)
    qe = ent_grams(question_en)
    qn = normalize(question_en)
    out, seen = [], set()
    for m in CAND.finditer(sent):
        span = _clean(m.group(0))
        if not span or len(span.split()) > 6:
            continue
        if span.split()[0] in STOP_START:
            parts = span.split()
            if len(parts) > 2:
                span = _clean(" ".join(parts[1:]))
            else:
                continue
        key = normalize(span)
        if not key or key in seen:
            continue
        seen.add(key)
        is_num = bool(re.fullmatch(r"\d{1,4}(?:[.,]\d+)?\s?(?:%|percent)?", span))
        is_year = bool(re.fullmatch(r"1[5-9]\d{2}|20\d{2}", span))
        if want == "number" and not is_num:
            continue
        if want == "date" and not (is_year or is_num):
            continue
        if want in ("person", "place", "org") and is_num:
            continue
        cg = char_ngrams(span, 3)
        pos = len(sent[:m.start()].split())
        out.append({
            "span": span,
            "key": key,
            "words": len(span.split()),
            "acronym": bool(re.fullmatch(r"[A-Z]{2,5}", span)),
            "num": is_num, "year": is_year,
            "ov_q": len(qg & cg) / (len(cg) ** 0.5 + 1e-6),
            "ov_ent": len(qe & cg) / (len(cg) ** 0.5 + 1e-6),
            "in_q": key in qn,
            "pos": pos / max(1, len(toks)),
            "start": pos <= 1,
            "type": TYPE_ID.get(want, 5),
        })
    return out


def score(c: dict, rule: str) -> float:
    if rule == "first":
        return -c["pos"]
    if rule == "longest":
        return c["words"] - 0.001 * c["pos"]
    if rule == "ov":
        return c["ov_q"] - 0.001 * c["pos"]
    if rule == "v1":
        return (1.2 * (1 - c["in_q"]) + 0.5 * (not c["acronym"]) + 0.4 * min(c["ov_q"], 2.0)
                + 0.5 * (c["words"] >= 2) + 0.3 * (1 - c["pos"]) - 0.8 * c["acronym"])
    if rule == "v2":
        # 在 v1 上压低「问题里已经出现过的实体」、奖励与问题实体共现
        return (1.0 * (1 - c["in_q"]) + 0.6 * (not c["acronym"]) + 0.5 * min(c["ov_q"], 2.0)
                + 0.6 * (c["words"] >= 2) + 0.4 * (1 - c["pos"]) - 1.0 * c["acronym"]
                + 0.4 * min(c["ov_ent"], 1.0))
    if rule == "v3":
        return (1.0 * (1 - c["in_q"]) + 0.8 * (not c["acronym"]) + 0.6 * min(c["ov_q"], 1.5)
                + 0.7 * (c["words"] >= 2) + 0.5 * (1 - c["pos"]) - 1.2 * c["acronym"]
                - 0.5 * c["start"])
    raise KeyError(rule)


RULES = ["first", "longest", "ov", "v1", "v2", "v3"]


def main():
    kb, _ = load_all(verbose=False)
    pid2text = {p["pid"]: (p["title"] + ". " + p["text"]) if p["title"] else p["text"] for p in kb}
    rows = [json.loads(l) for l in open(DATA / "examples.jsonl", encoding="utf-8") if l.strip()]
    train = [r for r in rows if r["split"] == "train"]

    stat = {r: 0 for r in RULES}
    n = 0
    any_c = 0
    per_type = {}
    for r in train:
        text = pid2text.get(r["gold_pid"])
        if not text:
            continue
        want = detect_type(r["question_en"])
        gold = normalize(r["answers_en"][0])
        sents = split_sents(text)
        hit = [s for s in sents if gold and gold in normalize(s)]
        if not hit:
            continue
        best = None
        for s in hit:
            cs = cands_with_feats(s, r["question"], r["question_en"], want)
            if best is None or len(cs) > len(best):
                best = cs
        if not best:
            best = cands_with_feats(hit[0], r["question"], r["question_en"], "other")
        if not best:
            continue
        n += 1
        if any(c["key"] == gold for c in best):
            any_c += 1
        for rule in RULES:
            pick = max(best, key=lambda c: score(c, rule))
            if pick["key"] == gold:
                stat[rule] += 1
                per_type.setdefault(want, {}).setdefault(rule, 0)
                per_type[want][rule] += 1

    print("答案句存在且能抽出候选的样本：%d" % n)
    print("gold 出现在候选集合里的比例：%d/%d = %.1f%%" % (any_c, n, 100 * any_c / max(1, n)))
    print()
    print("%-10s %-14s %s" % ("规则", "条件准确率", "说明"))
    desc = {"first": "取出现位置最靠前", "longest": "取词数最多", "ov": "取与问题字符重叠最大",
            "v1": "类型+非缩写+重叠+位置", "v2": "v1 + 排除问题已有实体 + 与问题实体共现",
            "v3": "v2 + 排除句首误切"}
    for rule in RULES:
        print("%-10s %5.1f%%  (%d)   %s" % (rule, 100 * stat[rule] / max(1, n), stat[rule], desc[rule]))
    print()
    for t in ("person", "place", "org", "number", "date", "other"):
        if t in per_type:
            cnt = sum(1 for r in train if detect_type(r["question_en"]) == t)
            print("  %-8s 样本 %3d  v3 %.1f%%" % (t, cnt, 100 * per_type[t].get("v3", 0) / max(1, n)))


if __name__ == "__main__":
    main()
