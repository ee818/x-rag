"""AfriQA 数据加载与知识库构建。

AfriQA 的设定：问题用非洲低资源语言提出，证据段落来自英文维基百科。
这正是本报告要研究的「跨语言检索」场景——问题与文档不在同一语言里。
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "afriqa-main"
DATA = ROOT / "data"

# 评测的四种低资源语言。四者都不在主流大模型的高资源语种里，
# 且分属东非（斯瓦希里）、西非（约鲁巴、豪萨）、加纳（契维）三个语区。
TARGET_LANGS = {
    "swa": "斯瓦希里语",
    "yor": "约鲁巴语",
    "hau": "豪萨语",
    "twi": "契维语",
}

# 只用来给知识库添噪声，不参与评测的语言
NOISE_LANGS = ["bem", "fon", "ibo", "kin", "wol", "zul"]

LANG_ZH = {
    "swa": "斯瓦希里语", "yor": "约鲁巴语", "hau": "豪萨语", "twi": "契维语",
    "bem": "本巴语", "fon": "丰语", "ibo": "伊博语", "kin": "基尼亚卢旺达语",
    "wol": "沃洛夫语", "zul": "祖鲁语",
}


def _read_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _parse_list(value) -> list[str]:
    """answers 字段是 Python repr 字符串（"['Webuye']"），需要 literal_eval。"""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]
    s = str(value).strip()
    if not s:
        return []
    try:
        v = ast.literal_eval(s)
        if isinstance(v, (list, tuple)):
            return [str(x) for x in v if str(x).strip()]
        return [str(v)]
    except (ValueError, SyntaxError):
        return [s]


def _norm_ws(text) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def _pid_of(text: str) -> str:
    return "p" + hashlib.md5(_norm_ws(text).encode("utf-8")).hexdigest()[:12]


def load_queries(lang: str, split: str) -> list[dict]:
    p = RAW / "data" / "queries" / lang / f"queries.afriqa.{lang}.en.{split}.json"
    return _read_jsonl(p) if p.exists() else []


def load_gold(lang: str, split: str) -> list[dict]:
    p = RAW / "data" / "gold_passages" / lang / f"gold_span_passages.afriqa.{lang}.en.{split}.json"
    return _read_jsonl(p) if p.exists() else []


def build_kb(langs: list[str], noise_langs: list[str], noise_split: str = "test"):
    """把各语言的黄金段落汇总、去重，构成一个小规模英文知识库。

    同一个实体常被多种语言问及，段落完全重复，按正文哈希去重后共享 pid。
    """
    seen: dict[str, dict] = {}
    for lang in langs:
        for split in ("train", "dev", "test"):
            for g in load_gold(lang, split):
                text = _norm_ws(g.get("context", ""))
                if len(text.split()) < 8:
                    continue
                pid = _pid_of(text)
                if pid in seen:
                    seen[pid]["sources"].append(f"{lang}/{split}")
                    continue
                seen[pid] = {
                    "pid": pid,
                    "title": _norm_ws(g.get("title", "")),
                    "text": text,
                    "src_lang": lang,
                    "sources": [f"{lang}/{split}"],
                    "is_target": 1,
                }
    for lang in noise_langs:
        for g in load_gold(lang, noise_split):
            text = _norm_ws(g.get("context", ""))
            if len(text.split()) < 8:
                continue
            pid = _pid_of(text)
            if pid in seen:
                continue
            seen[pid] = {
                "pid": pid,
                "title": _norm_ws(g.get("title", "")),
                "text": text,
                "src_lang": lang,
                "sources": [f"{lang}/{noise_split}"],
                "is_target": 0,
            }
    return list(seen.values())


def build_examples(langs: list[str], kb_by_text: dict[str, str]):
    """把 query 与 gold passage 对齐，产出评测样本。"""
    rows = []
    for lang in langs:
        for split in ("train", "dev", "test"):
            gold = {str(g["id"]): g for g in load_gold(lang, split)}
            for q in load_queries(lang, split):
                qid = str(q["id"])
                g = gold.get(qid)
                ans_native = _parse_list(q.get("answers"))
                ans_en = _parse_list(q.get("translated_answer"))
                if not ans_en and g is not None:
                    ap = g.get("answer_pivot") or {}
                    ans_en = [str(t) for t in (ap.get("text") or [])]
                if not ans_en:
                    continue
                pid = None
                if g is not None:
                    pid = kb_by_text.get(_pid_of(_norm_ws(g.get("context", ""))))
                rows.append({
                    "ex_id": f"{lang}-{split}-{qid}",
                    "lang": lang,
                    "split": split,
                    "qid": qid,
                    "question": _norm_ws(q.get("question", "")),
                    "question_en": _norm_ws(q.get("translated_question", "")),
                    "answers": ans_native,
                    "answers_en": ans_en,
                    "gold_pid": pid,
                })
    return rows


def load_all(verbose: bool = True):
    """返回 kb / examples / 统计信息。"""
    kb = build_kb(list(TARGET_LANGS), NOISE_LANGS)
    by_text = {p["pid"]: p["pid"] for p in kb}
    ex = build_examples(list(TARGET_LANGS), by_text)
    # 有 gold 段落的样本才能算检索指标
    ex = [e for e in ex if e["gold_pid"]]
    if verbose:
        n_by = {}
        for e in ex:
            n_by[(e["lang"], e["split"])] = n_by.get((e["lang"], e["split"]), 0) + 1
        print("知识库：%d 段（目标语言 %d 段，噪声语言 %d 段）"
              % (len(kb), sum(p["is_target"] for p in kb), sum(1 - p["is_target"] for p in kb)))
        for k in sorted(n_by):
            print("  %s/%-5s %d" % (k[0], k[1], n_by[k]))
    return kb, ex


def dump_jsonl(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    kb, ex = load_all()
    dump_jsonl(kb, DATA / "kb.jsonl")
    dump_jsonl(ex, DATA / "examples.jsonl")
    print("已写出 data/kb.jsonl 与 data/examples.jsonl")
