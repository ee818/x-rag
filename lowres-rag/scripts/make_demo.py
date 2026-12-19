"""组装演示包：把抽好的题目、五种证据配置的检索结果、模型作答与校验结论压成 data.json。

页面本身只读 data.json，不联网、不调用模型——演示时把整个目录拷走即可离线运行。

    PYTHONPATH=. python scripts/make_demo.py --per-lang 12
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SRC = ROOT / "docs" / "交付" / "demo_src"
OUT = ROOT / "docs" / "交付" / "系统DEMO_xrag"

LANGS = [("swa", "斯瓦希里语"), ("yor", "约鲁巴语"), ("hau", "豪萨语"), ("twi", "契维语")]
CFGS = ["llm_no_rag", "llm_rag_bm25", "llm_rag_zero", "llm_rag_ft", "llm_rag_ft_maxsim"]
# 每个配置对应 rankings 里的系统名，用来算 gold 段落的名次
RANK_OF = {"llm_rag_bm25": "bm25_cross", "llm_rag_zero": "dense_zero",
           "llm_rag_ft": "dense_ft", "llm_rag_ft_maxsim": "dense_ft_maxsim"}


def clip(text: str, n: int = 420) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= n else text[:n].rstrip() + " …"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-lang", type=int, default=12)
    args = ap.parse_args()

    kb = [json.loads(l) for l in open(ROOT / "data" / "kb.jsonl", encoding="utf-8") if l.strip()]
    pid2d = {p["pid"]: p for p in kb}
    ex = {}
    for l in open(ROOT / "data" / "examples.jsonl", encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            ex[r["ex_id"]] = r

    ranks = {}
    for name in ("rankings.jsonl", "rankings_ft.jsonl"):
        p = RES / name
        if not p.exists():
            continue
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                ranks.setdefault(r["ex_id"], {}).update(r["systems"])

    scored_p = RES / "llm_eval_scored.jsonl"
    if not scored_p.exists():
        raise SystemExit("缺少 results/llm_eval_scored.jsonl，先跑 run_llm_eval.py")
    by = {}
    for l in open(scored_p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            by.setdefault(r["ex_id"], {})[r["config"]] = r

    # 只保留五种配置齐全的题目，避免页面上某些选项卡空白
    pool = []
    for lang, _ in LANGS:
        items = [eid for eid, d in by.items()
                 if all(c in d for c in CFGS) and ex.get(eid, {}).get("lang") == lang]
        items.sort()
        random.Random(7).shuffle(items)
        pool.extend(items[:args.per_lang])
    print("抽取 %d 题（每语言 %d）" % (len(pool), args.per_lang))

    items = []
    for eid in pool:
        e = ex[eid]
        gold_pid = e.get("gold_pid")
        systems = {}
        for cfg in CFGS:
            r = by[eid][cfg]
            docs = []
            for pid in r.get("evi_pids") or []:
                p = pid2d.get(pid, {})
                docs.append({"pid": pid, "title": (p.get("title") or "（无标题）"),
                             "text": clip(p.get("text") or ""), "hit": pid == gold_pid})
            sysname = RANK_OF.get(cfg)
            rank_of_gold = None
            if sysname:
                order = (ranks.get(eid) or {}).get(sysname) or []
                if gold_pid in order:
                    rank_of_gold = order.index(gold_pid) + 1
            systems[cfg] = {"docs": docs, "pred": r.get("pred") or "",
                            "final": r.get("final") or "",
                            "verify": r.get("verify_action") or "pass",
                            "verify_reason": r.get("verify_reason") or "",
                            "rank_of_gold": rank_of_gold,
                            "em": round(float(r.get("em_pre") or 0), 3),
                            "grounded": bool(r.get("grounded_pre"))}
        items.append({"ex_id": eid, "lang": e["lang"],
                      "lang_name": dict(LANGS)[e["lang"]],
                      "split": e.get("split", "test"),
                      "question": e["question"], "question_en": e.get("question_en", ""),
                      "gold": e.get("answers_en") or [], "systems": systems})

    data = {"langs": [{"code": c, "name": n} for c, n in LANGS],
            "configs": CFGS, "items": items}
    OUT.mkdir(parents=True, exist_ok=True)
    if SRC.exists():
        for f in SRC.iterdir():
            shutil.copy2(f, OUT / f.name)
    (OUT / "data.json").write_text(json.dumps(data, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print("写出 %s（%d 题，%.1f MB）"
          % (OUT / "data.json", len(items), (OUT / "data.json").stat().st_size / 1e6))


if __name__ == "__main__":
    main()
