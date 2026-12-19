"""生成侧实验：同一生成器、同一批题目，只换检索与校验。

四类结果分开统计，避免把「答错」和「编造」混为一谈：
  correct / grounded_but_wrong（有据错）/ hallucinated（无据且错）/ abstain
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from xrag.data import load_all
from xrag.encoder import Encoder, encode_cached
from xrag.generate import ExtractiveGenerator
from xrag.metrics import exact_match, f1_score, is_abstain, is_supported
from xrag.rerank import SentenceIndex
from xrag.verify import Verifier

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

SYSTEMS = [
    ("no_rag", "无检索（参数记忆）"),
    ("bm25_mono", "单语 RAG（人工翻译问题）"),
    ("bm25_cross", "跨语言 BM25"),
    ("dense_zero", "双语编码器 zero-shot"),
    ("dense_zero_maxsim", "+ 句级重排"),
    ("dense_ft", "对比微调后"),
    ("dense_ft_maxsim", "+ 句级重排"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/models/mminilm")
    ap.add_argument("--ranks", default="results/rankings.jsonl")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    kb, _ = load_all(verbose=False)
    pid2text = {p["pid"]: (p["title"] + ". " + p["text"]) if p["title"] else p["text"] for p in kb}
    rows = [json.loads(l) for l in open(ROOT / args.ranks, encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    print("样本 %d 条" % len(rows))

    enc = Encoder(ROOT / args.model)
    q_native = encode_cached(enc, [r["question"] for r in rows], "q_native", extra=args.model)
    q_en = encode_cached(enc, [r["question_en"] for r in rows], "q_en", extra=args.model)

    si = SentenceIndex([p["pid"] for p in kb], [pid2text[p["pid"]] for p in kb])
    sent_emb = encode_cached(enc, si.sents, "sent", extra=args.model)
    si.set_embeddings(sent_emb)

    gen = ExtractiveGenerator(kb, si, use_type=True)
    ver = Verifier(si, kb, tau=0.45)

    # 排序文件里缺某一路系统时必须说清楚：静默给空证据会把结果带偏
    avail = set(rows[0]["systems"])
    missing = [n for n, _ in SYSTEMS if n != "no_rag" and n not in avail]
    if missing:
        print("警告：%s 里缺少 %s，这些行会按空证据处理" % (args.ranks, missing), flush=True)

    out_rows = []
    for i, r in enumerate(rows):
        for name, label in SYSTEMS:
            evi_pids = [] if name == "no_rag" else r["systems"].get(name, [])[:args.topk]
            evidences = [pid2text[p] for p in evi_pids]
            qvec = q_en[i] if name == "bm25_mono" else q_native[i]

            if name == "no_rag":
                pred = gen.answer_without_evidence(r["question"], r["question_en"])
            else:
                pred = gen.answer(r["question"], r["question_en"], qvec, evi_pids, topk_evi=args.topk)

            # 一致性校验分支
            chk = ver.check(pred["answer"], qvec, r["question_en"], evi_pids, evidences)
            final = pred["answer"]
            if chk["action"] == "revise":
                final = chk["revised"]
            elif chk["action"] == "abstain" and not chk["supported"]:
                final = ""

            out_rows.append({
                "ex_id": r["ex_id"], "lang": r["lang"], "system": name,
                "question": r["question"], "question_en": r["question_en"],
                "gold": r["answers_en"], "pred": pred["answer"], "final": final,
                "mode": pred["mode"], "verify_action": chk["action"],
                "verify_reason": chk["reason"],
                "evi_pids": evi_pids, "evi_sent": pred.get("sent", ""),
            })

    # ---------- 指标
    def agg(sub: list[dict]) -> dict:
        n = len(sub)
        em = 100 * np.mean([exact_match(r["final"], r["gold"]) for r in sub])
        f1 = 100 * np.mean([f1_score(r["final"], r["gold"]) for r in sub])
        ab = 100 * np.mean([1.0 if (not r["final"] or is_abstain(r["final"])) else 0.0 for r in sub])
        gr = 100 * np.mean([1.0 if r["final"] and is_supported(r["final"], [pid2text[p] for p in r["evi_pids"]]) else 0.0
                            for r in sub])
        hal = 100 * np.mean([1.0 if (r["final"] and not exact_match(r["final"], r["gold"])
                                     and not is_supported(r["final"], [pid2text[p] for p in r["evi_pids"]])) else 0.0
                             for r in sub])
        mis = 100 * np.mean([1.0 if (r["final"] and not exact_match(r["final"], r["gold"])
                                    and is_supported(r["final"], [pid2text[p] for p in r["evi_pids"]])) else 0.0
                             for r in sub])
        return {"n": n, "EM": round(float(em), 2), "F1": round(float(f1), 2),
                "grounded": round(float(gr), 2), "hallucinated": round(float(hal), 2),
                "misgrounded": round(float(mis), 2), "abstain": round(float(ab), 2)}

    summary = {}
    for name, label in SYSTEMS:
        sub = [r for r in out_rows if r["system"] == name]
        summary[name] = {"label": label, "all": agg(sub), "by_lang": {}}
        for lang in sorted({r["lang"] for r in sub}):
            summary[name]["by_lang"][lang] = agg([r for r in sub if r["lang"] == lang])
        a = summary[name]["all"]
        print("%-20s EM %.2f F1 %.2f  接地 %.2f  幻觉 %.2f  有据错 %.2f  拒答 %.2f"
              % (name, a["EM"], a["F1"], a["grounded"], a["hallucinated"], a["misgrounded"], a["abstain"]))

    # 校验前后的对比（同一检索结果，只多一步校验）
    pre = {}
    for name, _ in SYSTEMS:
        sub = [r for r in out_rows if r["system"] == name]
        pre[name] = {
            "EM": round(100 * float(np.mean([exact_match(r["pred"], r["gold"]) for r in sub])), 2),
            "hallucinated": round(100 * float(np.mean([
                1.0 if (r["pred"] and not exact_match(r["pred"], r["gold"])
                        and not is_supported(r["pred"], [pid2text[p] for p in r["evi_pids"]])) else 0.0
                for r in sub])), 2),
        }

    out = {"model": args.model, "topk": args.topk, "n": len(rows),
           "summary": summary, "pre_verify": pre}
    (RES / "generation.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(RES / "gen_rows.jsonl", "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("写出 results/generation.json")


if __name__ == "__main__":
    main()
