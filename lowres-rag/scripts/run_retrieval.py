"""检索主实验：稀疏 / 稠密 / 混合 / 句级重排，逐语言出指标。

所有系统共用同一份知识库与同一批题目，唯一变量是「怎么找到证据」。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from xrag.bm25 import BM25
from xrag.data import TARGET_LANGS, load_all
from xrag.encoder import Encoder, encode_cached
from xrag.metrics import mrr, ndcg_at_k, recall_at_k
from xrag.rerank import SentenceIndex
from xrag.retriever import DenseIndex, rrf_fuse

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def evaluate(rankings: dict[str, list[str]], examples: list[dict], ks=(1, 5, 10, 20)):
    rows = []
    for e in examples:
        ranked = rankings[e["ex_id"]]
        row = {"ex_id": e["ex_id"], "lang": e["lang"], "split": e["split"]}
        for k in ks:
            row["recall@%d" % k] = recall_at_k(ranked, e["gold_pid"], k)
        row["mrr@10"] = mrr(ranked[:10], e["gold_pid"])
        row["ndcg@10"] = ndcg_at_k(ranked, e["gold_pid"], 10)
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    keys = [k for k in rows[0] if k.startswith(("recall", "mrr", "ndcg"))]
    out = {k: round(100 * float(np.mean([r[k] for r in rows])), 2) for k in keys}
    out["n"] = len(rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/models/mminilm")
    ap.add_argument("--splits", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stage", default="all", choices=["zero", "all"])
    ap.add_argument("--out", default="results/retrieval.json",
                    help="结果 JSON 路径；ranking/向量等衍生文件按它的后缀自动命名")
    ap.add_argument("--force-encode", action="store_true", help="忽略向量缓存重新编码")
    args = ap.parse_args()

    out_path = (ROOT / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stem = out_path.stem                      # retrieval / retrieval_ft
    suffix = stem.replace("retrieval", "").lstrip("_")   # "" / "ft"
    tag = ("_" + suffix) if suffix else ""
    rank_path = out_path.with_name("rankings%s.jsonl" % tag)
    q_path = out_path.with_name("q_native%s.npy" % tag)

    kb, examples = load_all()
    pid2text = {p["pid"]: (p["title"] + ". " + p["text"]) if p["title"] else p["text"] for p in kb}
    pids = [p["pid"] for p in kb]
    texts = [pid2text[p] for p in pids]

    examples = [e for e in examples if e["split"] in args.splits.split(",")]
    if args.limit:
        examples = examples[:args.limit]
    print("评测样本 %d 条，知识库 %d 段" % (len(examples), len(kb)))

    t0 = time.time()
    enc = Encoder(ROOT / args.model)
    reuse = not args.force_encode
    print("编码知识库…", flush=True)
    kb_emb = encode_cached(enc, texts, "kb", extra=args.model, reuse=reuse)
    print("编码问题…", flush=True)
    q_native = encode_cached(enc, [e["question"] for e in examples], "q_native", extra=args.model, reuse=reuse)
    q_en = encode_cached(enc, [e["question_en"] for e in examples], "q_en", extra=args.model, reuse=reuse)
    print("编码耗时 %.1fs" % (time.time() - t0), flush=True)

    index = DenseIndex(kb_emb, pids)
    bm25 = BM25(texts)

    systems: dict[str, dict[str, list[str]]] = {}

    def dense_rank(Q, k=100):
        return [[pid for pid, _ in row] for row in index.search_batch(Q, k)]

    systems["bm25_cross"] = {e["ex_id"]: [pids[i] for i, _ in bm25.topk(e["question"], 100)]
                             for e in examples}
    systems["bm25_mono"] = {e["ex_id"]: [pids[i] for i, _ in bm25.topk(e["question_en"], 100)]
                            for e in examples}
    systems["dense_zero"] = {e["ex_id"]: r for e, r in zip(examples, dense_rank(q_native))}
    systems["dense_zero_en"] = {e["ex_id"]: r for e, r in zip(examples, dense_rank(q_en))}

    # 混合：跨语言 BM25 与稠密检索的 RRF 融合
    systems["hybrid_zero"] = {}
    for e in examples:
        a = [(p, 0) for p in systems["bm25_cross"][e["ex_id"]]]
        b = [(p, 0) for p in systems["dense_zero"][e["ex_id"]]]
        systems["hybrid_zero"][e["ex_id"]] = [p for p, _ in rrf_fuse([a, b], topk=100)]

    # 句级 late-interaction 重排
    print("编码句子（late interaction）…", flush=True)
    si = SentenceIndex(pids, texts)
    print("句子数 %d" % len(si))
    sent_emb = encode_cached(enc, si.sents, "sent", extra=args.model)
    si.set_embeddings(sent_emb)

    for name in ("dense_zero", "hybrid_zero"):
        reranked = {}
        alpha = 0.7          # 一阶段名次先验的权重；纯 MaxSim 会把段落级信号丢掉
        for i, e in enumerate(examples):
            base = systems[name][e["ex_id"]]
            cand = base[:50]
            ms = si.maxsim(q_native[i], cand, topn=3)
            fused = [alpha * (1.0 / (r + 1)) + (1 - alpha) * m for r, m in enumerate(ms)]
            order = np.argsort(-np.asarray(fused))
            reranked[e["ex_id"]] = [cand[j] for j in order] + base[50:]
        systems[name + "_maxsim"] = reranked

    all_rows = {}
    summary = {}
    if suffix:
        # 微调模型那一轮，把 dense/hybrid 的系统名换成 *_ft，
        # 这样 generation/llm 两个脚本能按名字区分「微调前 vs 微调后」
        ren = {"dense_zero": "dense_ft", "dense_zero_en": "dense_ft_en",
               "dense_zero_maxsim": "dense_ft_maxsim",
               "hybrid_zero": "hybrid_ft", "hybrid_zero_maxsim": "hybrid_ft_maxsim"}
        systems = {ren.get(k, k): v for k, v in systems.items()}
    for name, rk in systems.items():
        rows = evaluate(rk, examples)
        all_rows[name] = rows
        summary[name] = summarize(rows)
        per_lang = {}
        for lang in TARGET_LANGS:
            sub = [r for r in rows if r["lang"] == lang]
            if sub:
                per_lang[lang] = summarize(sub)
        summary[name]["by_lang"] = per_lang
        print("%-22s R@1 %.2f  R@10 %.2f  MRR %.2f"
              % (name, summary[name]["recall@1"], summary[name]["recall@10"], summary[name]["mrr@10"]))

    out = {"model": args.model, "kb_size": len(kb), "n_examples": len(examples),
           "summary": summary}
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    # 生成实验需要的排序结果（只留前 20）
    np.save(q_path, q_native)
    with open(rank_path, "w", encoding="utf-8") as f:
        for e in examples:
            f.write(json.dumps({"ex_id": e["ex_id"], "lang": e["lang"],
                                "question": e["question"], "question_en": e["question_en"],
                                "answers_en": e["answers_en"],
                                "systems": {n: rk[e["ex_id"]][:20] for n, rk in systems.items()}},
                               ensure_ascii=False) + "\n")
    print("写出 %s 与 %s" % (out_path.relative_to(ROOT), rank_path.name))


if __name__ == "__main__":
    main()
