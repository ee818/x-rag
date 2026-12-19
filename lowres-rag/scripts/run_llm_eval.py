"""生成侧主实验：让真实小模型（Qwen2.5-0.5B-Instruct）在五种证据配置下作答。

为什么必须用真模型：抽取式代理没有「编造」的能力，量不出幻觉；而 0.5B 模型
在只有低资源语言问题时，会吐出该语言的伪句子——这正是要测的现象。

五个配置共用同一个提示词与同一批题目，唯一变量是「给它哪几段证据」。
每次生成立刻追加到 results/llm_eval_rows.jsonl，中断后重跑会跳过已完成的
(ex_id, config)，因此可以放心分段跑。

    PYTHONPATH=. python scripts/run_llm_eval.py --per-lang 50
    PYTHONPATH=. python scripts/run_llm_eval.py --metrics-only
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from xrag.data import load_all
from xrag.generate import char_ngrams
from xrag.encoder import Encoder, encode_cached
from xrag.metrics import (exact_match, f1_score, is_abstain, is_supported,
                          is_supported_loose)
from xrag.rerank import SentenceIndex
from xrag.verify import Verifier

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ROWS = RES / "llm_eval_rows.jsonl"

CONFIGS = [
    ("llm_no_rag", "原生 LLM（无证据）"),
    ("llm_rag_bm25", "普通 RAG：跨语言 BM25"),
    ("llm_rag_zero", "RAG：双语编码器 zero-shot"),
    ("llm_rag_ft", "RAG：对比微调编码器"),
    ("llm_rag_ft_maxsim", "RAG：微调 + 句级重排"),
]
SRC = {"llm_no_rag": None, "llm_rag_bm25": "bm25_cross", "llm_rag_zero": "dense_zero",
       "llm_rag_ft": "dense_ft", "llm_rag_ft_maxsim": "dense_ft_maxsim"}

PROMPT = (
    "Answer the question with a short answer in English, 1-5 words, no explanation. "
    "If evidence is provided, base your answer on it. "
    "If you cannot determine the answer, reply exactly: unknown.\n\n"
    "Question: {q}\n"
)
PROMPT_EVI = PROMPT + "\nEvidence:\n{ctx}"


def parse_answer(text: str) -> str:
    s = text.strip().split("\n")[0].strip()
    for pref in ("Answer:", "answer:", "A:", "- "):
        if s.startswith(pref):
            s = s[len(pref):].strip()
    return s.strip("\"'` *")[:80]


def evi_snippet(text: str, q_en: str, win: int = 3) -> str:
    """从段落里取与问题最相关的连续 win 句，作为送给模型的证据。

    为什么不整段送：整段平均 200~300 词，五条并行解码时 CPU 上的预填充开销
    是解码的几十倍，整段会让评测跑不动；而段落里真正承载答案的通常只有一两句。
    这里用问题英文译文的字符 3-gram 重叠做定位——五种证据配置受到完全相同的
    处理，因此配置之间的比较不受影响（绝对水平会被低估）。
    """
    sents = [x for x in re.split(r"(?<=[.!?])\s+", text or "") if x.strip()]
    if not sents:
        return ""
    if len(sents) <= win:
        return " ".join(sents)
    qg = char_ngrams(q_en or "", 3)
    sc = [len(qg & char_ngrams(x, 3)) for x in sents]
    best, best_val = 0, -1.0
    for i in range(len(sents) - win + 1):
        v = sum(sc[i:i + win])
        if v > best_val:
            best, best_val = i, v
    return " ".join(sents[best:best + win])


def load_rows() -> list[dict]:
    if not ROWS.exists():
        return []
    out = []
    for line in ROWS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def load_ranks(path: Path) -> dict[str, dict]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["ex_id"]] = r
    return out


def generate_stage(args):
    kb, _ = load_all(verbose=False)
    pid2text = {p["pid"]: (p["title"] + ". " + p["text"]) if p["title"] else p["text"] for p in kb}
    # 零样本那轮与微调那轮各有一批排序结果，按 ex_id 合并：微调轮的系统名带 _ft 后缀，
    # 与 zero-shot 的 dense_zero 不冲突，合并后五个配置都能取到证据。
    rank_files = [ROOT / args.ranks_zero, ROOT / args.ranks]
    merged: dict[str, dict] = {}
    for p in rank_files:
        for eid, r in load_ranks(p).items():
            merged.setdefault(eid, r)
            merged[eid]["systems"] = {**merged[eid]["systems"], **r["systems"]}
    ranks = list(merged.values())
    have = set(ranks[0]["systems"]) if ranks else set()
    lack = [s for s in SRC.values() if s and s not in have]
    if lack:
        print("警告：排序结果里缺少 %s，对应配置会退化成无证据" % lack, flush=True)

    rng = random.Random(args.seed)
    sample = []
    for lang in args.langs.split(","):
        sub = [r for r in ranks if r["lang"] == lang]
        rng.shuffle(sub)
        sample.extend(sub[:args.per_lang])
    print("抽样 %d 条（每语言 %d）" % (len(sample), args.per_lang), flush=True)

    done = {(r["ex_id"], r["config"]) for r in load_rows()}
    todo = [(r, c) for r in sample for c, _ in CONFIGS if (r["ex_id"], c) not in done]
    print("已完成 %d 条，待生成 %d 条" % (len(done), len(todo)), flush=True)
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained(str(ROOT / args.model))
    model = AutoModelForCausalLM.from_pretrained(str(ROOT / args.model), dtype=torch.float32)
    model.eval()

    # 同一道题的五种配置共用一个 batch：预填充长度相近，解码可以并行，
    # 比逐条生成快 4~5 倍（CPU 上解码是瓶颈）。
    groups: dict[str, list] = {}
    for r, cfg in todo:
        groups.setdefault(r["ex_id"], []).append((r, cfg))
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    t0 = time.time()
    n_done = 0
    with open(ROWS, "a", encoding="utf-8") as f:
        for gi, (eid, items) in enumerate(groups.items()):
            prompts, metas = [], []
            for r, cfg in items:
                src = SRC[cfg]
                pids = [] if (src is None or src not in r["systems"]) else r["systems"][src][:args.topk]
                ctx = "\n\n".join("[%d] %s" % (j + 1, evi_snippet(pid2text[p], r["question_en"]))
                                    for j, p in enumerate(pids))
                prompt = PROMPT.format(q=r["question"]) if src is None else \
                    PROMPT_EVI.format(q=r["question"], ctx=ctx)
                prompts.append(tok.apply_chat_template([{"role": "user", "content": prompt}],
                                                       add_generation_prompt=True, tokenize=False))
                metas.append((r, cfg, pids))
            enc = tok(prompts, return_tensors="pt", padding=True,
                      truncation=True, max_length=2048)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=args.max_new,
                                     do_sample=False, pad_token_id=tok.eos_token_id)
            n_in = enc["input_ids"].shape[1]
            for j, (r, cfg, pids) in enumerate(metas):
                raw = tok.decode(out[j][n_in:], skip_special_tokens=True)
                rec = {"ex_id": r["ex_id"], "lang": r["lang"], "config": cfg,
                       "question": r["question"], "question_en": r["question_en"],
                       "gold": r["answers_en"], "pred": parse_answer(raw), "raw": raw,
                       "evi_pids": pids}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_done += 1
            f.flush()
            if (gi + 1) % 4 == 0:
                el = time.time() - t0
                print("  %d/%d 题（%d 条）  已用 %.0fs  预计剩余 %.0fs"
                      % (gi + 1, len(groups), n_done, el,
                         el / (gi + 1) * (len(groups) - gi - 1)), flush=True)
    print("生成本阶段完成，%.1fs" % (time.time() - t0), flush=True)


def metrics_stage(args):
    kb, _ = load_all(verbose=False)
    pid2text = {p["pid"]: (p["title"] + ". " + p["text"]) if p["title"] else p["text"] for p in kb}
    rows = load_rows()
    if not rows:
        raise SystemExit("还没有生成结果，先跑生成阶段")

    # 校验分支需要问题向量与句索引
    enc = Encoder(ROOT / args.model_enc)
    si = SentenceIndex([p["pid"] for p in kb], [pid2text[p["pid"]] for p in kb])
    si.set_embeddings(encode_cached(enc, si.sents, "sent", extra=args.model_enc))
    ex = {}
    for r in rows:
        ex.setdefault(r["ex_id"], r)
    ids = list(ex)
    qvec = {}
    q_native = encode_cached(enc, [ex[i]["question"] for i in ids], "q_native", extra=args.model_enc)
    for i, eid in enumerate(ids):
        qvec[eid] = q_native[i]
    ver = Verifier(si, kb, tau=args.tau)

    out_rows = []
    for r in rows:
        evis = [pid2text[p] for p in r["evi_pids"]]
        pred = r["pred"]
        abst = bool(is_abstain(pred)) or not pred
        em = exact_match(pred, r["gold"])
        loose = is_supported_loose(pred, evis) if evis else False
        strict = is_supported(pred, evis) if evis else False
        chk = ver.check(pred, qvec[r["ex_id"]], r["question_en"], r["evi_pids"], evis)
        final = pred
        if chk["action"] == "revise":
            final = chk["revised"]
        elif chk["action"] == "abstain" and not chk["supported"]:
            final = ""
        out_rows.append({**r, "abstain_pre": abst, "em_pre": em,
                         "grounded_pre": loose, "strict_pre": strict,
                         "verify_action": chk["action"], "verify_reason": chk["reason"],
                         "final": final,
                         "abstain_post": bool(not final or is_abstain(final)),
                         "em_post": exact_match(final, r["gold"]) if final else 0.0,
                         "grounded_post": (is_supported_loose(final, evis) if (final and evis) else False)})

    def agg(sub):
        n = len(sub)
        if not n:
            return {}
        ans = [r for r in sub if not r["abstain_pre"]]
        ans_post = [r for r in sub if not r["abstain_post"]]
        return {
            "n": n,
            "EM": round(100 * float(np.mean([r["em_pre"] for r in sub])), 2),
            "EM_post": round(100 * float(np.mean([r["em_post"] for r in sub])), 2),
            "F1": round(100 * float(np.mean([f1_score(r["pred"], r["gold"]) for r in sub])), 2),
            "abstain": round(100 * float(np.mean([r["abstain_pre"] for r in sub])), 2),
            "abstain_post": round(100 * float(np.mean([r["abstain_post"] for r in sub])), 2),
            # 幻觉只看「它真的答了」的那些题：拒答不算幻觉，也不算正确
            "hallucinated": round(100 * float(np.mean(
                [1.0 if (not r["abstain_pre"] and not r["grounded_pre"] and not r["em_pre"]) else 0.0
                 for r in sub])), 2),
            "hallucinated_post": round(100 * float(np.mean(
                [1.0 if (not r["abstain_post"] and not r["grounded_post"] and not r["em_post"]) else 0.0
                 for r in sub])), 2),
            "grounded": round(100 * float(np.mean([r["grounded_pre"] for r in sub])), 2),
            # 有据但答错：校验常常把「无据幻觉」变成「有据错」，
            # 只报幻觉率会显得像白赚，所以这一档必须同时列出
            "misgrounded": round(100 * float(np.mean(
                [1.0 if (not r["abstain_pre"] and r["grounded_pre"] and not r["em_pre"]) else 0.0
                 for r in sub])), 2),
            "misgrounded_post": round(100 * float(np.mean(
                [1.0 if (not r["abstain_post"] and r["grounded_post"] and not r["em_post"]) else 0.0
                 for r in sub])), 2),
            "answer_rate": round(100 * len(ans) / n, 2),
            "answer_rate_post": round(100 * len(ans_post) / n, 2),
        }

    summary = {}
    for cfg, label in CONFIGS:
        sub = [r for r in out_rows if r["config"] == cfg]
        if not sub:
            continue
        summary[cfg] = {"label": label, "all": agg(sub), "by_lang": {}}
        for lang in sorted({r["lang"] for r in sub}):
            summary[cfg]["by_lang"][lang] = agg([r for r in sub if r["lang"] == lang])
        a = summary[cfg]["all"]
        print("%-20s EM %5.2f  接地 %5.1f  幻觉 %5.1f  拒答 %5.1f  作答率 %5.1f"
              % (cfg, a["EM"], a["grounded"], a["hallucinated"], a["abstain"], a["answer_rate"]))
        print("%-20s 校验后：EM %5.2f  幻觉 %5.1f  拒答 %5.1f"
              % ("", a["EM_post"], a["hallucinated_post"], a["abstain_post"]))

    out = {"model": args.model, "per_lang": args.per_lang, "topk": args.topk,
           "max_new": args.max_new, "tau": args.tau, "n_configs": len(summary),
           "summary": summary}
    (RES / "llm_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    with open(RES / "llm_eval_scored.jsonl", "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("写出 results/llm_eval.json（%d 条）" % len(out_rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/models/qwen05")
    ap.add_argument("--model-enc", default="data/models/mminilm")
    ap.add_argument("--ranks", default="results/rankings_ft.jsonl")
    ap.add_argument("--ranks-zero", default="results/rankings.jsonl")
    ap.add_argument("--per-lang", type=int, default=50)
    ap.add_argument("--langs", default="swa,yor,hau,twi")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=20)
    ap.add_argument("--tau", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--stage", default="all", choices=["gen", "metrics", "all"])
    ap.add_argument("--metrics-only", action="store_true")
    args = ap.parse_args()
    if args.metrics_only:
        args.stage = "metrics"
    if args.stage in ("gen", "all"):
        generate_stage(args)
    if args.stage in ("metrics", "all"):
        metrics_stage(args)


if __name__ == "__main__":
    main()
