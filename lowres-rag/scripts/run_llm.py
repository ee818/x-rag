"""小规模真实 LLM 对照：Qwen2.5-0.5B-Instruct 在 CPU 上生成。

存在的意义是给「抽取式代理」一个外部参照：一个真正的大模型在低资源语言上
即使拿到正确证据，也未必能答对——这提示瓶颈不完全在检索。
规模只有 40 题/语言，所以只用来定性，不进入主表。
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from xrag.data import LANG_ZH, load_all
from xrag.metrics import exact_match, f1_score, is_supported_loose

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
torch.set_num_threads(16)

PROMPT_RAG = (
    "You answer questions using the evidence below. "
    "Reply with a short answer of 1-5 words, no explanation. "
    "If the evidence does not contain the answer, reply exactly: unknown.\n\n"
    "Question ({lang}): {q}\n\nEvidence:\n{ctx}"
)
PROMPT_FREE = (
    "You answer questions about the world. Reply with a short answer of 1-5 words, "
    "no explanation. If you do not know, reply exactly: unknown.\n\n"
    "Question ({lang}): {q}"
)


def parse_answer(text: str) -> str:
    s = text.strip().split("\n")[0].strip()
    for pref in ("Answer:", "answer:", "A:", "- "):
        if s.startswith(pref):
            s = s[len(pref):].strip()
    s = s.strip("\"'` *")
    return s[:80]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/models/qwen05")
    ap.add_argument("--per-lang", type=int, default=40)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--langs", default="hau,swa,twi,yor")
    ap.add_argument("--ranks", default="results/rankings_ft.jsonl")
    ap.add_argument("--system", default="dense_ft", help="取哪一路检索的证据")
    args = ap.parse_args()

    kb, _ = load_all(verbose=False)
    pid2text = {p["pid"]: (p["title"] + ". " + p["text"]) if p["title"] else p["text"] for p in kb}
    rows = [json.loads(l) for l in open(ROOT / args.ranks, encoding="utf-8") if l.strip()]
    missing = [r["ex_id"] for r in rows if args.system not in r["systems"]]
    if missing:
        raise SystemExit("排序文件里没有系统 %s（现有：%s）"
                         % (args.system, sorted(rows[0]["systems"])))

    rng = random.Random(2026)
    sample = []
    for lang in args.langs.split(","):
        sub = [r for r in rows if r["lang"] == lang]
        rng.shuffle(sub)
        sample.extend(sub[:args.per_lang])
    print("抽样 %d 条" % len(sample))

    tok = AutoTokenizer.from_pretrained(ROOT / args.model)
    model = AutoModelForCausalLM.from_pretrained(ROOT / args.model, dtype=torch.float32)
    model.eval()

    def generate(prompt: str) -> str:
        msgs = [{"role": "user", "content": prompt}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=args.max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return parse_answer(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))

    out_rows = []
    t0 = time.time()
    for i, r in enumerate(sample):
        lang_zh = LANG_ZH.get(r["lang"], r["lang"])
        pids = r["systems"][args.system][:args.topk]
        ctx = "\n\n".join("[%d] %s" % (j + 1, pid2text[p]) for j, p in enumerate(pids))
        configs = {
            "llm_no_rag": PROMPT_FREE.format(lang=lang_zh, q=r["question"]),
            "llm_rag": PROMPT_RAG.format(lang=lang_zh, q=r["question"], ctx=ctx),
        }
        for name, prompt in configs.items():
            pred = generate(prompt)
            out_rows.append({
                "ex_id": r["ex_id"], "lang": r["lang"], "system": name,
                "gold": r["answers_en"], "pred": pred,
                "grounded": bool(is_supported_loose(pred, [pid2text[p] for p in pids])),
            })
        if (i + 1) % 10 == 0:
            print("  %d/%d  %.1fs" % (i + 1, len(sample), time.time() - t0), flush=True)

    summary = {}
    for name in ("llm_no_rag", "llm_rag"):
        sub = [r for r in out_rows if r["system"] == name]
        em = 100 * np.mean([exact_match(r["pred"], r["gold"]) for r in sub])
        f1 = 100 * np.mean([f1_score(r["pred"], r["gold"]) for r in sub])
        hal = 100 * np.mean([1.0 if (not exact_match(r["pred"], r["gold"]) and not r["grounded"]) else 0.0 for r in sub])
        unknown = 100 * np.mean([1.0 if r["pred"].lower().startswith("unknown") else 0.0 for r in sub])
        summary[name] = {"n": len(sub), "EM": round(float(em), 2), "F1": round(float(f1), 2),
                         "hallucinated": round(float(hal), 2), "unknown": round(float(unknown), 2),
                         "by_lang": {}}
        for lang in args.langs.split(","):
            s2 = [r for r in sub if r["lang"] == lang]
            summary[name]["by_lang"][lang] = {
                "EM": round(100 * float(np.mean([exact_match(r["pred"], r["gold"]) for r in s2])), 2),
                "hallucinated": round(100 * float(np.mean([
                    1.0 if (not exact_match(r["pred"], r["gold"]) and not r["grounded"]) else 0.0
                    for r in s2])), 2),
            }
        print("%-12s EM %.2f F1 %.2f 幻觉 %.2f 拒答 %.2f" % (name, summary[name]["EM"], summary[name]["F1"],
                                                          summary[name]["hallucinated"], summary[name]["unknown"]))

    out = {"model": args.model, "per_lang": args.per_lang, "topk": args.topk,
           "summary": summary, "elapsed_s": round(time.time() - t0, 1)}
    (RES / "llm.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(RES / "llm_rows.jsonl", "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("写出 results/llm.json")


if __name__ == "__main__":
    main()
