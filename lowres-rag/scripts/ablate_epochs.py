"""训练轮数消融：每个 epoch 的检查点各评一次检索。

动机：微调把跨语言召回从 18.72 推到 29.85，但英文提问的召回从 62.03 掉到
51.50——像是过训。这里把每个 epoch 的中间检查点都评一遍，看
「跨语言增益」与「单语遗忘」这两条曲线在哪里交叉。

只评一阶段的段落检索（不评句级重排），因此不需要句向量，单个检查点约 2 分钟。

    PYTHONPATH=. python scripts/ablate_epochs.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from xrag.data import TARGET_LANGS, load_all
from xrag.encoder import Encoder, encode_cached
from xrag.metrics import mrr, ndcg_at_k, recall_at_k
from xrag.retriever import DenseIndex

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CK = ROOT / "data" / "ckpt"


def evaluate(index: DenseIndex, pids: list[str], Q: np.ndarray,
             examples: list[dict], ks=(1, 5, 10)) -> dict:
    rows = []
    for e, q in zip(examples, Q):
        ranked = [pid for pid, _ in index.search(q, 20)]
        row = {"lang": e["lang"]}
        for k in ks:
            row["r%d" % k] = recall_at_k(ranked, e["gold_pid"], k)
        row["mrr"] = mrr(ranked[:10], e["gold_pid"])
        rows.append(row)
    out = {"n": len(rows)}
    for k in ks:
        out["recall@%d" % k] = round(100 * float(np.mean([r["r%d" % k] for r in rows])), 2)
    out["mrr@10"] = round(100 * float(np.mean([r["mrr"] for r in rows])), 2)
    out["by_lang"] = {l: round(100 * float(np.mean([r["r1"] for r in rows if r["lang"] == l])), 2)
                      for l in TARGET_LANGS if any(r["lang"] == l for r in rows)}
    return out


def main():
    kb, examples = load_all(verbose=False)
    pid2text = {p["pid"]: (p["title"] + ". " + p["text"]) if p["title"] else p["text"] for p in kb}
    pids = [p["pid"] for p in kb]
    texts = [pid2text[p] for p in pids]
    test = [e for e in examples if e["split"] == "test"]
    # 只用测试集的一部分，够看出趋势即可，省一半时间
    rng = np.random.default_rng(7)
    keep = rng.choice(len(test), size=min(600, len(test)), replace=False)
    test = [test[i] for i in sorted(keep)]
    print("评测 %d 题" % len(test), flush=True)

    ckpts = [("base", ROOT / "data" / "models" / "mminilm")]
    for i in range(1, 6):
        p = CK / ("mminilm-ft" if i == 5 else "mminilm-ft-ep%d" % i)
        if p.exists():
            ckpts.append(("ep%d" % i if i < 5 else "ep5(final)", p))

    out = {}
    for name, path in ckpts:
        t0 = time.time()
        enc = Encoder(path)
        kb_emb = encode_cached(enc, texts, "kb", extra=str(path))
        Q = encode_cached(enc, [e["question"] for e in test], "q_native", extra=str(path))
        Qe = encode_cached(enc, [e["question_en"] for e in test], "q_en", extra=str(path))
        idx = DenseIndex(kb_emb, pids)
        native = evaluate(idx, pids, Q, test)
        english = evaluate(idx, pids, Qe, test)
        out[name] = {"native": native, "english": english}
        print("%-11s 原生 R@1 %5.2f R@10 %5.2f | 英文 R@1 %5.2f | 用时 %.0fs"
              % (name, native["recall@1"], native["recall@10"], english["recall@1"],
                 time.time() - t0), flush=True)

    (RES / "epoch_ablation.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    print("写出 results/epoch_ablation.json")


if __name__ == "__main__":
    main()
