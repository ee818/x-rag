"""双语对比微调（InfoNCE + 批内负例 + 难负例）。

关键设计：训练语言里刻意不含 swa。斯瓦希里语只出现在评测中，
用来回答一个更硬的问题——这套对比学习学到的是「跨语言对齐」，
还是仅仅「记住了训练过的几种语言」。
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from xrag.bm25 import BM25
from xrag.data import DATA, load_all
from xrag.encoder import encode_cached

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(16)

TRAIN_LANGS = ["bem", "hau", "ibo", "kin", "twi", "wol", "yor", "zul"]


def load_pairs() -> list[dict]:
    """从 examples.jsonl 里取训练语言的 train split。"""
    rows = [json.loads(l) for l in open(DATA / "examples.jsonl", encoding="utf-8") if l.strip()]
    return [r for r in rows if r["split"] == "train" and r["lang"] in TRAIN_LANGS]


def encode(model, tok, texts, max_len=192):
    enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    h = model(**enc).last_hidden_state
    mask = enc["attention_mask"].unsqueeze(-1).float()
    e = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
    return F.normalize(e, dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/models/mminilm")
    ap.add_argument("--out", default="data/ckpt/mminilm-ft")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--hard", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=160)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    kb, _ = load_all(verbose=False)
    pid2text = {p["pid"]: (p["title"] + ". " + p["text"]) if p["title"] else p["text"] for p in kb}
    pairs = load_pairs()
    print("训练对 %d 条，语言：%s" % (len(pairs), sorted({p["lang"] for p in pairs})), flush=True)

    tok = AutoTokenizer.from_pretrained(str(ROOT / args.model))
    model = AutoModel.from_pretrained(str(ROOT / args.model))

    # ---- 难负例：用微调前的双塔检索出「看上去像」但不正确的段落
    print("挖掘难负例…", flush=True)
    t0 = time.time()
    with torch.no_grad():
        q_emb = []
        for i in range(0, len(pairs), 64):
            q_emb.append(encode(model, tok, [p["question"] for p in pairs[i:i + 64]], args.max_len).numpy())
        q_emb = np.vstack(q_emb)
        kb_emb = encode_cached_path([pid2text[p["pid"]] for p in kb], args)
    sims = q_emb @ kb_emb.T
    top = np.argsort(-sims, axis=1)[:, :30]
    pids = [p["pid"] for p in kb]
    hard: list[list[str]] = []
    for i, p in enumerate(pairs):
        cand = [pids[j] for j in top[i] if pids[j] != p["gold_pid"]][:args.hard]
        hard.append(cand)
    print("难负例完成 %.1fs" % (time.time() - t0), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, len(pairs) // args.batch)
    total = steps_per_epoch * args.epochs
    warm = max(10, total // 10)

    def lr_lambda(step):
        if step < warm:
            return step / warm
        return max(0.0, 1 - (step - warm) / max(1, total - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    model.train()
    gstep, running = 0, []
    for ep in range(args.epochs):
        idx = list(range(len(pairs)))
        random.shuffle(idx)
        ep_loss = []
        for s in range(0, len(idx) - args.batch + 1, args.batch):
            batch_idx = idx[s:s + args.batch]
            batch = [pairs[j] for j in batch_idx]
            qs = [b["question"] for b in batch]
            pos = [pid2text[b["gold_pid"]] for b in batch]
            negs = [pid2text[pid] for j in batch_idx for pid in hard[j]]
            qe = encode(model, tok, qs, args.max_len)
            de = encode(model, tok, pos + negs, args.max_len)
            logits = qe @ de.T / args.temp
            labels = torch.arange(len(batch))
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            gstep += 1
            ep_loss.append(loss.item())
            running.append(loss.item())
            if gstep % 20 == 0:
                print("  step %d/%d  loss %.4f  lr %.2e  已用 %.1fs"
                      % (gstep, total, np.mean(running[-20:]), sched.get_last_lr()[0],
                         time.time() - t0), flush=True)
        print("epoch %d 平均 loss %.4f" % (ep + 1, float(np.mean(ep_loss))), flush=True)
        # 每个 epoch 落一次盘：机器重启 / 手动中断不至于全丢
        if ep + 1 < args.epochs:
            snap = ROOT / (args.out + "-ep%d" % (ep + 1))
            snap.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(snap)
            tok.save_pretrained(snap)
            (snap / "train_meta.json").write_text(json.dumps(
                {"partial": True, "epoch_done": ep + 1, "epochs_total": args.epochs,
                 "pairs": len(pairs), "loss": float(np.mean(ep_loss))},
                ensure_ascii=False, indent=1), encoding="utf-8")
            print("  已保存中间检查点 %s" % snap.name, flush=True)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    meta = {"partial": False, "pairs": len(pairs), "langs": sorted({p["lang"] for p in pairs}),
            "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
            "temp": args.temp, "hard": args.hard, "final_loss": float(np.mean(running[-20:]))}
    (out / "train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("模型已保存到", args.out, "最终 loss %.4f" % meta["final_loss"])


def encode_cached_path(texts, args):
    """KB 向量复用主实验的缓存键（同一模型、同一文本）。"""
    from xrag.encoder import CACHE, cache_key
    # encode_cached() 的键是 extra + "|" + prefix，这里 prefix 为空串
    key = cache_key("kb", texts, args.model + "|")
    p = CACHE / (key + ".npy")
    if p.exists():
        return np.load(p)
    raise SystemExit("缺少 KB 缓存，请先跑 run_retrieval.py")


if __name__ == "__main__":
    main()
