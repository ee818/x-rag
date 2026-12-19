# -*- coding: utf-8 -*-
"""全部实验一次跑完，结果写入 results/results.json。

实验设计原则
------------
1. 每个实验只改一个变量，其余固定（batch、数据划分、轮数）；
2. 关键结论（深度、激活、优化器、卷积）跑多个随机种子，报均值±标准差，
   避免用单次运行的噪声下结论；
3. 训练集切 10% 作验证集，早停与选型只看验证集，测试集只报告一次；
4. 曲线、指标、错分样本全部落到 JSON，界面与报告共用同一份数据。

运行：
    python -m minidnn.bench
"""

import json
import os
import time

from .data import class_counts, load_test, load_train, split_train_val
from .gradcheck import summary as grad_summary
from .loss import softmax_cross_entropy
from .models import build_cnn, build_mlp
from .optim import build_optimizer
from .persist import dump as dump_model
from .persist import load as load_model
from .train import Trainer, confusion_matrix, grad_norms_by_layer, macro_f1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "results.json")
MODEL = os.path.join(ROOT, "results", "model_cnn.json")

BATCH = 32


def _curve(hist):
    out = {"epoch": hist["epoch"], "train_loss": hist["train_loss"],
           "train_acc": hist["train_acc"]}
    if "val_acc" in hist:
        out["val_acc"] = hist["val_acc"]
        out["val_loss"] = hist["val_loss"]
    if "best_epoch" in hist:
        out["best_epoch"] = hist["best_epoch"]
    if "stop_epoch" in hist:
        out["stop_epoch"] = hist["stop_epoch"]
    return out


def _fit(model, Xt, yt, Xv, yv, Xte, yte, optimizer, lr, epochs, seed,
         patience=None, augment=False, weight_decay=0.0):
    opt = build_optimizer(optimizer, lr, weight_decay)
    tr = Trainer(model, opt, batch_size=BATCH, seed=seed)
    hist = tr.fit(Xt, yt, Xv, yv, epochs=epochs, patience=patience, augment=augment)
    te_loss, te_acc, _ = tr.evaluate(Xte, yte)
    va_loss, va_acc, _ = tr.evaluate(Xv, yv)
    return tr, hist, te_acc, te_loss, va_acc


def run(tag, build, Xt, yt, Xv, yv, Xte, yte, optimizer="adam", lr=0.01,
        epochs=20, seeds=(0,), patience=None, augment=False, weight_decay=0.0,
        keep_model=None):
    """跑 1~3 个种子并汇总；曲线取第一个种子。"""
    accs, secs, first = [], 0.0, None
    for i, seed in enumerate(seeds):
        model = build(seed)
        t0 = time.time()
        tr, hist, te_acc, te_loss, va_acc = _fit(
            model, Xt, yt, Xv, yv, Xte, yte, optimizer, lr, epochs, seed,
            patience=patience, augment=augment, weight_decay=weight_decay)
        secs += time.time() - t0
        accs.append(round(te_acc, 4))
        if i == 0:
            first = {
                "curve": _curve(hist), "train_acc": round(hist["train_acc"][-1], 4),
                "val_acc": round(va_acc, 4), "test_loss": round(te_loss, 4),
                "params": model.n_params(), "epochs": len(hist["epoch"]),
            }
            if keep_model:
                dump_model(model, keep_model)
    mean = sum(accs) / len(accs)
    var = sum((a - mean) ** 2 for a in accs) / len(accs)
    rec = dict(tag=tag, optimizer=optimizer, lr=lr, weight_decay=weight_decay,
               patience=patience, augment=augment, seeds=list(seeds),
               acc_mean=round(mean, 4), acc_std=round(var ** 0.5, 4), accs=accs,
               seconds=round(secs, 1))
    rec.update(first)
    rec["train_test_gap"] = round(first["train_acc"] - mean, 4)
    return rec


def probe_layer_grads(model, X, y, bs=32):
    """固定 batch 上做一次反向，量各层梯度范数（解释梯度消失）。"""
    model.train(True)
    tr = Trainer(model, build_optimizer("sgd", 0.0), batch_size=bs, seed=0)
    tr._zero_grad()
    for i in range(bs):
        _, d = softmax_cross_entropy(model.forward(X[i]), y[i])
        model.backward(d)
    tr._scale_grad(1.0 / bs)
    return grad_norms_by_layer(model)


def main():
    t_all = time.time()
    Xtr, ytr = load_train()
    Xte, yte = load_test()
    Xt, yt, Xv, yv = split_train_val(Xtr, ytr)
    print("数据：训练 %d / 验证 %d / 测试 %d" % (len(Xt), len(Xv), len(Xte)))

    R = {"meta": {
        "dataset": "UCI Optical Recognition of Handwritten Digits (8x8, 0-16)",
        "train": len(Xt), "val": len(Xv), "test": len(Xte),
        "batch_size": BATCH,
        "class_counts_train": class_counts(yt),
        "class_counts_test": class_counts(yte),
        "python_only": True,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, "experiments": {}}
    E = R["experiments"]

    # ------------------------------------------------------------ E1 深度
    print("E1 网络深度（3 种子）...")
    cfgs = [("无隐藏层", (64, 10)), ("1 层 64-32-10", (64, 32, 10)),
            ("2 层 64-32-16-10", (64, 32, 16, 10)),
            ("3 层 64-64-32-16-10", (64, 64, 32, 16, 10))]
    E["depth"] = []
    for tag, depths in cfgs:
        rec = run(tag, lambda s, d=depths: build_mlp(d, "relu", "he", seed=s),
                  Xt, yt, Xv, yv, Xte, yte, "adam", 0.01, epochs=30, seeds=(0, 1, 2))
        E["depth"].append(rec)
        print("   %-20s %.4f ± %.4f  params=%d  %.0fs"
              % (tag, rec["acc_mean"], rec["acc_std"], rec["params"], rec["seconds"]))

    # ------------------------------------------------------------ E2 激活
    print("E2 激活函数（2 种子）...")
    E["activation"] = {"runs": [], "layer_grads": {}}
    for act in ("relu", "tanh", "sigmoid"):
        m0 = build_mlp((64, 32, 10), act, "he")
        E["activation"]["layer_grads"][act] = probe_layer_grads(m0, Xt, yt)
        rec = run(act, lambda s, a=act: build_mlp((64, 32, 10), a, "he", seed=s),
                  Xt, yt, Xv, yv, Xte, yte, "adam", 0.01, epochs=25, seeds=(0, 1))
        E["activation"]["runs"].append(rec)
        print("   %-8s %.4f ± %.4f 首层梯度 %.4f"
              % (act, rec["acc_mean"], rec["acc_std"],
                 E["activation"]["layer_grads"][act][0][1]))

    # ------------------------------------------------------------ E3 优化器
    print("E3 优化器（2 种子）...")
    E["optimizer"] = []
    for name, lr in (("sgd", 0.1), ("momentum", 0.05), ("rmsprop", 0.001), ("adam", 0.01)):
        rec = run(name, lambda s: build_mlp((64, 32, 10), "relu", "he", seed=s),
                  Xt, yt, Xv, yv, Xte, yte, name, lr, epochs=25, seeds=(0, 1))
        E["optimizer"].append(rec)
        print("   %-9s lr=%-6s %.4f ± %.4f" % (name, lr, rec["acc_mean"], rec["acc_std"]))

    # ------------------------------------------------------------ E4 初始化
    print("E4 参数初始化 ...")
    E["init"] = []
    for init in ("zeros", "small", "xavier", "he"):
        rec = run(init, lambda s, i=init: build_mlp((64, 32, 10), "relu", i, seed=s),
                  Xt, yt, Xv, yv, Xte, yte, "sgd", 0.1, epochs=20)
        E["init"].append(rec)
        print("   %-7s %.4f  首轮 loss %.3f"
              % (init, rec["acc_mean"], rec["curve"]["train_loss"][0]))

    # ------------------------------------------------------------ E5 正则化
    print("E5 正则化 / 过拟合 ...")
    E["regularization"] = []
    deep = (64, 64, 32, 10)
    E["regularization"].append(run(
        "无正则", lambda s: build_mlp(deep, "relu", "he", seed=s),
        Xt, yt, Xv, yv, Xte, yte, "adam", 0.01, epochs=45))
    E["regularization"].append(run(
        "L2 1e-3", lambda s: build_mlp(deep, "relu", "he", seed=s),
        Xt, yt, Xv, yv, Xte, yte, "adam", 0.01, epochs=45, weight_decay=1e-3))
    E["regularization"].append(run(
        "Dropout 0.3", lambda s: build_mlp(deep, "relu", "he", 0.3, seed=s),
        Xt, yt, Xv, yv, Xte, yte, "adam", 0.01, epochs=45))
    E["regularization"].append(run(
        "Dropout 0.3 + 早停", lambda s: build_mlp(deep, "relu", "he", 0.3, seed=s),
        Xt, yt, Xv, yv, Xte, yte, "adam", 0.01, epochs=45, patience=5))
    for r in E["regularization"]:
        print("   %-18s train=%.4f test=%.4f gap=%+.4f 轮=%d"
              % (r["tag"], r["train_acc"], r["acc_mean"], r["train_test_gap"], r["epochs"]))

    # ------------------------------------------------------------ E6 学习率
    print("E6 学习率（Adam）...")
    E["lr"] = []
    for lr in (0.0001, 0.001, 0.01, 0.1):
        rec = run("lr=%g" % lr, lambda s: build_mlp((64, 32, 10), "relu", "he", seed=s),
                  Xt, yt, Xv, yv, Xte, yte, "adam", lr, epochs=20)
        losses = rec["curve"]["train_loss"]
        rec["oscillated"] = bool(max(losses[1:]) > 1.4 * min(losses) or losses[-1] > losses[0])
        E["lr"].append(rec)
        print("   lr=%-7g %.4f 振荡=%s" % (lr, rec["acc_mean"], rec["oscillated"]))

    # ------------------------------------------------------------ E7 CNN
    print("E7 卷积 vs 全连接（2 种子，保存 CNN 模型）...")
    E["cnn_vs_mlp"] = []
    E["cnn_vs_mlp"].append(run(
        "MLP 64-32-10", lambda s: build_mlp((64, 32, 10), "relu", "he", seed=s),
        Xt, yt, Xv, yv, Xte, yte, "adam", 0.01, epochs=30, seeds=(0, 1)))
    E["cnn_vs_mlp"].append(run(
        "CNN 6@3x3+32", lambda s: build_cnn(6, 32, seed=s),
        Xt, yt, Xv, yv, Xte, yte, "adam", 0.01, epochs=30, seeds=(0, 1),
        keep_model=MODEL))
    for r in E["cnn_vs_mlp"]:
        print("   %-14s %.4f ± %.4f  params=%d  %.0fs"
              % (r["tag"], r["acc_mean"], r["acc_std"], r["params"], r["seconds"]))

    # ------------------------------------------------------------ E8 梯度检验
    print("E8 梯度检验 ...")
    g_mlp = grad_summary(build_mlp((64, 16, 10), "relu", "he"), Xt[0], yt[0])
    g_cnn = grad_summary(build_cnn(4, 16), Xt[0], yt[0])
    E["gradcheck"] = {"mlp": g_mlp, "cnn": g_cnn}
    print("   MLP %.2e  CNN %.2e" % (g_mlp["max_rel_err"], g_cnn["max_rel_err"]))

    # ------------------------------------------------------------ E9 误差分析
    print("E9 误差分析（用刚保存的 CNN）...")
    cnn, _ = load_model(MODEL)
    tr = Trainer(cnn, build_optimizer("sgd", 0.0), batch_size=BATCH, seed=0)
    te_loss, te_acc, probs = tr.evaluate(Xte, yte)
    preds = [max(range(10), key=lambda c: p[c]) for p in probs]
    cm = confusion_matrix(yte, preds)
    wrong = []
    for i, (t, p) in enumerate(zip(yte, preds)):
        if t != p:
            wrong.append({"index": i, "true": t, "pred": p,
                          "confidence": round(probs[i][p], 4),
                          "pixels": [int(round(v * 16)) for v in Xte[i]]})
    wrong.sort(key=lambda r: -r["confidence"])
    pairs = {}
    for i, (t, p) in enumerate(zip(yte, preds)):
        if t != p:
            key = "%d→%d" % (t, p)
            pairs[key] = pairs.get(key, 0) + 1
    top_pairs = sorted(pairs.items(), key=lambda kv: -kv[1])[:6]
    per_class = []
    for c in range(10):
        tp = cm[c][c]
        n_true = sum(cm[c])
        per_class.append({"class": c,
                          "recall": round(tp / n_true, 4) if n_true else 0,
                          "support": n_true})
    E["errors"] = {"test_acc": round(te_acc, 4), "test_loss": round(te_loss, 4),
                   "confusion": cm, "macro_f1": round(macro_f1(cm), 4),
                   "n_wrong": len(wrong), "worst": wrong[:12],
                   "top_confusions": top_pairs, "per_class": per_class}
    print("   错分 %d 条，F1 %.4f，最多 %s" % (len(wrong), macro_f1(cm), top_pairs[:3]))

    # ------------------------------------------------------------ E10 数据增强
    print("E10 平移数据增强 ...")
    E["augment"] = []
    for aug in (False, True):
        rec = run("增强" if aug else "不增强", lambda s: build_cnn(6, 32, seed=s),
                  Xt, yt, Xv, yv, Xte, yte, "adam", 0.01, epochs=20, augment=aug)
        E["augment"].append(rec)
        print("   augment=%-5s %.4f" % (aug, rec["acc_mean"]))

    # ------------------------------------------------------------ E11 数据量
    print("E11 数据量 ...")
    E["learning_curve"] = []
    for n in (200, 600, 1500, len(Xt)):
        rec = run("n=%d" % n, lambda s: build_mlp((64, 32, 10), "relu", "he", seed=s),
                  Xt[:n], yt[:n], Xv, yv, Xte, yte, "adam", 0.01, epochs=20)
        E["learning_curve"].append(rec)
        print("   n=%-5d %.4f" % (n, rec["acc_mean"]))

    # ------------------------------------------------------------ 汇总
    R["meta"]["total_seconds"] = round(time.time() - t_all, 1)
    R["summary"] = {
        "logreg": E["depth"][0]["acc_mean"],
        "best_mlp": max(r["acc_mean"] for r in E["depth"]),
        "cnn": E["cnn_vs_mlp"][1]["acc_mean"],
        "mlp": E["cnn_vs_mlp"][0]["acc_mean"],
        "gradcheck_max": max(g_mlp["max_rel_err"], g_cnn["max_rel_err"]),
        "macro_f1": E["errors"]["macro_f1"],
        "n_wrong": E["errors"]["n_wrong"],
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1)
    print("\n完成 %.1fs → %s (%.1f KB)" % (R["meta"]["total_seconds"], OUT,
                                          os.path.getsize(OUT) / 1024))


if __name__ == "__main__":
    main()
