# -*- coding: utf-8 -*-
"""生成报告与 PPT 用的全部图表（需要 matplotlib）。

    python scripts/make_figures.py

所有数字都从 results/results.json 读取，保证图、表、正文一致。
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "results.json")
MODEL = os.path.join(ROOT, "results", "model_cnn.json")
OUT = os.path.join(ROOT, "docs", "figures")
os.makedirs(OUT, exist_ok=True)

INK = "#12304a"
BLUE = "#1c6fb8"
GREEN = "#2e8b6f"
RED = "#c0504d"
AMBER = "#d99b28"
GREY = "#8fa3b6"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.edgecolor": "#d8e1ec",
    "axes.labelcolor": INK,
    "axes.titlesize": 10,
    "xtick.color": "#5c6470",
    "ytick.color": "#5c6470",
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def style(ax, grid=True):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid:
        ax.grid(True, axis="y", color="#eef2f7", linewidth=0.8)
        ax.set_axisbelow(True)


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print("  ->", name)


def load():
    path = os.environ.get("MINIDNN_RESULTS") or RES
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
def fig_arch():
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.0), gridspec_kw={"wspace": 0.12})
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")
    ax.set_title("(a) MLP：64 → 32 → 10", fontsize=10.5, color=INK, pad=6)

    def box(x, y, w, h, text, fc="#eef4fa", ec=BLUE, fs=8.2, tc=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.16",
                                    fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9,
                                     lw=1.0, color=GREY, shrinkA=1, shrinkB=1))

    box(0.25, 1.15, 1.5, 1.7, "输入\n8×8=64", "#f7fafd")
    box(2.5, 0.95, 1.55, 2.1, "全连接\n64→32\nReLU")
    box(4.85, 1.35, 1.35, 1.3, "全连接\n32→10", "#f7fafd")
    box(6.95, 1.45, 1.5, 1.1, "softmax\n+ 交叉熵", "#f2f9f5", GREEN)
    arrow(1.75, 2.0, 2.5, 2.0)
    arrow(4.05, 2.0, 4.85, 2.0)
    arrow(6.2, 2.0, 6.95, 2.0)
    ax.text(8.62, 2.0, "预测\n0~9", ha="left", va="center", fontsize=8.2, color="#5c6470")

    ax = axes[1]
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 4)
    ax.axis("off")
    ax.set_title("(b) CNN：6 个 3×3 卷积核 + 全连接", fontsize=10.5, color=INK, pad=6)
    box(0.2, 1.15, 1.3, 1.7, "输入\n8×8", "#f7fafd")
    box(1.95, 0.85, 1.75, 2.3, "卷积 3×3 ×6\nReLU\n→6×6×6", "#eef4fa")
    box(4.15, 1.2, 1.5, 1.6, "拉平\n216", "#f7fafd")
    box(6.1, 0.95, 1.6, 2.1, "全连接\n216→32\nReLU")
    box(8.15, 1.35, 1.35, 1.3, "全连接\n32→10", "#f7fafd")
    box(9.95, 1.45, 1.5, 1.1, "softmax", "#f2f9f5", GREEN)
    for x1, x2 in ((1.5, 1.95), (3.7, 4.15), (5.65, 6.1), (7.7, 8.15), (9.5, 9.95)):
        arrow(x1, 2.0, x2, 2.0)
    ax.text(11.65, 2.0, "0~9", ha="left", va="center", fontsize=8.2, color="#5c6470")
    save(fig, "fig_arch.png")


def fig_depth(R):
    rows = R["experiments"]["depth"]
    short = ["无隐藏层", "1 层", "2 层", "3 层"]
    arch = ["64-10", "64-32-10", "64-32-16-10", "64-64-32-16-10"]
    vals = [r["acc_mean"] for r in rows]
    params = [r["params"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    bars = ax.bar(range(len(vals)), vals, color=[GREY, "#3c86c9", BLUE, INK], width=0.55)
    for i, (b, v, p) in enumerate(zip(bars, vals, params)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, "%.2f%%" % (v * 100),
                ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.text(b.get_x() + b.get_width() / 2, 0.905, "%d 参数" % p,
                ha="center", va="bottom", fontsize=7.2, color="#ffffff")
    ax.set_xticks(range(len(vals)))
    # 两行刻度：第一行层数，第二行各层宽度，避免标签被截断
    ax.set_xticklabels(["%s\n%s" % (a, b) for a, b in zip(short, arch)], fontsize=7.6)
    # 量程留到底部 0.90：这组差异本来就在 1 个百分点内，截断坐标轴会把差异画得比实际大
    ax.set_ylim(0.90, 1.0)
    ax.set_yticks([0.90, 0.92, 0.94, 0.96, 0.98, 1.0])
    ax.set_ylabel("测试准确率")
    style(ax)
    save(fig, "fig_depth.png")


def fig_activation(R):
    d = R["experiments"]["activation"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.1), gridspec_kw={"wspace": 0.28})
    ax = axes[0]
    colors = {"relu": BLUE, "tanh": GREEN, "sigmoid": AMBER}
    names = {"relu": "ReLU", "tanh": "tanh", "sigmoid": "sigmoid"}
    for r in d["runs"]:
        ax.plot(r["curve"]["epoch"], r["curve"]["val_acc"], label=names[r["tag"]],
                color=colors[r["tag"]], lw=1.8)
    ax.set_xlabel("训练轮次")
    ax.set_ylabel("验证准确率")
    ax.set_ylim(0.1, 1.0)
    ax.legend(frameon=False, fontsize=8)
    style(ax)

    ax = axes[1]
    acts = ["relu", "tanh", "sigmoid"]
    first, last = [], []
    for a in acts:
        g = d["layer_grads"][a]
        dense = [x for x in g if x[0] == "Dense"]
        first.append(dense[0][1])
        last.append(dense[-1][1])
    x = np.arange(len(acts))
    ax.bar(x - 0.18, first, width=0.34, color=BLUE, label="第一层")
    ax.bar(x + 0.18, last, width=0.34, color=GREEN, label="最后一层")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([names[a] for a in acts])
    ax.set_ylabel("梯度范数（对数轴）")
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    save(fig, "fig_activation.png")


def fig_optimizer(R):
    rows = R["experiments"]["optimizer"]
    colors = {"sgd": GREY, "momentum": GREEN, "rmsprop": AMBER, "adam": BLUE}
    labels = {"sgd": "SGD", "momentum": "Momentum", "rmsprop": "RMSProp", "adam": "Adam"}
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.1), gridspec_kw={"wspace": 0.26})
    for r in rows:
        axes[0].plot(r["curve"]["epoch"], r["curve"]["val_acc"], color=colors[r["tag"]],
                     lw=1.8, label=labels[r["tag"]])
        axes[1].plot(r["curve"]["epoch"], r["curve"]["train_loss"], color=colors[r["tag"]],
                     lw=1.8, label=labels[r["tag"]])
    axes[0].set_xlabel("训练轮次")
    axes[0].set_ylabel("验证准确率")
    axes[0].set_ylim(0.1, 1.0)
    axes[1].set_xlabel("训练轮次")
    axes[1].set_ylabel("训练损失")
    axes[1].set_ylim(0, 2.4)
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
        style(ax)
    save(fig, "fig_optimizer.png")


def fig_init(R):
    rows = R["experiments"]["init"]
    colors = {"zeros": RED, "small": AMBER, "xavier": GREEN, "he": BLUE}
    labels = {"zeros": "全零", "small": "小随机 0.01", "xavier": "Xavier", "he": "He"}
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for r in rows:
        c = r["curve"]
        ax.plot(c["epoch"], c["train_loss"], color=colors[r["tag"]], lw=1.8,
                label="%s（最终 %.2f%%）" % (labels[r["tag"]], r["acc_mean"] * 100))
    ax.set_xlabel("训练轮次")
    ax.set_ylabel("训练损失")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    save(fig, "fig_init.png")


def fig_lr(R):
    rows = R["experiments"]["lr"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    palette = ["#9db4c8", GREEN, BLUE, RED]
    for r, c in zip(rows, palette):
        ax.plot(r["curve"]["epoch"], r["curve"]["train_loss"], color=c, lw=1.8,
                label="lr=%s（%.2f%%）" % (("%g" % r["lr"]), r["acc_mean"] * 100))
    ax.set_xlabel("训练轮次")
    ax.set_ylabel("训练损失")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    save(fig, "fig_lr.png")


def fig_reg(R):
    rows = R["experiments"]["regularization"]
    labels = [r["tag"].replace("Dropout 0.3 + 早停", "Dropout+早停") for r in rows]
    tr = [r["train_acc"] for r in rows]
    te = [r["acc_mean"] for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.bar(x - 0.19, tr, width=0.36, color="#c3d4e4", label="训练准确率")
    ax.bar(x + 0.19, te, width=0.36, color=BLUE, label="测试准确率")
    for i, (a, b) in enumerate(zip(tr, te)):
        ax.text(x[i], max(a, b) + 0.006, "差 %.2f pp" % ((a - b) * 100),
                ha="center", fontsize=8, color=RED if a - b > 0.03 else "#5c6470")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylim(0.86, 1.01)
    ax.set_ylabel("准确率")
    # 图例放轴外顶部：贴在图内会压住最后一组柱子
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower right",
              bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)
    style(ax)
    save(fig, "fig_reg.png")


def fig_cnn(R):
    rows = R["experiments"]["cnn_vs_mlp"]
    labels = ["MLP 64-32-10", "CNN 6@3×3"]
    acc = [r["acc_mean"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    bars = ax.bar(labels, acc, color=[GREY, GREEN], width=0.45)
    for b, r in zip(bars, rows):
        ax.text(b.get_x() + b.get_width() / 2, r["acc_mean"] + 0.0018,
                "%.2f%%" % (r["acc_mean"] * 100), ha="center", fontsize=9.5, color=INK)
        # 参数量标在柱顶上方，不压在柱身里（灰底灰字看不清）
        ax.text(b.get_x() + b.get_width() / 2, r["acc_mean"] + 0.0088,
                "%d 参数" % r["params"], ha="center", fontsize=8, color="#5c6470")
    ax.set_ylim(0.90, 0.985)
    ax.set_ylabel("测试准确率")
    style(ax)
    save(fig, "fig_cnn.png")


def fig_confusion(R):
    cm = np.array(R["experiments"]["errors"]["confusion"])
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    thresh = cm.max() * 0.55
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7.4,
                        color="white" if cm[i, j] > thresh else "#1b2b3d")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    save(fig, "fig_confusion.png")


def fig_errors(R):
    worst = R["experiments"]["errors"]["worst"][:12]
    fig, axes = plt.subplots(2, 6, figsize=(9.0, 3.4))
    for ax, rec in zip(axes.ravel(), worst):
        img = np.array(rec["pixels"]).reshape(8, 8)
        ax.imshow(img, cmap="gray_r", vmin=0, vmax=16)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("真 %d → 判 %d" % (rec["true"], rec["pred"]), fontsize=8,
                     color=RED)
        for s in ax.spines.values():
            s.set_color("#d8e1ec")
    fig.subplots_adjust(wspace=0.12, hspace=0.3)
    save(fig, "fig_errors.png")


def fig_learning(R):
    rows = R["experiments"]["learning_curve"]
    n = [r["tag"].split("=")[1] for r in rows]
    acc = [r["acc_mean"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.0, 3.1))
    ax.plot(range(len(n)), acc, marker="o", color=BLUE, lw=1.8, ms=5)
    for i, v in enumerate(acc):
        ax.text(i, v + 0.006, "%.2f%%" % (v * 100), ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(n)))
    ax.set_xticklabels(n)
    ax.set_xlabel("训练样本数")
    ax.set_ylabel("测试准确率")
    ax.set_ylim(min(acc) - 0.03, max(acc) + 0.035)
    style(ax)
    save(fig, "fig_learning.png")


def fig_train_curve(R):
    rows = R["experiments"]["cnn_vs_mlp"]
    r = rows[1]
    c = r["curve"]
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    ax.plot(c["epoch"], c["train_loss"], color=RED, lw=1.7, label="训练损失")
    ax.set_xlabel("训练轮次")
    ax.set_ylabel("训练损失")
    ax2 = ax.twinx()
    ax2.plot(c["epoch"], c["train_acc"], color=GREEN, lw=1.7, label="训练准确率")
    ax2.plot(c["epoch"], c["val_acc"], color=BLUE, lw=1.9, label="验证准确率")
    ax2.set_ylabel("准确率")
    ax2.set_ylim(0.7, 1.0)
    for a in (ax, ax2):
        a.spines["top"].set_visible(False)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=8, loc="center right")
    save(fig, "fig_train_curve.png")


def fig_gradcheck(R):
    g = R["experiments"]["gradcheck"]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    labels, vals, colors = [], [], []
    for key, name in (("mlp", "MLP"), ("cnn", "CNN")):
        seen = {}
        for row in g[key]["layers"]:
            # 同名层要编号，否则一根柱子上写着三个 Dense，读者无法分辨
            seen[row["layer"]] = seen.get(row["layer"], 0) + 1
            labels.append("%s-%s%d" % (name, row["layer"], seen[row["layer"]]))
            vals.append(max(row["max_rel_err"], 1e-12))
            colors.append(BLUE if key == "mlp" else GREEN)
    ax.bar(range(len(vals)), vals, color=colors, width=0.55)
    ax.set_yscale("log")
    ax.axhline(1e-6, color=RED, ls="--", lw=1.1)
    ax.text(len(vals) - 0.5, 1.3e-6, "判据 1e-6", color=RED, fontsize=8, ha="right")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.6)
    ax.set_ylabel("最大相对误差")
    style(ax)
    save(fig, "fig_gradcheck.png")


def fig_kernels():
    with open(MODEL, "r", encoding="utf-8") as f:
        blob = json.load(f)
    conv = [l for l in blob["layers"] if l["type"] == "Conv2D"][0]
    W = np.array(conv["p"])
    k = W.shape[0]
    # 取一张测试样本做前向，画出特征图
    with open(os.path.join(ROOT, "data", "optdigits.tes"), "r", encoding="utf-8") as f:
        row = [int(v) for v in f.readline().strip().split(",")]
    img = np.array(row[:64], dtype=float).reshape(8, 8) / 16.0
    feats = []
    for fi in range(k):
        fmap = np.zeros((6, 6))
        for y in range(6):
            for x in range(6):
                fmap[y, x] = np.sum(img[y:y + 3, x:x + 3] * W[fi])
        feats.append(np.maximum(fmap, 0))

    fig, axes = plt.subplots(2, k, figsize=(1.32 * k, 2.9))
    for i in range(k):
        ax = axes[0, i]
        ax.imshow(W[i], cmap="RdBu_r", vmin=-abs(W).max(), vmax=abs(W).max())
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("核 %d" % (i + 1), fontsize=8, color=INK)
        for s in ax.spines.values():
            s.set_color("#d8e1ec")
        ax = axes[1, i]
        ax.imshow(feats[i], cmap="Greens", vmin=0)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#d8e1ec")
    fig.subplots_adjust(wspace=0.1, hspace=0.28)
    fig.text(0.02, 0.72, "卷积核", rotation=90, va="center", fontsize=8, color="#5c6470")
    fig.text(0.02, 0.28, "特征图", rotation=90, va="center", fontsize=8, color="#5c6470")
    save(fig, "fig_kernels.png")


def fig_sysarch():
    """系统分层架构图：数据 → 层与模型 → 训练 → 实验 → 展示。"""
    fig, ax = plt.subplots(figsize=(9.6, 3.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    layers = [
        ("数据层", ["optdigits.tra/.tes", "归一化 ÷16", "训练/验证/测试"], "#eef4fa", BLUE),
        ("模型层", ["Dense / Conv2D", "ReLU·tanh·sigmoid", "Dropout / Flatten"], "#f2f9f5", GREEN),
        ("训练层", ["Trainer 循环", "SGD·Momentum", "RMSProp·Adam", "早停"], "#fdf6ec", AMBER),
        ("实验层", ["bench.py", "11 组对照", "results.json"], "#f7f0f6", "#8e5a9b"),
        ("展示层", ["Web 工作台", "图表/PPT", "本报告"], "#eef4fa", BLUE),
    ]
    x = 0.25
    w, h = 2.05, 2.55
    for i, (name, items, fc, ec) in enumerate(layers):
        ax.add_patch(FancyBboxPatch((x, 1.0), w, h, boxstyle="round,pad=0.05,rounding_size=0.14",
                                    fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, 1.0 + h - 0.3, name, ha="center", va="center",
                fontsize=9.5, color=INK, fontweight="bold")
        for j, it in enumerate(items):
            ax.text(x + w / 2, 1.0 + h - 0.72 - j * 0.42, it, ha="center", va="center",
                    fontsize=7.8, color="#46525f")
        if i < len(layers) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.04, 2.3), (x + w + 0.42, 2.3),
                                         arrowstyle="-|>", mutation_scale=11, lw=1.2, color=GREY))
        x += w + 0.46
    ax.text(6.0, 0.55, "唯一的硬约束：全部代码只用 Python 标准库，任何教学机可直接运行",
            ha="center", fontsize=8.5, color="#5c6470")
    save(fig, "fig_sysarch.png")


def main():
    R = load()
    print("生成图表 →", OUT)
    fig_arch()
    fig_sysarch()
    fig_depth(R)
    fig_activation(R)
    fig_optimizer(R)
    fig_init(R)
    fig_lr(R)
    fig_reg(R)
    fig_cnn(R)
    fig_confusion(R)
    fig_errors(R)
    fig_learning(R)
    fig_train_curve(R)
    fig_gradcheck(R)
    fig_kernels()
    print("全部完成")


if __name__ == "__main__":
    main()
