# -*- coding: utf-8 -*-
"""生成报告与 PPT 用的全部图表（matplotlib）。

    python scripts/make_figures.py

所有数字都从 results/results.json（以及其中的 derived）读取，
保证图、表、正文三者一致。
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MaxNLocator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "results.json")
OUT = os.path.join(ROOT, "docs", "figures")
os.makedirs(OUT, exist_ok=True)

INK = "#12304a"
BLUE = "#1c6fb8"
GREEN = "#2e8b6f"
RED = "#c0504d"
AMBER = "#d99b28"
GREY = "#8fa3b6"
LIGHT = "#c3d4e4"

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
    path = os.environ.get("FSL_RESULTS") or RES
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


R = load()
E = R["experiments"]
D = R.get("derived", {})
M = R["meta"]


def pct(v, nd=2):
    return ("%." + str(nd) + "f%%") % (v * 100)


def pick(lst, tag):
    for r in lst or []:
        if r["tag"] == tag:
            return r
    return None


ABL = E.get("inference_ablation") or []
BASE = pick(ABL, "ProtoNet（基线）")
MEAN = pick(ABL, "+FMVC 均值")
MV = pick(ABL, "+FMVC 均值+方差")
APR = pick(ABL, "+原型自适应更新")
ALIGN = (E.get("align_only") or [None])[0]
FULL = (E.get("full") or [None])[0]
MAML = (E.get("maml") or [None])[0]


# --------------------------------------------------------------------------- #
def fig_framework():
    """两段式框架：左边训练侧，右边推理侧，中间是唯一的耦合（全局统计量）。"""
    fig, ax = plt.subplots(figsize=(9.2, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.15)
    ax.axis("off")

    def box(x, y, w, h, title, lines, color, fc="#ffffff"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    linewidth=1.4, edgecolor=color, facecolor=fc, zorder=3))
        ax.text(x + w / 2, y + h - 0.26, title, ha="center", va="center",
                fontsize=9.5, color=color, fontweight="bold", zorder=4)
        for i, t in enumerate(lines):
            ax.text(x + w / 2, y + h - 0.62 - i * 0.34, t, ha="center", va="center",
                    fontsize=7.9, color="#3c4653", zorder=4)

    def arrow(p1, p2, color=GREY, style="-|>", ls="-"):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=11,
                                     linewidth=1.1, color=color, linestyle=ls,
                                     shrinkA=1, shrinkB=1, zorder=2))

    ax.text(2.3, 3.94, "训练阶段（离线，一次）", ha="center", fontsize=9.4, color=GREY)
    ax.text(8.35, 3.94, "推理阶段（每个新任务，无梯度）", ha="center", fontsize=9.4, color=GREY)

    box(0.15, 2.15, 1.95, 1.35, "基类数据", ["64 类 / 38400 张", "episodic 采样"], BLUE)
    box(2.50, 2.15, 2.00, 1.35, "轻量 ResNet12", ["1.79M 参数", "224 维特征"], BLUE)
    box(2.50, 0.50, 2.00, 1.25, "分布对齐正则", ["CE + $\\lambda$·矩匹配", "$\\lambda$ = 0.1"], AMBER)
    box(4.95, 2.45, 1.45, 1.05, "全局统计量", ["$\\mu_g$, $\\sigma_g$", "EMA 0.95"], GREEN)

    box(6.90, 2.72, 2.95, 1.05, "FMVC 校准", ["支持集/查询集特征", "按 $\\kappa$ 收缩后搬统计量"], GREEN)
    box(6.90, 1.60, 2.95, 0.90, "原型分类", ["支持集均值 → 最近原型"], BLUE)
    box(6.90, 0.40, 2.95, 0.90, "原型自适应更新", ["查询伪标签迭代 2 轮"], AMBER)

    # 训练侧：数据 → 主干 → 统计量；正则项挂在主干下方，梯度向上回传
    arrow((2.10, 2.82), (2.50, 2.82))
    arrow((3.45, 1.75), (3.45, 2.15), AMBER)
    ax.text(3.56, 1.96, "反向传播", ha="left", va="center", fontsize=7.5, color=AMBER)
    arrow((4.50, 2.92), (4.95, 2.92))

    # 两段之间唯一的耦合：把全局先验送进校准单元
    arrow((6.40, 3.24), (6.90, 3.24), GREEN)
    ax.text(6.65, 3.06, "先验", ha="center", fontsize=7.2, color=GREEN)

    # 推理侧：校准 → 原型 → 打分；APR 把伪标签写回原型（虚线为更新方向）
    arrow((8.60, 2.72), (8.60, 2.50), GREEN)
    arrow((9.15, 1.60), (9.15, 1.30), AMBER)
    arrow((7.75, 1.30), (7.75, 1.60), AMBER, ls="--")
    ax.text(9.27, 1.42, "软标签", ha="left", va="center", fontsize=6.8, color=AMBER)
    ax.text(7.62, 1.42, "更新原型", ha="right", va="center", fontsize=6.8, color=AMBER)

    save(fig, "fig_framework.png")


# --------------------------------------------------------------------------- #
def fig_main():
    """主对比：基线 / 校准 / 自适应 / 正则 / 全量 / MAML，带 95% CI 误差棒。"""
    rows = [("ProtoNet\n(基线)", BASE, LIGHT),
            ("+FMVC\n均值", MEAN, LIGHT),
            ("+FMVC\n均值+方差", MV, BLUE),
            ("+APR\n(原型自适应)", APR, LIGHT),
            ("本文完整\n方案", FULL, GREEN)]
    labels, vals, errs, colors = [], [], [], []
    for lab, rec, c in rows:
        if rec:
            labels.append(lab)
            vals.append(rec["acc_mean"] * 100)
            errs.append(rec.get("ci95", 0) * 100)
            colors.append(c)
    if MAML:
        labels.append("FOMAML\n(元学习)")
        vals.append(MAML["acc_mean"] * 100)
        errs.append(MAML.get("ci95", 0) * 100)
        colors.append(GREY)

    fig, ax = plt.subplots(figsize=(6.9, 3.15))
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, color=colors, width=0.58, yerr=errs, capsize=3.2,
                  error_kw=dict(ecolor="#6b7785", lw=1.0))
    base_v = BASE["acc_mean"] * 100 if BASE else 0
    # 数值放在置信区间上沿之外：放在柱顶会被误差棒的竖线穿过，小数点会糊成别的符号
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 0.9, "%.2f" % v,
                ha="center", fontsize=8.6, color=INK)
    ax.axhline(base_v, color=RED, lw=1.0, ls="--", zorder=1)
    # 基线数值放在左侧留白里，避免压到任何柱子
    ax.set_xlim(-1.0, len(labels) - 0.35)
    ax.text(-0.96, base_v + 1.1, "基线 %.2f" % base_v, ha="left",
            fontsize=7.4, color=RED)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylabel("准确率 (%)", fontsize=8.8)
    ax.set_ylim(min(v - e for v, e in zip(vals, errs)) - 2.2,
                max(v + e for v, e in zip(vals, errs)) + 3.4)
    style(ax)
    save(fig, "fig_main.png")


def fig_gain():
    """增量与噪声的关系：(a) 各改动相对基线；(b) 六种统计量对齐方式。

    两幅都画 ±CI 的噪声带——增益只有落在这条带子外面才值得当结论。
    这张图是全文最诚实的一页：它把「提升 0.1 个百分点」直接放在噪声旁边。
    """
    ci = D.get("ci_mean_pp", 0.0)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9),
                             gridspec_kw={"wspace": 0.42, "width_ratios": [1, 1.15]})

    # ---------------- (a) 各改动的增量
    ax = axes[0]
    items = [("均值校准", D.get("gain_mean_pp", 0)),
             ("+方差校准", D.get("gain_mv_pp", 0)),
             ("原型自适应", D.get("gain_apr_pp", 0)),
             ("分布对齐正则", D.get("gain_align_pp", 0)),
             ("完整方案", D.get("gain_full_pp", 0))]
    vals = [(0.0 if abs(v) < 0.005 else v) for _, v in items]
    names = [n for n, _ in items]
    y = np.arange(len(vals))
    ax.axvspan(-ci, ci, color=LIGHT, alpha=0.55, lw=0, zorder=1,
               label="±%.2f pp（95%% CI）" % ci)
    ax.barh(y, vals, color=[GREEN if v > 0 else RED for v in vals],
            height=0.55, zorder=3)
    ax.axvline(0, color="#9aa7b4", lw=0.9, zorder=2)
    for yi, v in zip(y, vals):
        ax.text(v + (0.05 if v >= 0 else -0.05), yi,
                "0.00" if v == 0 else "%+.2f" % v, va="center",
                ha="left" if v >= 0 else "right", fontsize=7.6, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.2)
    ax.set_xlabel("相对基线（百分点）", fontsize=8.4)
    ax.set_title("(a) 各改动的增量都在噪声内", fontsize=9, pad=6)
    ax.set_xlim(min(min(vals) - 1.4, -1.4), max(max(vals) + 1.2, 1.2))
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis="x", color="#eef2f7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.8, loc="lower right")

    # ---------------- (b) 六种对齐方式
    ax = axes[1]
    base = D.get("diag_none", 0.0) or 0.0
    order = [("不对齐", "diag_none"), ("对齐到支持集", "diag_to_support"),
             ("逐维白化", "diag_whitening"), ("对齐到基类", "diag_to_base"),
             ("硬对齐基类", "diag_to_base_hard"), ("余弦度量", "diag_cosine")]
    if D.get("diag_tta"):
        order.append(("翻转 TTA", "diag_tta"))
    labs, ds = [], []
    for name, key in order:
        if key not in D:
            continue
        labs.append(name)
        ds.append(round((D[key] - base) * 100, 2) if base else 0.0)
    y2 = np.arange(len(ds))
    ax.axvspan(-ci, ci, color=LIGHT, alpha=0.55, lw=0, zorder=1)
    ax.scatter(ds, y2, s=42, color=[GREEN if d > 0 else RED for d in ds],
               edgecolors="white", linewidths=0.6, zorder=4)
    ax.axvline(0, color="#9aa7b4", lw=0.9, zorder=2)
    for yi, d in zip(y2, ds):
        ax.text(d + (0.06 if d >= 0 else -0.06), yi, "%+.2f" % d, va="center",
                ha="left" if d >= 0 else "right", fontsize=7.4, color=INK)
    ax.set_yticks(y2)
    ax.set_yticklabels(labs, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlabel("相对「不对齐」（百分点）", fontsize=8.4)
    ax.set_title("(b) 换一种统计量对齐，结果不变", fontsize=9, pad=6)
    lo, hi = min(ds + [-1.2]), max(ds + [1.2])
    ax.set_xlim(lo - 0.9, hi + 0.9)
    # cov_base 掉到 −6.20，出图外。图里不硬塞注记（会压住末行），
    # 由报告与 PPT 的图注交代，正文另有一句专门讲它。
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis="x", color="#eef2f7", linewidth=0.8)
    ax.set_axisbelow(True)
    save(fig, "fig_gain.png")


# --------------------------------------------------------------------------- #
def fig_shots():
    shots = E.get("shots") or []
    if not shots:
        return
    ks = sorted({r["k_shot"] for r in shots})
    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    for method, color, marker in (("基线", GREY, "o"), ("本文", GREEN, "s")):
        ys = [next(r["acc_mean"] for r in shots
                   if r["k_shot"] == k and r["method"] == method) * 100 for k in ks]
        es = [next(r.get("ci95", 0) for r in shots
                   if r["k_shot"] == k and r["method"] == method) * 100 for k in ks]
        ax.errorbar(ks, ys, yerr=es, marker=marker, color=color, lw=1.6,
                    capsize=3, label=method, markersize=5)
        # 标签一律甩到点的侧面：误差棒是竖的，横移几个像素就不会被竖线穿过
        # 两条线的数值常常只差零点几，所以纵向也要分开：基线标在点上方、本文标在下方
        dy = 9 if method == "基线" else -9
        for i, (k, v) in enumerate(zip(ks, ys)):
            right = i < len(ks) - 1
            ax.annotate("%.1f" % v, (k, v), textcoords="offset points",
                        xytext=(11, dy) if right else (-11, dy),
                        ha="left" if right else "right", va="center",
                        fontsize=7.8, color=color)
    ax.set_xticks(ks)
    ax.set_xticklabels(["%d-shot" % k for k in ks])
    ax.set_xlim(0.45, ks[-1] + 0.75)
    ax.set_ylabel("准确率 (%)", fontsize=8.6)
    ax.set_xlabel("支持集每类样本数 K", fontsize=8.6)
    ax.legend(frameon=False, fontsize=8.4, loc="lower right")
    style(ax)
    save(fig, "fig_shots.png")


def fig_hyper():
    rows = E.get("hyper") or []
    if not rows:
        return
    n0s = [r for r in rows if r["kind"] == "n0"]
    aps = [r for r in rows if r["kind"] == "apr"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"wspace": 0.3})
    for ax, rs, xlabel, title, color in (
            (axes[0], n0s, "收缩强度 $n_0$", "(a) 校准强度 $n_0$", BLUE),
            (axes[1], aps, "自适应迭代轮数", "(b) 原型更新轮数", AMBER)):
        xs = [r["value"] for r in rs]
        ys = [r["acc_mean"] * 100 for r in rs]
        ax.plot(xs, ys, marker="o", color=color, lw=1.6, markersize=5)
        best = int(np.argmax(ys))
        ax.scatter([xs[best]], [ys[best]], s=80, facecolors="none",
                   edgecolors=RED, linewidths=1.5, zorder=5,
                   label="最优点 %.1f%%" % ys[best])
        for xv, yv in zip(xs, ys):
            ax.annotate("%.1f" % yv, (xv, yv), textcoords="offset points",
                        xytext=(0, 10), ha="center", fontsize=7.4, color=INK)
        ax.set_xlabel(xlabel, fontsize=8.4)
        ax.set_ylabel("准确率 (%)", fontsize=8.4)
        ax.set_title(title, fontsize=9, color=INK, pad=6)
        if len(set(xs)) == len(xs):
            ax.set_xticks(xs)
        lo, hi = min(ys), max(ys)
        ax.set_ylim(lo - max(0.4, (hi - lo) * 0.18), hi + max(0.7, (hi - lo) * 0.28))
        ax.legend(frameon=False, fontsize=7.4, loc="lower left", handletextpad=0.4)
        style(ax)
    save(fig, "fig_hyper.png")


# --------------------------------------------------------------------------- #
def fig_drift():
    """逐维统计量对比：基类（蓝）与新类（绿），以及漂移的分布。"""
    dr = E.get("drift") or {}
    if not dr.get("mu_base"):
        return
    mb, mn = np.array(dr["mu_base"]), np.array(dr["mu_novel"])
    sb, sn = np.array(dr["sd_base"]), np.array(dr["sd_novel"])
    dim = len(mb)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.95), gridspec_kw={"wspace": 0.3})

    ax = axes[0]
    order = np.argsort(mb)
    idx = np.arange(dim)
    # 两条 ±1σ 带都画出来，宽度差（新类更窄）才看得出来
    ax.fill_between(idx, mb[order] - sb[order], mb[order] + sb[order],
                    color=BLUE, alpha=0.16, lw=0, zorder=1, label="基类 ±1σ")
    ax.fill_between(idx, mn[order] - sn[order], mn[order] + sn[order],
                    color=GREEN, alpha=0.20, lw=0, zorder=2, label="新类 ±1σ")
    ax.plot(mb[order], color=BLUE, lw=1.0, zorder=3, label="基类 μ")
    ax.plot(mn[order], color=GREEN, lw=1.0, zorder=4, label="新类 μ")
    ax.set_xlabel("特征维度（按基类均值排序）", fontsize=8.4)
    ax.set_ylabel("特征值", fontsize=8.4)
    ax.set_title("(a) 逐维均值与 ±1σ 带（%d 维）" % dim, fontsize=9, pad=6)
    ax.legend(frameon=False, fontsize=7.4, loc="upper left", ncol=2)
    ax.set_xlim(0, dim - 1)
    style(ax)

    ax = axes[1]
    ratio = sb / (sn + 1e-6)
    ax.hist(np.log2(ratio), bins=26, color=LIGHT, edgecolor="#7d92a8", lw=0.6)
    ax.axvline(0, color=RED, lw=1.1, ls="--")
    ax.axvline(np.log2(np.median(ratio)), color=BLUE, lw=1.1)
    ax.text(np.log2(np.median(ratio)), ax.get_ylim()[1] * 0.92,
            " 中位 %.2f×" % np.median(ratio), fontsize=7.6, color=BLUE)
    ax.set_xlabel("$\\log_2$(基类 $\\sigma$ / 新类 $\\sigma$)", fontsize=8.4)
    ax.set_ylabel("维度数", fontsize=8.4)
    ax.set_title("(b) 逐维尺度比：<0 表示新类被压扁", fontsize=9, pad=6)
    style(ax)
    save(fig, "fig_drift.png")


def fig_curve():
    pl = E.get("train_plain") or []
    al = E.get("train_align") or []
    if not pl:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.28})
    ax = axes[0]
    for recs, color, lab in ((pl, GREY, "无正则"), (al, GREEN, "含分布对齐正则")):
        if not recs:
            continue
        c = recs[0]["curve"]
        ax.plot(c["epoch"], c["loss"], marker="o", ms=3.4, lw=1.4, color=color, label=lab)
    ax.set_xlabel("epoch", fontsize=8.4)
    ax.set_ylabel("回合训练损失", fontsize=8.4)
    ax.set_title("(a) 训练损失", fontsize=9, pad=6)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # epoch 是整数，别出现 0.96 这种刻度
    ax.legend(frameon=False, fontsize=8, loc="best")
    style(ax)

    ax = axes[1]
    for recs, color, lab in ((pl, GREY, "无正则"), (al, GREEN, "含分布对齐正则")):
        if not recs:
            continue
        c = recs[0]["curve"]
        ax.plot(c["epoch"], [v * 100 for v in c["val_acc"]], marker="o", ms=3.4,
                lw=1.4, color=color, label=lab)
    ax.set_xlabel("epoch", fontsize=8.4)
    ax.set_ylabel("验证准确率 (%)", fontsize=8.4)
    ax.set_title("(b) 验证集 5-way 5-shot 准确率", fontsize=9, pad=6)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False, fontsize=8, loc="best")
    style(ax)
    save(fig, "fig_curve.png")


def fig_edge():
    ed = E.get("edge") or {}
    if not ed:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw={"wspace": 0.36})
    ax = axes[0]
    keys = ["fp32", "dyn", "static"]
    labels = ["FP32", "动态 int8", "静态 int8"]
    colors = [LIGHT, AMBER, GREEN]
    lat = [ed[k]["latency"]["mean_ms"] for k in keys]
    p95 = [ed[k]["latency"].get("p95_ms") for k in keys]
    x = np.arange(len(keys))
    ax.bar(x, lat, color=colors, width=0.52)
    # 均值与 p95 合成一行标注放在「柱顶与 p95 线」之上，避免两者互相压住
    top = max(max(lat), max(p for p in p95 if p is not None))
    for i, (v, p) in enumerate(zip(lat, p95)):
        if p is not None:
            ax.scatter([i], [p], marker="_", s=300, color=RED, linewidths=1.7, zorder=5)
            ax.text(i, max(v, p) + top * 0.030, "%.1f / p95 %.1f" % (v, p),
                    ha="center", fontsize=7.4, color=INK)
        else:
            ax.text(i, v + top * 0.030, "%.1f" % v, ha="center", fontsize=7.4, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_xlim(-0.78, len(keys) - 0.22)
    ax.set_ylabel("单张推理延迟 (ms, 单线程)", fontsize=8.4)
    ax.set_title("(a) 延迟（红色横线为 p95）", fontsize=9, pad=6)
    ax.set_ylim(0, top * 1.22)
    style(ax)

    ax = axes[1]
    accs = [ed[k]["few_shot"]["acc"] * 100 for k in keys]
    sizes = [ed["size_fp32_mb"], ed["size_dyn_mb"], ed["size_static_mb"]]
    # 三个体积分别是 0.9 / 1.7 / 6.8，线性横轴会把前两个挤在一起，改用对数轴
    ax.set_xscale("log")
    ax.scatter(sizes, accs, s=[95, 95, 115], c=colors, edgecolors=INK,
               linewidths=0.9, zorder=4)
    # 标签一律居中对齐，静态放上方、动态放下方，避免两者撞在一起
    place = [(0, 13, "bottom"), (0, -13, "top"), (0, 13, "bottom")]
    for sx, sy, lab, (dx, dy, va) in zip(sizes, accs, labels, place):
        ax.annotate("%s\n%.2f MB / %.2f%%" % (lab, sx, sy), (sx, sy),
                    textcoords="offset points", xytext=(dx, dy),
                    ha="center", va=va, fontsize=7.2, color=INK, linespacing=1.3)
    lo, hi = min(accs), max(accs)
    pad = max(0.5, (hi - lo) * 1.8)
    ax.set_ylim(lo - pad, hi + pad * 1.5)
    ax.set_xlim(min(sizes) * 0.45, max(sizes) * 2.2)
    ax.set_xticks(sizes)
    ax.set_xticklabels(["%.2f" % s for s in sizes], fontsize=7.8)
    ax.minorticks_off()
    ax.set_xlabel("模型体积 (MB，对数轴)", fontsize=8.4)
    ax.set_ylabel("5-way 5-shot 准确率 (%)", fontsize=8.4)
    ax.set_title("(b) 精度与体积", fontsize=9, pad=6)
    style(ax)
    save(fig, "fig_edge.png")


def fig_backbone():
    bb = E.get("backbone") or {}
    rows = bb.get("rows") or []
    if not rows:
        return
    names = []
    for r in rows:
        if r["backbone"] not in names:
            names.append(r["backbone"])
    fig, ax = plt.subplots(figsize=(5.9, 2.85))
    x = np.arange(len(names))
    w = 0.34
    for i, (tag, color) in enumerate((("基线", LIGHT), ("本文", GREEN))):
        vals = [next((r["acc_mean"] * 100 for r in rows
                      if r["backbone"] == n and r["tag"] == tag), np.nan) for n in names]
        bars = ax.bar(x + (i - 0.5) * w, vals, width=w, color=color, label=tag)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.9, "%.1f" % v,
                        ha="center", fontsize=7.6, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([n + "\n%.2fM 参数" % (next(r["params"] for r in rows
                                          if r["backbone"] == n) / 1e6)
                        for n in names], fontsize=8)
    ax.set_ylabel("准确率 (%)", fontsize=8.6)
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    lo = min(r["acc_mean"] for r in rows) * 100
    ax.set_ylim(max(0, lo - 10), max(r["acc_mean"] for r in rows) * 100 + 8)
    style(ax)
    save(fig, "fig_backbone.png")


def main():
    print("生成图表：")
    fig_framework()
    fig_main()
    fig_gain()
    fig_shots()
    fig_hyper()
    fig_drift()
    fig_curve()
    fig_edge()
    fig_backbone()
    print("完成，输出目录：%s" % OUT)


if __name__ == "__main__":
    main()
