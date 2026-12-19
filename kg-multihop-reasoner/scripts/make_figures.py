# -*- coding: utf-8 -*-
"""生成课程报告所需图表（仅在制作报告时使用，运行 Demo 不需要 matplotlib）。

用法：python scripts/make_figures.py
输出：docs/figures/*.png
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.font_manager as fm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kg_reasoner.kg import build_kg, build_queries
from kg_reasoner import search as S
from kg_reasoner import ml
from kg_reasoner.heuristics import LinearHeuristic, FeatureExtractor, FEATURE_NAMES
from kg_reasoner import bench as B

OUT = os.path.join(ROOT, "docs", "figures")
os.makedirs(OUT, exist_ok=True)

# ---------------- 中文字体
for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"):
    if any(name in f.name for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.dpi"] = 200

INK = "#1f2c3d"
ACC = "#2f6fb5"
ACC2 = "#c0504d"
GREY = "#8a97a8"
GREEN = "#2e8b6f"


def load_results():
    with open(os.path.join(ROOT, "results", "results.json"), encoding="utf-8") as f:
        return json.load(f)


def box(ax, x, y, w, h, text, fc="#eef4fb", ec=ACC, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                linewidth=1.0, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=INK, fontweight="bold" if bold else "normal", linespacing=1.5)


def arrow(ax, x1, y1, x2, y2, color=GREY, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11,
                                 linewidth=1.0, color=color, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


# ---------------------------------------------------------------- 1 架构图
def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    box(ax, 0.03, 0.80, 0.42, 0.14, "用户自然语言问题\n（设备运维场景）", fc="#f4f7fb")
    box(ax, 0.55, 0.80, 0.42, 0.14, "知识图谱\n85 实体 · 329 条边\n26 类关系（含反向边）", fc="#f4f7fb")

    box(ax, 0.03, 0.55, 0.28, 0.16, "① 查询解析\n实体链接 · 意图识别\n关键实体约束", fc="#e8f1fb")
    box(ax, 0.36, 0.55, 0.28, 0.16, "② 路径规划\nA* / 加权 A* / MCTS\n分段搜索", fc="#e8f1fb")
    box(ax, 0.69, 0.55, 0.28, 0.16, "③ 校验与解释\n边合法性 · 证据链\n候选重排", fc="#e8f1fb")

    box(ax, 0.03, 0.28, 0.45, 0.17, "学习型启发函数\n特征抽取 → 逻辑回归 / 决策树\nh = (1 − P)·剩余跳数",
        fc="#eaf6f0", ec=GREEN)
    box(ax, 0.52, 0.28, 0.45, 0.17, "遗传算法参数进化\n实数编码 · 锦标赛 · BLX-α\n适应度 = 成功率 / 扩展量 / 跳数",
        fc="#eaf6f0", ec=GREEN)

    box(ax, 0.03, 0.06, 0.94, 0.13, "评测与展示层：20 条多跳查询基准 · 6 类策略对比 · Web 可视化工作台",
        fc="#f7f2ea", ec="#b08a4f")

    arrow(ax, 0.24, 0.80, 0.17, 0.715)
    arrow(ax, 0.76, 0.80, 0.83, 0.715)
    arrow(ax, 0.31, 0.63, 0.36, 0.63)
    arrow(ax, 0.64, 0.63, 0.69, 0.63)
    arrow(ax, 0.50, 0.55, 0.50, 0.455)
    arrow(ax, 0.74, 0.55, 0.74, 0.455)
    arrow(ax, 0.50, 0.28, 0.50, 0.19, ls="--")
    arrow(ax, 0.74, 0.28, 0.74, 0.19, ls="--")
    ax.text(0.5, 0.965, "系统总体架构", ha="center", fontsize=10, color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_architecture.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 2 智能体流程
def fig_agent_loop():
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    steps = [("问题", 0.02), ("解析", 0.17), ("规划\nA*/MCTS", 0.32), ("校验", 0.50),
             ("解释\n证据链", 0.64), ("回答", 0.81)]
    for label, x in steps:
        box(ax, x, 0.55, 0.13, 0.28, label, fs=9)
    for i in range(len(steps) - 1):
        arrow(ax, steps[i][1] + 0.13, 0.69, steps[i + 1][1], 0.69)
    box(ax, 0.32, 0.10, 0.36, 0.24, "反思：策略回退 / 放宽跳数 / 报告无解", fc="#fdf1e3", ec="#b8823f", fs=8.5)
    arrow(ax, 0.50, 0.55, 0.50, 0.34, color="#b8823f", ls="--")
    arrow(ax, 0.32, 0.22, 0.24, 0.55, color="#b8823f", ls="--")
    ax.text(0.5, 0.94, "推理智能体的执行闭环", ha="center", fontsize=10,
            color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_agent_loop.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 3 算法对比
def fig_search_compare(d):
    keys = ["bfs", "ucs", "dfs", "greedy", "astar_adm", "astar_lr", "astar_ga", "wastar15", "mcts"]
    labels = ["BFS", "UCS", "DFS", "贪心最佳\n优先", "A*\n(可采纳)", "A*\n(学习启发)",
              "A*\n(GA 优化)", "加权 A*\n(w=1.6)", "MCTS\n(UCT)"]
    exp = [d["bench"][k]["summary"]["avg_expanded"] for k in keys]
    hit = [d["bench"][k]["summary"]["hit_rate"] * 100 for k in keys]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    colors = ["#8fa6bf"] * 4 + ["#4f8fd0", "#2f6fb5", "#1f4f86", "#7aa7d6", "#c0504d"]
    bars = ax.bar(range(len(keys)), exp, color=colors, width=0.62, zorder=3)
    for i, (b, h) in enumerate(zip(bars, hit)):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, "%.1f" % exp[i],
                ha="center", fontsize=8, color=INK)
        ax.text(b.get_x() + b.get_width() / 2, 0.8, "命中%.0f%%" % h, ha="center",
                va="bottom", fontsize=6.4, color="white")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("平均扩展节点数", fontsize=9)
    ax.grid(axis="y", color="#e3e9f1", zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_ylim(0, max(exp) * 1.18)
    ax.set_title("各搜索策略在 20 条查询上的扩展量与答案命中率", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_search_compare.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 4 加权 A* 权衡
def fig_tradeoff(d):
    kg = build_kg()
    qs = build_queries()
    gold = {q.qid: ml.gold_answers(kg, q) for q in qs}
    ext = FeatureExtractor()
    models = B.train_models(kg, ml.split_queries(qs, 0.6, seed=20261124)[0],
                            ml.split_queries(qs, 0.6, seed=20261124)[1])
    h = LinearHeuristic(weights=d["models"]["lr_weights"], extractor=models["extractor"])
    ws = [1.0, 1.2, 1.4, 1.6, 2.0, 2.5, 3.0]
    exp, hit = [], []
    for w in ws:
        r = B.eval_algo(kg, qs, "wastar", heuristic=h, gold_map=gold, weight=w)
        exp.append(r["summary"]["avg_expanded"])
        hit.append(r["summary"]["hit_rate"] * 100)
    fig, ax1 = plt.subplots(figsize=(6.6, 3.0))
    ax1.plot(ws, exp, "o-", color=ACC, label="平均扩展节点", zorder=3)
    ax1.set_xlabel("加权系数 w", fontsize=9)
    ax1.set_ylabel("平均扩展节点数", fontsize=9, color=ACC)
    ax1.tick_params(labelsize=8)
    ax2 = ax1.twinx()
    ax2.plot(ws, hit, "s--", color=ACC2, label="答案命中率", zorder=3)
    ax2.set_ylabel("答案命中率 (%)", fontsize=9, color=ACC2)
    ax2.set_ylim(60, 102)
    ax2.tick_params(labelsize=8)
    for x, y in zip(ws, exp):
        ax1.annotate("%.1f" % y, (x, y), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=7.5, color=ACC)
    ax1.grid(color="#e9eef5", zorder=0)
    ax1.set_title("加权 A* 的效率—正确性权衡", fontsize=10, color=INK)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8, frameon=False)
    for s in ("top",):
        ax1.spines[s].set_visible(False)
        ax2.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_tradeoff.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 5 GA 收敛
def fig_ga(d):
    h = d["ga"]["history"]
    gen = [x["gen"] for x in h]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    ax.plot(gen, [x["best"] for x in h], "-", color=GREEN, linewidth=1.8, label="最优适应度")
    ax.plot(gen, [x["mean"] for x in h], "-", color=ACC, linewidth=1.4, label="种群平均适应度")
    ax.fill_between(gen, [x["mean"] for x in h], [x["best"] for x in h], color="#dcebe4", alpha=.6)
    ax.set_xlabel("进化代数", fontsize=9)
    ax.set_ylabel("适应度", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(color="#e9eef5")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_title("遗传算法适应度收敛曲线（%d 代）" % h[-1]["gen"], fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_ga.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 6 权重对比
def fig_weights(d):
    base = d["baseline_weights"]
    lr = d["models"]["lr_weights"]
    ga = d["ga"]["weights"]
    x = range(len(FEATURE_NAMES))
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    w = 0.26
    ax.bar([i - w for i in x], base, w, label="默认权重", color="#b9c6d6")
    ax.bar(list(x), lr, w, label="逻辑回归拟合", color=ACC)
    ax.bar([i + w for i in x], ga, w, label="GA 进化", color=GREEN)
    ax.axhline(0, color="#9aa8b8", linewidth=.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(FEATURE_NAMES, fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", color="#eef2f7")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_ylim(-7.2, 5.4)
    ax.legend(fontsize=7.6, frameon=False, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.02))
    ax.set_title("三种来源的启发式权重对比", fontsize=10, color=INK, pad=14)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_weights.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 7 混淆矩阵
def fig_confusion(d):
    names = ["逻辑回归", "决策树 ID3"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
    for ax, name in zip(axes, names):
        c = d["models"]["metrics"][name]["confusion"]
        mat = [[c["tp"], c["fn"]], [c["fp"], c["tn"]]]
        ax.imshow([[1, 0], [0, 1]], cmap="Blues", alpha=0.0)
        for i in range(2):
            for j in range(2):
                correct = (i == j)
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1,
                                           facecolor="#e8f3ec" if correct else "#fbeaea",
                                           edgecolor="white", linewidth=2))
                ax.text(j, i, str(mat[i][j]), ha="center", va="center", fontsize=13,
                        color=INK, fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["预测正", "预测负"], fontsize=8)
        ax.set_yticklabels(["实际正", "实际负"], fontsize=8)
        ax.set_xticks([-.5, .5, 1.5], minor=True); ax.set_yticks([-.5, .5, 1.5], minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
        m = d["models"]["metrics"][name]
        ax.set_title("%s\nP=%.2f R=%.2f F1=%.2f AUC=%.3f" %
                     (name, m["precision"], m["recall"], m["f1"], m["auc"]), fontsize=8.5)
    fig.suptitle("启发式判别模型在测试查询状态上的混淆矩阵", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(OUT, "fig_confusion.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 8 MCTS 预算
def fig_mcts_budget(d):
    sw = d["mcts_iter_sweep"]
    it = [x["iterations"] for x in sw]
    exp = [x["avg_expanded"] for x in sw]
    hit = [x["hit_rate"] * 100 for x in sw]
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    ax.plot(it, exp, "o-", color=ACC, label="树节点数")
    ax.set_xlabel("迭代预算", fontsize=9); ax.set_ylabel("树节点数", fontsize=9, color=ACC)
    ax.set_xscale("log"); ax.set_xlim(38, 1150)
    ax.set_xticks(it); ax.set_xticklabels([str(i) for i in it], fontsize=8)
    ax.minorticks_off()
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(labelsize=8)
    ax2 = ax.twinx()
    ax2.plot(it, hit, "s--", color=ACC2)
    ax2.set_ylim(60, 102); ax2.set_ylabel("命中率 (%)", fontsize=9, color=ACC2)
    ax2.tick_params(labelsize=8)
    ax.grid(color="#eef2f7")
    ax.set_axisbelow(True)
    ax.set_title("MCTS 迭代预算与搜索代价", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_mcts_budget.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 9 图谱子图
def fig_subgraph():
    kg = build_kg()
    path = ["dev_terminal", "sym_hot", "cause_poorcool", "fix_clean_duct", "role_engineer"]
    rels = ["出现症状", "由…引起", "处置措施", "执行角色"]
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    n = len(path)
    bw, gap = 0.148, 0.055
    x0 = (1.0 - (n * bw + (n - 1) * gap)) / 2
    for i, eid in enumerate(path):
        x = x0 + i * (bw + gap)
        name, etype, _ = kg.entities[eid]
        color = {"设备": "#4f8fd0", "症状": "#c98a2e", "原因": "#b8555a",
                 "措施": "#2e8b6f", "角色": "#4a9d94"}.get(etype, "#8a97a8")
        box(ax, x, 0.40, bw, 0.30, "%s\n%s" % (name, etype), fc="white", ec=color, fs=8.0)
        if i < n - 1:
            arrow(ax, x + bw - 0.004, 0.55, x + bw + gap + 0.004, 0.55, color="#7d8a9b")
            ax.text(x + bw + gap / 2, 0.30, rels[i], ha="center", va="top",
                    fontsize=6.2, color="#5b6a7d")
    ax.text(0.5, 0.90, "一条 4 跳推理路径及其关系约束", ha="center",
            fontsize=9.5, color=INK, fontweight="bold")
    ax.text(0.5, 0.10, "旁支：文档 / 工单 / 厂商实体只进不出，用于检验启发式剪枝能力",
            ha="center", fontsize=7.2, color="#7d8a9b")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_subgraph.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    d = load_results()
    fig_architecture()
    fig_agent_loop()
    fig_subgraph()
    fig_search_compare(d)
    fig_tradeoff(d)
    fig_ga(d)
    fig_weights(d)
    fig_confusion(d)
    fig_mcts_budget(d)
    print("图表已输出到", OUT)
    for f in sorted(os.listdir(OUT)):
        print("  ", f, os.path.getsize(os.path.join(OUT, f)) // 1024, "KB")
