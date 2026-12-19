# -*- coding: utf-8 -*-
"""全部图表。统一版式：宽 7.2 英寸、200 dpi、深蓝主色。"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

INK = "#17304C"
ACCENT = "#1C4E86"
ACCENT2 = "#4A90C2"
WARN = "#B23A2E"
GREEN = "#2E7D5B"
GREY = "#6B7280"
LIGHT = "#EDF2F8"
GRID = "#D7DEE8"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.edgecolor": "#9AA6B5",
    "axes.labelcolor": INK,
    "xtick.color": "#33404F",
    "ytick.color": "#33404F",
    "text.color": INK,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

LABEL_ZH = {"swa": "斯瓦希里语", "yor": "约鲁巴语", "hau": "豪萨语", "twi": "契维语"}


def _load(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _save(fig, name):
    out = FIG / name
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("  ->", out.name)


# --------------------------------------------------------------------- 框架图
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 3.05))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc=LIGHT, ec=ACCENT, tc=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
                                    linewidth=1.0, edgecolor=ec, facecolor=fc))
        ax.text(x + w / 2, y + h - 0.26, title, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color=tc)
        for i, ln in enumerate(lines):
            ax.text(x + w / 2, y + h - 0.60 - i * 0.30, ln, ha="center", va="center",
                    fontsize=7.2, color="#3A4552")

    def arrow(x1, y1, x2, y2, color=ACCENT, style="-|>", lw=1.1):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=9, linewidth=lw, color=color,
                                     shrinkA=2, shrinkB=2))

    # 输入
    box(0.10, 2.55, 1.75, 1.20, "低资源问题", ["斯瓦希里语 / 约鲁巴语", "豪萨语 / 契维语"], fc="#F6F1E7", ec="#B99356")
    box(0.10, 0.55, 1.75, 1.20, "英文知识库", ["%d 段维基段落" % _kb_size(), "含 %d 段噪声" % _noise()], fc="#F6F1E7", ec="#B99356")

    # 编码器
    box(2.35, 1.42, 2.15, 1.55, "① 双语对比编码器", ["共享语义空间", "InfoNCE + 难负例", "3 语训练 + 1 语留出"], fc="#E8F0F9")
    # 检索与重排
    box(4.95, 1.42, 2.05, 1.55, "② 对比式重排", ["句级 late interaction", "MaxSim 与名次先验融合"], fc="#E8F0F9")
    # 生成
    box(7.40, 2.55, 2.35, 1.20, "生成", ["证据条件下作答", "输出短答案"], fc="#EAF4EE", ec=GREEN)
    # 校验
    box(7.40, 0.55, 2.35, 1.20, "③ 一致性校验", ["字面 / 语义核对", "修正，否则拒答"], fc="#F9EAE7", ec=WARN)

    arrow(1.85, 3.10, 2.35, 2.55)
    arrow(1.85, 1.15, 2.35, 1.90)
    arrow(4.50, 2.20, 4.95, 2.20)
    arrow(7.00, 2.30, 7.40, 3.00)
    arrow(8.55, 2.55, 8.55, 1.75)

    ax.text(5.0, 0.12, "全流程只在推理期做取舍：编码器可训练，重排与校验不引入新参数",
            ha="center", fontsize=7.0, color=GREY)
    _save(fig, "fig_pipeline.png")


def _kb_size():
    p = RES / "retrieval.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8")).get("kb_size", 3753)
    return 3753


def _noise():
    """噪声段数直接数知识库里的 is_target 标记，不靠比例估算。"""
    p = ROOT / "data" / "kb.jsonl"
    if p.exists():
        n = 0
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip() and not json.loads(line).get("is_target"):
                n += 1
        return n
    return 1230


# ------------------------------------------------------------------ 检索对比
ORDER = ["bm25_cross", "dense_zero", "dense_zero_maxsim", "hybrid_zero",
         "dense_ft", "dense_ft_maxsim"]
NAME_ZH = {
    "bm25_cross": "跨语言 BM25（字面）",
    "dense_zero": "双语编码器 zero-shot",
    "dense_zero_maxsim": "zero-shot + 句级重排",
    "hybrid_zero": "BM25 + 双塔 融合",
    "dense_ft": "对比微调后",
    "dense_ft_maxsim": "微调 + 句级重排",
    "bm25_mono": "单语 RAG（人工翻译）",
    "swa": "斯瓦希里语", "yor": "约鲁巴语", "hau": "豪萨语", "twi": "契维语",
}


def _retr_summary():
    """合并零样本与微调两轮检索结果：*_ft 键来自 retrieval_ft.json，其余来自 retrieval.json。"""
    out = {}
    for fn in ("retrieval.json", "retrieval_ft.json"):
        for k, v in _load(fn).get("summary", {}).items():
            out.setdefault(k, v)
    return out


def fig_retrieval():
    d = _retr_summary()
    rows = [(k, d[k]) for k in ORDER if k in d]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.2, 0.52 * len(rows) + 1.0))
    y = np.arange(len(rows))[::-1]
    r1 = [v["recall@1"] for _, v in rows]
    r10 = [v["recall@10"] for _, v in rows]
    ax.barh(y + 0.18, r10, height=0.34, color="#C9D8E9", label="Recall@10", zorder=2)
    ax.barh(y - 0.18, r1, height=0.34, color=ACCENT, label="Recall@1", zorder=2)
    for yy, a, b in zip(y, r1, r10):
        ax.text(a + 1.2, yy - 0.18, "%.1f" % a, va="center", fontsize=7.6, color=ACCENT, fontweight="bold")
        ax.text(b + 1.2, yy + 0.18, "%.1f" % b, va="center", fontsize=7.0, color="#5A7391")
    mono = d.get("bm25_mono", {}).get("recall@1")
    if mono:
        ax.axvline(mono, color=WARN, linestyle=(0, (4, 3)), linewidth=1.0, zorder=3)
        ax.text(mono - 0.8, len(rows) - 0.42, "单语上界 %.1f" % mono, ha="right",
                fontsize=7.0, color=WARN)
    ax.set_yticks(y)
    ax.set_yticklabels([NAME_ZH.get(k, k) for k, _ in rows], fontsize=8.4)
    ax.set_xlim(0, max(r10) * 1.14)
    ax.set_xlabel("检索命中率（%）", fontsize=8.6)
    ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.4, frameon=False, ncol=2, loc="lower center",
              bbox_to_anchor=(0.5, -0.30))
    _save(fig, "fig_retrieval.png")


def fig_by_lang():
    d = _retr_summary()
    systems = [k for k in ("bm25_cross", "dense_zero", "dense_ft") if k in d]
    if not systems:
        return
    langs = ["swa", "yor", "hau", "twi"]
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    w = 0.8 / len(systems)
    xs = np.arange(len(langs))
    colors = {"bm25_cross": "#9DB4CC", "dense_zero": "#C9A227", "dense_ft": ACCENT}
    for i, s in enumerate(systems):
        vals = [d[s].get("by_lang", {}).get(l, {}).get("recall@1", 0) for l in langs]
        pos = xs - 0.4 + w / 2 + i * w
        ax.bar(pos, vals, width=w * 0.9, color=colors.get(s, ACCENT), label=NAME_ZH.get(s, s), zorder=2)
        for p, v in zip(pos, vals):
            ax.text(p, v + 0.8, "%.1f" % v, ha="center", fontsize=6.8, color="#33404F")
    ax.set_xticks(xs)
    ax.set_xticklabels([LABEL_ZH[l] for l in langs], fontsize=8.6)
    ax.set_ylabel("Recall@1（%）", fontsize=8.4)
    ax.set_ylim(0, max(70, ax.get_ylim()[1] * 1.1))
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.2, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    _save(fig, "fig_by_lang.png")


# ------------------------------------------------------------------ 生成结果
LLM_ORDER = ["llm_no_rag", "llm_rag_bm25", "llm_rag_zero", "llm_rag_ft", "llm_rag_ft_maxsim"]
LLM_ZH = {"llm_no_rag": "原生 LLM（无证据）", "llm_rag_bm25": "RAG：跨语言 BM25",
          "llm_rag_zero": "RAG：zero-shot 编码器", "llm_rag_ft": "RAG：对比微调",
          "llm_rag_ft_maxsim": "RAG：微调 + 重排"}


def fig_generation():
    d = _load("llm_eval.json").get("summary", {})
    rows = [(k, d[k]) for k in LLM_ORDER if k in d]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.2, 0.56 * len(rows) + 0.9))
    y = np.arange(len(rows))[::-1]
    corr = [v["all"].get("EM", 0) for _, v in rows]
    mis = [v["all"].get("misgrounded", 0) for _, v in rows]
    hal = [v["all"].get("hallucinated", 0) for _, v in rows]
    ab = [v["all"].get("abstain", 0) for _, v in rows]
    ax.barh(y, corr, color=GREEN, label="答对", zorder=2)
    ax.barh(y, mis, left=corr, color="#D9A441", label="有据但答错", zorder=2)
    ax.barh(y, hal, left=np.array(corr) + np.array(mis), color=WARN, label="无据幻觉", zorder=2)
    ax.barh(y, ab, left=np.array(corr) + np.array(mis) + np.array(hal), color="#CFD6DF",
            label="拒答", zorder=2)
    for yy, a, b, c in zip(y, corr, mis, hal):
        if a >= 3:
            ax.text(a / 2, yy, "%.1f" % a, ha="center", va="center", fontsize=7.2,
                    color="white", fontweight="bold")
        if c >= 3:
            ax.text(a + b + c / 2, yy, "%.1f" % c, ha="center", va="center", fontsize=7.0,
                    color="white")
    ax.set_yticks(y)
    ax.set_yticklabels([LLM_ZH.get(k, k) for k, _ in rows], fontsize=8.2)
    ax.set_xlim(0, 100)
    ax.set_xlabel("占全部题目的比例（%）", fontsize=8.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.2, frameon=False, ncol=4, loc="lower center",
              bbox_to_anchor=(0.5, -0.32))
    _save(fig, "fig_generation.png")


def fig_verify():
    """校验前后：无据幻觉消失、有据但错扩大（同一批生成结果，只多一步校验）。"""
    d = _load("llm_eval.json").get("summary", {})
    keys = [k for k in ("llm_rag_bm25", "llm_rag_zero", "llm_rag_ft") if k in d]
    if not keys:
        return
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    w = 0.34
    xs = np.arange(len(keys))
    pre_h = [d[k]["all"].get("hallucinated", 0) for k in keys]
    pre_m = [d[k]["all"].get("misgrounded", 0) for k in keys]
    post_h = [d[k]["all"].get("hallucinated_post", 0) for k in keys]
    post_m = [d[k]["all"].get("misgrounded_post", 0) for k in keys]
    ax.bar(xs - w / 2, pre_h, width=w, color=WARN, label="无据幻觉", zorder=2)
    ax.bar(xs - w / 2, pre_m, width=w, bottom=pre_h, color="#D9A441",
           label="有据但错", zorder=2)
    ax.bar(xs + w / 2, post_h, width=w, color="#E7B9B2", label="无据幻觉（校验后）", zorder=2)
    ax.bar(xs + w / 2, post_m, width=w, bottom=post_h, color="#EDC983",
           label="有据但错（校验后）", zorder=2)
    for x, a, b, c, e in zip(xs, pre_h, pre_m, post_h, post_m):
        ax.text(x - w / 2, a + b + 1.6, "%.1f" % (a + b), ha="center", fontsize=7.2,
                color="#7A3B33", fontweight="bold")
        ax.text(x + w / 2, c + e + 1.6, "%.1f" % (c + e), ha="center", fontsize=7.2,
                color="#7A6A2C", fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([LLM_ZH.get(k, k).replace("RAG：", "") for k in keys], fontsize=8.4)
    ax.set_ylabel("占全部题目的比例（%）", fontsize=8.4)
    pre_tot = np.array(pre_h) + np.array(pre_m)
    post_tot = np.array(post_h) + np.array(post_m)
    ax.set_ylim(0, float(max(pre_tot.max(), post_tot.max())) * 1.18)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=7.0, frameon=False, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, 1.16))
    _save(fig, "fig_verify.png")


def fig_curve():
    p = RES / "_train.log"
    if not p.exists():
        return
    steps, losses = [], []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.search(r"step (\d+)/\d+\s+loss ([\d.]+)", line)
        if m:
            steps.append(int(m.group(1)))
            losses.append(float(m.group(2)))
    if len(steps) < 3:
        return
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    ax.plot(steps, losses, color=ACCENT, linewidth=1.1)
    ax.set_xlabel("训练步数（batch 内 16 查询 × 48 候选）", fontsize=8.4)
    ax.set_ylabel("InfoNCE 损失", fontsize=8.4)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    _save(fig, "fig_curve.png")


def fig_epoch():
    """训练轮数消融：跨语言召回与英文召回的两条曲线。"""
    d = _load("epoch_ablation.json")
    if not d:
        return
    names = ["base"] + ["ep%d" % i for i in range(1, 6) if "ep%d" % i in d]
    names += ["ep5(final)"] if "ep5(final)" in d else []
    xs = list(range(len(names)))
    nat = [d[n]["native"]["recall@1"] for n in names]
    eng = [d[n]["english"]["recall@1"] for n in names]
    fig, ax = plt.subplots(figsize=(7.2, 2.55))
    ax.plot(xs, nat, color=ACCENT, marker="o", markersize=3.6, linewidth=1.3,
            label="低资源语言提问（跨语言检索）")
    ax.plot(xs, eng, color=GREY, marker="s", markersize=3.4, linewidth=1.3,
            label="英文提问（单语检索）")
    for x, a, b in zip(xs, nat, eng):
        ax.annotate("%.1f" % a, (x, a), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=7.0, color=ACCENT)
        ax.annotate("%.1f" % b, (x, b), textcoords="offset points", xytext=(0, -11),
                    ha="center", fontsize=7.0, color=GREY)
    ax.set_xticks(xs)
    ax.set_xticklabels(["未微调"] + [n.replace("ep5(final)", "ep5") for n in names[1:]],
                       fontsize=8.0)
    ax.set_xlabel("训练轮数（每个 epoch 各存一个检查点）", fontsize=8.4)
    ax.set_ylabel("Recall@1（%）", fontsize=8.4)
    ax.set_ylim(0, max(max(nat), max(eng)) * 1.22)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=7.6, frameon=False, loc="lower right")
    _save(fig, "fig_epoch.png")


def fig_hal_lang():
    """生成侧：逐语言、逐证据配置的无据幻觉率。"""
    d = _load("llm_eval.json").get("summary", {})
    # 微调与「微调 + 重排」的证据 top-2 完全一致，画在一起只是重复，故剔掉后者
    keys = [k for k in ("llm_no_rag", "llm_rag_bm25", "llm_rag_zero",
                        "llm_rag_ft") if k in d]
    if not keys:
        return
    langs = [l for l in ("swa", "yor", "hau", "twi")
             if any(l in d[k].get("by_lang", {}) for k in keys)]
    if not langs:
        return
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    w = 0.8 / len(keys)
    xs = np.arange(len(langs))
    colors = ["#B9C2CE", "#C7862F", "#6E8BA8", ACCENT]
    for i, k in enumerate(keys):
        vals = [d[k].get("by_lang", {}).get(l, {}).get("hallucinated", 0) for l in langs]
        ax.bar(xs + (i - (len(keys) - 1) / 2) * w, vals, width=w * 0.92,
               color=colors[i % len(colors)],
               label=(d[k].get("label") or k).replace("RAG：", "").replace("普通 ", ""),
               zorder=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([NAME_ZH.get(l, l) for l in langs], fontsize=8.4)
    ax.set_ylabel("无据幻觉率（%）", fontsize=8.4)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    labels_ = [(d[k].get("label") or k).replace("RAG：", "").replace("普通 ", "") for k in keys]
    ax.legend(ax.containers, labels_, fontsize=7.0, frameon=False, ncol=4,
              loc="upper center", bbox_to_anchor=(0.5, 1.15))
    _save(fig, "fig_hal_lang.png")


if __name__ == "__main__":
    fig_pipeline()
    fig_retrieval()
    fig_by_lang()
    fig_generation()
    fig_verify()
    fig_curve()
    fig_epoch()
    fig_hal_lang()
