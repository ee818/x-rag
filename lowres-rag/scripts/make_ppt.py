# -*- coding: utf-8 -*-
"""生成课堂报告 PPT（16:9，沿用前几次的版式语言）。

所有数字来自 results/results.json 的 derived 字段，实验一改 PPT 自动同步。

    python scripts/make_ppt.py
"""

import json
import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "docs", "figures")
RES = os.path.join(ROOT, "results", "results.json")
OUT_DIR = r"C:\Users\19630\Desktop\Study\人工智能"
NAME = "人工智能课程报告_第五次_答辩PPT_低资源语言幻觉抑制.pptx"

INK = RGBColor(0x12, 0x30, 0x4A)
BODY = RGBColor(0x25, 0x36, 0x4A)
MUTED = RGBColor(0x6E, 0x82, 0x94)
ACC = RGBColor(0x1C, 0x6F, 0xB8)
ACC2 = RGBColor(0x2E, 0x8B, 0x6F)
WARN = RGBColor(0xC0, 0x50, 0x4D)
LIGHT = RGBColor(0xF2, 0xF6, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "微软雅黑"

W, H = 13.333, 7.5
prs = Presentation()
prs.slide_width = Inches(W)
prs.slide_height = Inches(H)
BLANK = prs.slide_layouts[6]

with open(RES, encoding="utf-8") as f:
    R = json.load(f)
D = R.get("derived", {})


def g(key, default=0.0):
    v = D.get(key, default)
    return default if v is None else v


def pct(x, n=2):
    return ("%." + str(n) + "f%%") % (x * 100)


def sgn(x):
    return "%+.2f" % x


def num(x, n=2):
    return ("%." + str(n) + "f") % x


# ------------------------------------------------------------------ 基础件
def tb(slide, l, t, w, h, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.paragraphs[0].alignment = align
    return tf


def run(p, text, size=18, bold=False, color=BODY, font=FONT):
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.name = font
    r.font.color.rgb = color
    return r


def sup(p, text, size=10.5, color=BODY):
    """真上标：西文字体里的 ⁽ᵗ⁺¹⁾ 这类字符在中文字体下没有字形，会变方框。"""
    r = run(p, text, size, False, color)
    r.font.superscript = True
    return r


def rect(slide, l, t, w, h, color, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(l), Inches(t), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = color
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def header(slide, kicker, title, page=None):
    rect(slide, 0.93, 0.62, 0.075, 0.46, ACC)
    tf = tb(slide, 1.08, 0.50, 11.2, 0.72)
    run(tf.paragraphs[0], kicker, 12, True, ACC)
    p2 = tf.add_paragraph()
    run(p2, title, 27, True, INK)
    if page is not None:
        tf2 = tb(slide, 11.9, 6.86, 0.75, 0.3, align=PP_ALIGN.RIGHT)
        run(tf2.paragraphs[0], "%02d" % page, 11, False, MUTED)


def _split(text):
    out, buf, bold, i = [], "", False, 0
    while i < len(text):
        if text[i:i + 2] == "**":
            if buf:
                out.append((buf, bold))
            buf, bold = "", not bold
            i += 2
        else:
            buf += text[i]
            i += 1
    if buf:
        out.append((buf, bold))
    return out or [(text, False)]


def bullets(slide, items, l=1.08, t=1.62, w=11.2, size=17, gap=10, leading=1.35,
            sub_color=MUTED):
    tf = tb(slide, l, t, w, H - t - 0.75)
    first = True
    for item in items:
        # 允许三种写法：纯字符串、("文本",)、("文本", 层级)，调用点不必句句补齐
        if isinstance(item, (list, tuple)):
            text, level = (item[0], item[1]) if len(item) > 1 else (item[0], 0)
        else:
            text, level = item, 0
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(gap)
        p.line_spacing = leading
        if level == 0:
            run(p, "▪  ", size, True, ACC)
            for seg, bold in _split(text):
                run(p, seg, size, bold, BODY)
        else:
            run(p, "     ", size - 1, False, MUTED)
            for seg, bold in _split(text):
                run(p, seg, size - 1.5, bold, sub_color if not bold else BODY)
    return tf


def picture(slide, path, l, t, maxw, maxh, border=False):
    iw, ih = Image.open(path).size
    scale = min(maxw / iw, maxh / ih)
    w, h = iw * scale, ih * scale
    x = l + (maxw - w) / 2
    pic = slide.shapes.add_picture(path, Inches(x), Inches(t), Inches(w), Inches(h))
    if border:
        pic.line.color.rgb = RGBColor(0xD8, 0xE1, 0xEC)
        pic.line.width = Pt(0.75)
    return pic


def caption_below(slide, text, pic, color=MUTED, size=10.5):
    top = pic.top / 914400.0 + pic.height / 914400.0 + 0.04
    left = pic.left / 914400.0
    width = pic.width / 914400.0
    tf = tb(slide, left, top, width, 0.3, align=PP_ALIGN.CENTER)
    run(tf.paragraphs[0], text, size, False, color)


def kv_strip(slide, items, t=6.35, l=1.08, w=11.2):
    n = len(items)
    gap = 0.12
    cw = (w - gap * (n - 1)) / n
    for i, (k, v) in enumerate(items):
        x = l + i * (cw + gap)
        rect(slide, x, t, cw, 0.68, LIGHT)
        tf = tb(slide, x + 0.08, t + 0.06, cw - 0.16, 0.58, anchor=MSO_ANCHOR.MIDDLE)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run(p, k, 9, False, MUTED)
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.space_before = Pt(1)
        run(p2, v, 13, True, INK)


def table(slide, rows, l, t, w, col_w=None, size=12, head=True, row_h=0.34):
    """rows: [[c1, c2, ...], ...]；col_w 为各列相对宽度。"""
    n_r, n_c = len(rows), len(rows[0])
    shp = slide.shapes.add_table(n_r, n_c, Inches(l), Inches(t), Inches(w),
                                 Inches(row_h * n_r))
    tblx = shp.table
    tblx.first_row = head
    if col_w:
        total = sum(col_w)
        for i, cwv in enumerate(col_w):
            tblx.columns[i].width = Inches(w * cwv / total)
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            c = tblx.cell(i, j)
            c.text = ""
            c.margin_left = Inches(0.06)
            c.margin_right = Inches(0.06)
            c.margin_top = Inches(0.02)
            c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = LIGHT if (i == 0 and head) else WHITE
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            run(p, str(cell), size, i == 0 and head,
                INK if (i == 0 and head) else BODY)
    return shp


def fig(name):
    return os.path.join(FIG, name)


def has(name):
    return os.path.exists(fig(name))


# ================================================================== 1 封面
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, W, 0.16, INK)
rect(s, 0, 0.16, 3.1, 0.05, ACC)
tf = tb(s, 1.05, 1.30, 11.2, 0.4)
run(tf.paragraphs[0], "《人工智能》课程报告 · 第五次", 14, True, ACC)
tf = tb(s, 1.05, 1.78, 11.4, 1.0)
run(tf.paragraphs[0], "面向低资源语言的大模型幻觉抑制", 40, True, INK)
tf = tb(s, 1.05, 2.76, 11.2, 1.3)
p = tf.paragraphs[0]
run(p, "基于对比式检索增强的文本生成方案", 21, False, BODY)
p2 = tf.add_paragraph()
run(p2, "AfriQA 四种非洲语言 · 双语对比编码器 · 句级重排 · 事实一致性校验", 17, True, BODY)
kv_strip(s, [("检索评测", "%d 题 / %d 段" % (g("n_test", 0), g("kb_size", 0))),
             ("生成评测", "%d 题 × 5 种证据" % g("llm_n", 0)),
             ("编码器", "多语言 MiniLM 12L"),
             ("运行环境", "纯 CPU")], t=5.05)
tf = tb(s, 1.05, 6.42, 8.0, 0.4)
run(tf.paragraphs[0], "2026 年 12 月", 13, False, MUTED)

# ================================================================== 2 问题
s = prs.slides.add_slide(BLANK)
header(s, "01　问题", "它不会说「不知道」，它会把问题重写一遍", 2)
bullets(s, [
    "抽样一个 0.5B 参数的指令模型，**不提供任何证据**，直接用低资源语言提问",
    "拒答率只有 **%s%%**——剩下 %s%% 的题目它都「答」了"
    % (g("llm_ab_no", 0), round(100 - g("llm_ab_no", 0), 1)),
    "但给出的「答案」基本是把问题换一种说法重写：语法像那门语言，内容原地打转",
    "这些字符在对应的英文证据里**一个都找不到**，占比 **%s%%**" % g("llm_hal_no", 0),
    "这不是「答错」，是「**答了但没根据**」——幻觉最典型的形态：表面流畅、无法核对",
], t=1.66, size=17, gap=12)
kv_strip(s, [("逐题抽样", "%d 题" % g("llm_n", 0)),
             ("无证据拒答率", "%s%%" % g("llm_ab_no", 0)),
             ("无据幻觉率", "%s%%" % g("llm_hal_no", 0)),
             ("生成器", "Qwen2.5-0.5B")], t=5.95)

# ================================================================== 3 三处断裂
s = prs.slides.add_slide(BLANK)
header(s, "01　问题", "标准 RAG 直接搬过去，会断在三处", 3)
rows = [["断裂处", "具体表现", "本文的实测证据"],
        ["① 词表", "问题与英文文档几乎没有共同词，只剩下专名锚点",
         "BM25 含专名 %s%%，不含专名只有 %s%%" % (g("r1_bm25_ent", 0), g("r1_bm25_noent", 0))],
        ["② 语义空间", "多语言编码器的跨语言对齐在低资源语言上并未建立",
         "zero-shot R@1 仅 %s%%，低于字面匹配的 %s%%" % (g("r1_zero", 0), g("r1_bm25", 0))],
        ["③ 知识库", "小且脏：候选少、容错小，排序稍差就把噪声送进生成器",
         "共 %d 段，约三分之一是无关噪声" % g("kb_size", 0)]]
table(s, rows, 1.08, 1.72, 11.2, col_w=[1.3, 4.6, 3.8], size=12.5, row_h=0.92)
tf = tb(s, 1.08, 5.72, 11.2, 1.0)
p = tf.paragraphs[0]
run(p, "关键观察：", 15, True, ACC)
run(p, "编码器的语义能力并没有坏——同一模型换成英文提问，R@1 就到 %s%%。"
       % g("r1_zero_en", 0), 15, False, BODY)
p2 = tf.add_paragraph()
run(p2, "缺的是低资源语言那一侧到共享空间的映射。", 15, True, INK)

# ================================================================== 4 基线
s = prs.slides.add_slide(BLANK)
header(s, "02　基线", "「用了多语言模型」不等于「对齐已经成立」", 4)
if has("fig_by_lang.png"):
    pic = picture(s, fig("fig_by_lang.png"), 0.98, 1.72, 6.5, 3.4)
    caption_below(s, "图 1　逐语言 Recall@1：零样本稠密检索全线低于 BM25", pic)
bullets(s, [
    "稠密 zero-shot **%s%%** vs 字面匹配 **%s%%**" % (g("r1_zero", 0), g("r1_bm25", 0)),
    "英文提问 **%s%%**，反超单语 BM25 的 %s%%" % (g("r1_zero_en", 0), g("r1_bm25_mono", 0)),
    "**能力在，对齐不在**",
], l=7.75, t=1.90, w=4.6, size=15, gap=10)
kv_strip(s, [("BM25 字面", "%s%%" % g("r1_bm25", 0)),
             ("zero-shot 双塔", "%s%%" % g("r1_zero", 0)),
             ("英文提问", "%s%%" % g("r1_zero_en", 0)),
             ("单语上界", "%s%%" % g("r1_bm25_mono", 0))], t=6.05)

# ================================================================== 5 框架
s = prs.slides.add_slide(BLANK)
header(s, "03　方案", "框架：三处改动，全部落在检索与校验", 5)
if has("fig_pipeline.png"):
    pic = picture(s, fig("fig_pipeline.png"), 0.95, 1.58, 11.4, 3.9)
    caption_below(s, "图 2　问题 + 英文知识库 → 双语对比编码 → 句级重排 → 接地生成 → 一致性校验", pic)
kv_strip(s, [("① 编码器", "可训练"), ("② 重排", "零参数"),
             ("③ 校验", "零参数"), ("单一变量", "其余全固定")], t=6.08)

# ================================================================== 6 编码器
s = prs.slides.add_slide(BLANK)
header(s, "03　方案", "① 双语对比语义编码器：在目标任务上直接学对齐", 6)
bullets(s, [
    "InfoNCE：每个 batch **16 查询 × 48 候选**，温度 0.05",
    ("难负例：微调前双塔 top-30 中非 gold 的前 2 个——随机负例太容易，梯度很快消失", 1),
    "训练对 **%d** 条（豪萨 %d / 约鲁巴 %d / 契维 %d）" % (
        g("train_pairs_all", 0), g("train_pairs_hau", 0), g("train_pairs_yor", 0),
        g("train_pairs_twi", 0)),
    "**斯瓦希里语完全不参与训练**——只出现在评测里，用来检验学到的是对齐还是记住了语言",
    "AdamW lr 3e-5，%d epoch，loss **%.2f → %.2f**" % (
        g("train_epochs", 0), g("train_loss_first", 0), g("train_loss", 0)),
], t=1.66, size=16, gap=11)
kv_strip(s, [("训练对", "%d" % g("train_pairs_all", 0)), ("epoch", "%d" % g("train_epochs", 0)),
             ("最终 loss", "%.2f" % g("train_loss", 0)), ("未见语言", "swa")], t=5.95)

# ================================================================== 7 重排
s = prs.slides.add_slide(BLANK)
header(s, "03　方案", "② 对比式重排：MaxSim 与名次先验融合，而不是替换", 7)
bullets(s, [
    "段落切句 → 逐句编码 → 取问题与该段最相似的**前 3 句**求均值（句级 late interaction）",
    "融合：**score = α/(r+1) + (1−α)·MaxSim**，α = 0.7",
    "先试过直接用 MaxSim 替换一阶段排序——**效果反而变差**",
    ("单句的偶然匹配会把整段顶到前面；名次先验的作用是压住这种抖动", 1),
    "结论：**重排是选择器，不是召回器**——候选集里没有的，它变不出来",
], t=1.66, size=16.5, gap=12)
kv_strip(s, [("句级单元", "18k 句"), ("融合权重 α", "0.7"),
             ("重排深度", "前 50 名"), ("新增参数", "0")], t=5.95)

# ================================================================== 8 校验
s = prs.slides.add_slide(BLANK)
header(s, "03　方案", "③ 事实一致性校验：三步，宁拒勿编", 8)
rows = [["步骤", "判据", "动作"],
        ["字面核对", "答案串是否出现在证据中（归一化后子串匹配）", "命中则放行，并记录支持段数"],
        ["语义核对", "答案与最相关证据句的跨语言相似度 ≥ τ = 0.45", "低于阈值判为证据不相关"],
        ["修正/拒答", "从证据句里按类型规则重抽一个候选", "同实体则替换，否则拒答"]]
table(s, rows, 1.08, 1.72, 11.2, col_w=[1.4, 5.2, 3.8], size=12.5, row_h=0.86)
bullets(s, [
    "全部在推理期完成，**不引入任何参数**，每一步都能人工复核",
    "取向明确：**宁可少答，不可编造**——代价是覆盖率，第 16 页把这对数字一起给",
], t=5.18, size=15.5, gap=8)

# ================================================================== 9 设置
s = prs.slides.add_slide(BLANK)
header(s, "04　实验", "设置：同一知识库、同一批题目、同一生成器", 9)
rows = [["项目", "取值", "说明"],
        ["检索评测", "%d 题 / 4 语言" % g("n_test", 0), "swa / yor / hau / twi，段落级 Recall 与 MRR"],
        ["知识库", "%d 段英文维基" % g("kb_size", 0), "含约三分之一随机混入的噪声"],
        ["检索系统", "7 种配置", "字面 / 稠密 / 融合 / 重排 / 微调 逐层叠加"],
        ["生成评测", "%d 题 × 5 配置" % g("llm_n", 0), "每语言 %d 题，Qwen2.5-0.5B 真实作答" % g("llm_per_lang", 0)],
        ["单变量", "只换「怎么找证据、怎么验证据」", "绝对指标不高，但每个百分点都能归因"]]
table(s, rows, 1.08, 1.72, 11.2, col_w=[1.5, 3.8, 5.2], size=12.5, row_h=0.82)

# ================================================================== 10 检索主结果
s = prs.slides.add_slide(BLANK)
header(s, "04　实验", "检索：微调追上一大步，但没有超过字面匹配", 10)
if has("fig_retrieval.png"):
    pic = picture(s, fig("fig_retrieval.png"), 0.95, 1.58, 11.5, 3.95)
    caption_below(s, "图 3　各检索系统的 Recall@1 / Recall@10（红色虚线为单语上界）", pic)
kv_strip(s, [("BM25 字面", "%s%%" % g("r1_bm25", 0)),
             ("zero-shot", "%s%%" % g("r1_zero", 0)),
             ("对比微调", "%s%%" % g("r1_ft", 0)),
             ("单语上界", "%s%%" % g("r1_bm25_mono", 0))], t=6.05)

# ================================================================== 11 微调的收益与边界
s = prs.slides.add_slide(BLANK)
header(s, "04　实验", "微调补回了 %s 个点，仍未越过基线" % g("d_ft_zero", 0), 11)
rows = [["语言", "训练对", "BM25", "zero-shot", "对比微调", "变化"],
        ["斯瓦希里语（未训练）", g("train_pairs_swa", 0), g("r1_bm25_swa", 0),
         g("r1_zero_swa", 0), g("r1_ft_swa", 0), "%+.2f" % g("d_ft_zero_swa", 0)],
        ["约鲁巴语", g("train_pairs_yor", 0), g("r1_bm25_yor", 0),
         g("r1_zero_yor", 0), g("r1_ft_yor", 0), "%+.2f" % g("d_ft_zero_yor", 0)],
        ["豪萨语", g("train_pairs_hau", 0), g("r1_bm25_hau", 0),
         g("r1_zero_hau", 0), g("r1_ft_hau", 0), "%+.2f" % g("d_ft_zero_hau", 0)],
        ["契维语", g("train_pairs_twi", 0), g("r1_bm25_twi", 0),
         g("r1_zero_twi", 0), g("r1_ft_twi", 0), "%+.2f" % g("d_ft_zero_twi", 0)]]
table(s, rows, 1.08, 1.70, 11.2, col_w=[3.0, 1.2, 1.4, 1.6, 1.6, 1.2], size=12.5, row_h=0.45)
bullets(s, [
    "整体 R@1 **%s → %s**（相对 +%s%%），是全文唯一有量级的改进"
    % (g("r1_zero", 0), g("r1_ft", 0), g("rel_ft_zero", 0)),
    "但仍低于 BM25 的 %s%%（差 %s 个百分点）" % (g("r1_bm25", 0), abs(g("d_ft_bm25", 0))),
    "与 BM25 融合后 %s%%，只高 **%s** 个点——落在噪声里"
    % (g("r1_hybrid_ft", 0), g("d_ft_hybrid_bm25", 0)),
    "**未训练**的斯瓦希里语也涨 %s 个点：提升确实来自跨语言对齐" % g("d_ft_zero_swa", 0),
], t=4.62, size=15, gap=8)

# ================================================================== 12 代价
s = prs.slides.add_slide(BLANK)
header(s, "04　实验", "代价：跨语言涨了，单语能力被吃掉", 12)
bullets(s, [
    "同一个编码器换成英文提问：**%s%% → %s%%**，掉了 **%s** 个百分点" % (
        g("r1_zero_en", 0), g("r1_ft_en", 0), abs(g("d_ft_en_ft", 0))),
    "这是典型的**灾难性遗忘**：拿单语能力换跨语言能力",
    "工程后果很直接：线上两种流量都有的话，要么留两个模型，要么在目标函数里加单语保持项",
    "这类代价在只报告跨语言指标的论文里通常看不到",
], t=1.66, size=17, gap=13)
kv_strip(s, [("英文 R@1（微调前）", "%s%%" % g("r1_zero_en", 0)),
             ("英文 R@1（微调后）", "%s%%" % g("r1_ft_en", 0)),
             ("变化", "%+.2f" % g("d_ft_en_ft", 0)),
             ("跨语言变化", "+%s" % g("d_ft_zero", 0))], t=4.9)

# ================================================================== 13 重排与融合
s = prs.slides.add_slide(BLANK)
header(s, "04　实验", "重排与融合：两次一致的空手而归", 13)
bullets(s, [
    "句级重排：R@1 **%s → %s**，完全不动；R@10 只从 %s 到 %s" % (
        g("r1_ft", 0), g("r1_ft_maxsim", 0), g("r10_ft", 0), g("r10_ft_maxsim", 0)),
    "机制是确定的：α/(r+1) 让第 1 名领先第 2 名 0.35 分，MaxSim 乘 0.3 后最多只贡献 0.18",
    ("**重排只能在前 2 名之后洗牌**，第一名错了它就无能为力", 1),
    "融合：零样本 %s%%（低于 BM25 的 %s%%），微调后 %s%%（高 %s 个点）" % (
        g("r1_hybrid", 0), g("r1_bm25", 0), g("r1_hybrid_ft", 0), g("d_ft_hybrid_bm25", 0)),
    "同一方法同一权重，结论随两路强弱翻转 → **融合是锦上添花，不是雪中送炭**",
], t=1.66, size=16, gap=11)

# ================================================================== 14 轮数消融
s = prs.slides.add_slide(BLANK)
header(s, "04　实验", "训练轮数：增益与遗忘同时发生", 14)
if has("fig_epoch.png"):
    pic = picture(s, fig("fig_epoch.png"), 0.95, 1.62, 11.4, 3.6)
    caption_below(s, "图 4　逐 epoch 检查点：跨语言召回上升，英文召回下降", pic)
bullets(s, [
    "没有验证集，**不拿测试集挑 epoch**：直接报告既定配置（%d epoch）的结果" % g("train_epochs", 0),
    "轮数消融只用来解释过训现象，不用于选型",
], t=5.80, size=14.5, gap=6)

# ================================================================== 15 生成侧
s = prs.slides.add_slide(BLANK)
header(s, "04　实验", "生成：有没有证据是量级差别，证据好不好几乎没差别", 15)
if has("fig_generation.png"):
    pic = picture(s, fig("fig_generation.png"), 0.92, 1.62, 7.7, 3.8)
    caption_below(s, "图 5　五种证据配置下每道题的最终去向（%d 题）" % g("llm_n", 0), pic)
bullets(s, [
    "无证据：**%s%%** 无据幻觉，只有 %s%% 承认不知道" % (g("llm_hal_no", 0), g("llm_ab_no", 0)),
    "给证据：降到 **%s%%–%s%%**" % (g("llm_hal_ft", 0), g("llm_hal_bm25", 0)),
    "但三种证据的可答率是 %s%% / %s%% / %s%%，" % (
        g("llm_evi_bm25", 0), g("llm_evi_zero", 0), g("llm_evi_ft", 0)),
    ("幻觉率却几乎相同——0.5B **用不了更好的证据**", 1),
], l=8.85, t=1.85, w=3.45, size=13, gap=9)
kv_strip(s, [("无证据幻觉", "%s%%" % g("llm_hal_no", 0)),
             ("BM25 证据", "%s%%" % g("llm_hal_bm25", 0)),
             ("微调证据", "%s%%" % g("llm_hal_ft", 0)),
             ("有据但错", "%s%%" % g("llm_mis_ft", 0))], t=6.05)

# ================================================================== 16 校验
s = prs.slides.add_slide(BLANK)
header(s, "04　实验", "校验：幻觉清零了，但错误只是换了类别", 16)
if has("fig_verify.png"):
    pic = picture(s, fig("fig_verify.png"), 0.92, 1.66, 7.7, 3.7)
    caption_below(s, "图 6　校验前后：无据幻觉消失，有据但错扩大（同一批生成，只多一步校验）", pic)
bullets(s, [
    "微调证据：幻觉 **%s%% → %s%%**" % (g("llm_hal_ft", 0), g("llm_hal_post_ft", 0)),
    "但「有据但错」**%s%% → %s%%**" % (g("llm_mis_ft", 0), g("llm_mis_post_ft", 0)),
    "作答率反而升到 %s%%——修正动作在替模型作答" % g("llm_ans_post_ft", 0),
    "zero-shot 那档最险：作答 %s%%、其中 %s%% 是有据但错" % (
        g("llm_ans_post_zero", 0), g("llm_mis_post_zero", 0)),
    "**幻觉率可以被规则清零，这个指标必须与覆盖率同报**",
], l=8.85, t=1.85, w=3.45, size=12.5, gap=7)

# ================================================================== 17 结论
s = prs.slides.add_slide(BLANK)
header(s, "05　结论", "四条可以带走的判断", 17)
bullets(s, [
    "**编码器是唯一有量级收益的部件**：%s%% → %s%%（+%s），代价是单语能力 −%s" % (
        g("r1_zero", 0), g("r1_ft", 0), g("d_ft_zero", 0), abs(g("d_ft_en_ft", 0))),
    "**这笔交易第一轮就完成**：跨语言 +%s，英文 −%s，之后三轮原地踏步" % (
        g("ab_d_native_ep1", 0), abs(g("ab_d_en_ep1", 0))),
    "**后处理天花板由一阶段决定**：重排对 R@1 贡献 0，融合只值零点几个点",
    "**幻觉率能被规则清零**：%s%% → %s%%，代价是有据但错 %s%% → %s%%" % (
        g("llm_hal_ft", 0), g("llm_hal_post_ft", 0), g("llm_mis_ft", 0), g("llm_mis_post_ft", 0)),
    "小知识库 + 问题带专名时，**字面匹配是极强的对手**（%s%% vs %s%%）" % (
        g("r1_bm25", 0), g("r1_ft", 0)),
], t=1.60, size=14.5, gap=9)

# ================================================================== 18 局限
s = prs.slides.add_slide(BLANK)
header(s, "05　结论", "局限与后续", 18)
bullets(s, [
    "生成侧只 %d 题：单个百分点差异无统计意义（95%% 半宽最坏约 ±%s 个点）" % (
        g("llm_n", 0), g("llm_ci", 0)),
    "生成器 0.5B：能说明**相对差异**，不能代表大模型的绝对幻觉率",
    "证据以句窗形式送入（每段 3 句 × 前 2 段）：绝对可答率被低估，配置间比较仍有效",
    "幻觉判定是词项覆盖率启发式，**没有人工标注校准**；校验的修正依赖弱抽取器",
    "后续：更大知识库 / 片段级训练信号 / 目标函数加单语保持项 / 人工校准 200 题",
    "代码、结果与演示见 <code>lowres-rag/</code>，所有数字由 <code>derive.py</code> 从 JSON 生成",
], t=1.60, size=14, gap=9)
tf = tb(s, 1.08, 6.42, 11.2, 0.5)
run(tf.paragraphs[0], "谢谢，请提问。", 18, True, ACC)

os.makedirs(OUT_DIR, exist_ok=True)
out = os.path.join(OUT_DIR, NAME)
prs.save(out)
print("已生成：", out)
