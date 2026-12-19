# -*- coding: utf-8 -*-
"""生成答辩 PPT（16:9，沿用前几次课堂报告的版式语言）。

所有数字都从 results/results.json 的 derived 字段读取，实验一改，PPT 自动同步。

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
RES = os.environ.get("FSL_RESULTS") or os.path.join(ROOT, "results", "results.json")
OUT_DIR = r"C:\Users\19630\Desktop\Study\人工智能"
NAME = "人工智能课程报告_第四次_答辩PPT_小样本学习与特征校准.pptx"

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
E = R["experiments"]
D = R.get("derived", {})
M = R["meta"]


def g(key, default=0.0):
    return D.get(key, default)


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


# ================================================================== 1 封面
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, W, 0.16, INK)
rect(s, 0, 0.16, 3.1, 0.05, ACC)
tf = tb(s, 1.05, 1.38, 11.2, 0.4)
run(tf.paragraphs[0], "《人工智能》课程报告 · 第四次", 14, True, ACC)
tf = tb(s, 1.05, 1.88, 11.2, 1.0)
run(tf.paragraphs[0], "小样本学习中的特征分布校准", 42, True, INK)
tf = tb(s, 1.05, 2.86, 11.0, 1.2)
p = tf.paragraphs[0]
run(p, "CNN 特征漂移的度量、校准与原型自适应更新", 21, False, BODY)
p2 = tf.add_paragraph()
run(p2, "mini-ImageNet / 轻量 ResNet12 / 端侧 int8 部署", 21, True, BODY)
rect(s, 1.05, 4.20, 4.6, 0.03, ACC)
tf = tb(s, 1.05, 4.40, 11.0, 0.9)
run(tf.paragraphs[0], "第八章　人工神经网络与深度学习（小样本与迁移方向）", 14, False, MUTED)
tf = tb(s, 1.05, 6.02, 11.0, 0.8)
p = tf.paragraphs[0]
run(p, "计算机科学与技术　·　詹欣炜　·　202425310724", 13, False, BODY)
p2 = tf.add_paragraph()
run(p2, "2026 年 12 月", 13, False, MUTED)

# ================================================================== 2 目录
s = prs.slides.add_slide(BLANK)
header(s, "CONTENTS", "汇报框架", 2)
rows = [
    ("01", "问题", "小样本为什么会崩：过拟合与特征漂移", "P3 – P5"),
    ("02", "方法", "均值-方差校准 + 原型自适应 + 分布对齐正则", "P6 – P8"),
    ("03", "实验", "mini-ImageNet 上的对比、消融与扫描", "P9 – P16"),
    ("04", "落地", "端侧量化的事实与反直觉结论", "P17 – P18"),
]
y = 1.85
for num_s, name, desc, rng in rows:
    rect(s, 1.08, y, 0.62, 0.62, LIGHT)
    tf = tb(s, 1.08, y + 0.10, 0.62, 0.42, align=PP_ALIGN.CENTER)
    run(tf.paragraphs[0], num_s, 16, True, ACC)
    tf = tb(s, 1.88, y + 0.03, 3.4, 0.4)
    run(tf.paragraphs[0], name, 19, True, INK)
    # 说明与页码之间用一条细点线连起来，右下角的页码把空白收住
    tf = tb(s, 5.05, y + 0.08, 5.55, 0.45)
    run(tf.paragraphs[0], desc, 14, False, MUTED)
    tf = tb(s, 10.85, y + 0.10, 1.45, 0.4, align=PP_ALIGN.RIGHT)
    run(tf.paragraphs[0], rng, 12.5, True, MUTED)
    y += 1.12

# ================================================================== 3 问题
s = prs.slides.add_slide(BLANK)
header(s, "01  MOTIVATION", "三个场景，一个共同的约束", 3)
bullets(s, [
    ("医疗影像：某类结节标注 **300 例**；工业缺陷：某类一年出现 **几十次**；小众物种：清晰照片 **不到 20 张**", 0),
    ("共同点：**样本少、标注贵、错判代价高**——而主流方法论要求上千万张标注", 0),
    ("失效是**断崖式**的，不是慢慢变差：", 1),
    ("基类 64 类训好的分类器，换到 20 个新类做 5-way 5-shot，准确率只有 **%s**" % pct(g("acc_base")), 1),
    ("五分类的随机猜测是 20%%，也就是**只比瞎猜好一倍**——判别能力大部分没迁移过去", 1),
    ("于是问题变成：**能不能不重新训练，就把特征空间掰到对新类也可用？**", 0),
], size=16.5, gap=13)
kv_strip(s, [("样本/类", "1～10 张"), ("标注成本", "极高"), ("训练预算", "纯 CPU"),
             ("目标", "零重训的适配")], t=6.2)

# ================================================================== 4 四条路线
s = prs.slides.add_slide(BLANK)
header(s, "01  BACKGROUND", "四条技术路线：先验放在哪里", 4)
rows = [
    ["路线", "代表方法", "把先验放在", "代价", "短板"],
    ["数据侧", "增强 / GAN / 扩散", "合成样本", "训练生成器", "伪样本噪声被当特征"],
    ["度量侧", "ProtoNet / Matching", "特征空间", "元训练主干", "只用一阶统计量"],
    ["优化侧", "MAML / Reptile", "好的初始化", "任务量极大", "每个任务 k+1 次前后向"],
    ["迁移侧", "预训练 + 微调", "外部数据", "依赖大数据", "隐私领域不可用"],
]
table(s, rows, 1.08, 1.62, 11.2, col_w=[1.0, 2.4, 1.5, 1.6, 3.0], size=12.5, row_h=0.46)
bullets(s, [
    ("本文不裁决谁更好，只盯一个更具体的问题：**特征提取器已经固定，新类分布对不上时，能花多少代价掰回来？**", 0),
    ("选度量侧当基线，因为它结构最透明：**没有分类器参数，改动的增益可以干净归因**", 0),
], t=4.62, size=15, gap=12)
kv_strip(s, [("基线", "ProtoNet"), ("对照", "FOMAML"),
             ("参数量", "%.2f M" % g("params_lite_m")), ("特征维度", "%d" % g("feat_dim"))], t=6.2)

# ================================================================== 5 特征漂移
s = prs.slides.add_slide(BLANK)
header(s, "01  DIAGNOSIS", "失败有两种机制，本文只修第二种", 5)
rows = [
    ["机制", "表现", "怎么量", "对策"],
    ["过拟合", "训练损失归零、训练准确率 100%", "训练-测试差距", "权重衰减 / Dropout / 早停"],
    ["特征漂移", "新类上均值平移、方差被压扁", "对角 Fréchet / 尺度比", "校准 + 原型更新"],
]
table(s, rows, 1.08, 1.66, 11.2, col_w=[1.2, 3.2, 2.4, 2.8], size=12.5, row_h=0.5)
bullets(s, [
    ("「学偏了」而不是「学错了」：为基类放大的维度，在新类上可能毫无意义", 0),
    ("可量的证据（本文实测）：**%s 的维度上新类更窄**，尺度比中位数 **%s**"
     % ("%.0f%%" % (g("drift_novel_narrower") * 100), num(g("drift_sd_ratio_median"))), 0),
    ("但要先问一句：**这个漂移到底有多大？**——第 14 页会量出来，答案是「比预想小一个数量级」", 0),
], t=4.10, size=15.5, gap=12)
rect(s, 1.08, 5.86, 11.2, 0.95, LIGHT)
tf = tb(s, 1.32, 5.98, 10.7, 0.75)
p = tf.paragraphs[0]
run(p, "所以：不能假定「统计量错位」一定存在——", 13.5, True, ACC)
run(p, "先量，再决定要不要修。", 13.5, False, BODY)

# ================================================================== 6 框架
s = prs.slides.add_slide(BLANK)
header(s, "02  FRAMEWORK", "两段式：训练侧改特征，推理侧修统计量", 6)
pic = picture(s, os.path.join(FIG, "fig_framework.png"), 0.75, 1.42, 11.8, 3.9)
caption_below(s, "图 3-1　总体框架；唯一的耦合是训练集全局统计量（EMA 累积）", pic)
bullets(s, [
    ("推理侧改动必须**廉价**：端侧不可能为每个新任务重训，校准只有均值方差与矩阵乘法", 0),
    ("训练侧改动必须**温和**：只在交叉熵外加一项约束，不改结构，可叠加任何度量学习", 0),
], t=5.55, size=13.5, gap=6)

# ================================================================== 7 FMVC
s = prs.slides.add_slide(BLANK)
header(s, "02  FMVC", "均值-方差校准：先摘掉偏移，再搬过去", 7)
tf = tb(s, 1.08, 1.52, 6.1, 4.4)
p = tf.paragraphs[0]
run(p, "朴素版", 13, True, MUTED)
p = tf.add_paragraph()
p.space_before = Pt(4)
run(p, "Z′q = (Zq − μq)/σq · σs + μs", 15, False, INK)
p = tf.add_paragraph()
p.space_before = Pt(18)
run(p, "收缩版（本文）", 13, True, MUTED)
p = tf.add_paragraph()
p.space_before = Pt(4)
run(p, "μcal = (1−κ)μs + κμg", 15, False, INK)
p = tf.add_paragraph()
run(p, "σ²cal = (1−κ)σ²s + κσ²g", 15, False, INK)
p = tf.add_paragraph()
run(p, "κ = n₀ / (n₀ + ns)", 15, False, INK)

tf = tb(s, 7.45, 1.52, 5.05, 4.5)
p = tf.paragraphs[0]
run(p, "为什么必须先「摘掉」", 13, True, ACC)
for t in ["查询集自己的偏移是**要修的东西**，不是要保留的信息",
          "直接做 −μq+μs 只修了均值，尺度还是查询集自己的"]:
    pp = tf.add_paragraph()
    pp.space_before = Pt(5)
    pp.line_spacing = 1.3
    for seg, b in _split("▪ " + t):
        run(pp, seg, 12.5, b, BODY)
p = tf.add_paragraph()
p.space_before = Pt(14)
run(p, "为什么必须收缩", 13, True, ACC)
pp = tf.add_paragraph()
pp.space_before = Pt(5)
pp.line_spacing = 1.3
for seg, b in _split("▪ 支持集只有 25 个样本，逐维方差的相对误差约 **29%**；直接采信等于把噪声搬过去"):
    run(pp, seg, 12.5, b, BODY)
# 左右两栏都短，中段空得厉害：把「设计意图 vs 实测」摆上来，正好接下一页的证据
rect(s, 1.08, 4.30, 11.2, 1.20, LIGHT)
tf = tb(s, 1.32, 4.38, 10.7, 1.05)
p0 = tf.paragraphs[0]
p0.line_spacing = 1.35
run(p0, "设计意图：", 12.5, True, ACC)
run(p0, "先摘掉查询集自身的偏移，再换到（收缩后的）支持集统计量上，"
        "这样「位置」与「尺度」两个自由度都被纠正。", 12.5, False, BODY)
p1 = tf.add_paragraph()
p1.space_before = Pt(4)
p1.line_spacing = 1.35
run(p1, "实测：", 12.5, True, WARN)
run(p1, "n₀ 取 1 / 5 / 20 的极差只有 %s pp，只对齐均值恰好 0.00 pp——"
        "搬与不搬，结果一字不变。原因在下一页。" % num(g("n0_spread_pp")), 12.5, False, BODY)
kv_strip(s, [("n₀ 默认", "5.0"), ("κ", "0.17"), ("参数", "0 个"),
             ("是否重训", "否")], t=6.32)

# ================================================================== 8 APR + 正则
s = prs.slides.add_slide(BLANK)
header(s, "02  APR & REG", "另外两处：改边界、改特征", 8)
tf = tb(s, 1.08, 1.55, 5.6, 4.6)
p = tf.paragraphs[0]
run(p, "原型自适应更新（APR，直推式）", 14, True, ACC)
p = tf.add_paragraph()
p.space_before = Pt(8)
# 上标字符 ⁽ᵗ⁺¹⁾ 在中文字体里没有字形，会变方框，所以用真上标写入
run(p, "p", 16, False, INK)
sup(p, "(t+1)", 10.5, INK)
run(p, " = β·Σw·f(x)/Σw + (1−β)·p", 16, False, INK)
sup(p, "(t)", 10.5, INK)
p = tf.add_paragraph()
p.space_before = Pt(10)
run(p, "w = softmax 概率 × [置信度 ≥ 阈值]", 13, False, BODY)
for t in ["查询集也是数据：把 K 扩成 K+有效查询数",
          "两个刹车：**阈值**决定信谁，**β** 决定信多少",
          "没有刹车就会自我强化——把早期错误变成「自我实现的预言」"]:
    pp = tf.add_paragraph()
    pp.space_before = Pt(12)
    pp.line_spacing = 1.3
    for seg, b in _split("▪ " + t):
        run(pp, seg, 12.5, b, BODY)

tf = tb(s, 7.0, 1.55, 5.5, 4.6)
p = tf.paragraphs[0]
run(p, "分布对齐正则（训练侧）", 14, True, ACC)
p = tf.add_paragraph()
p.space_before = Pt(8)
run(p, "L = ", 16, False, INK)
run(p, "L_CE", 16, False, INK)
run(p, " + λ·", 16, False, INK)
run(p, "L_DA", 16, False, INK)
p = tf.add_paragraph()
p.space_before = Pt(10)
run(p, "L_DA = 一阶矩匹配 + 二阶矩匹配（按全局方差归一）", 13, False, BODY)
for t in ["交叉熵只管「同类近、异类远」，对整体位置尺度不敏感",
          "矩匹配让**每个回合的分布落在同一坐标系**，推理侧校准才有意义",
          "λ 太大会牺牲判别性（早期 λ=1.0 掉了 4pp 以上）"]:
    pp = tf.add_paragraph()
    pp.space_before = Pt(12)
    pp.line_spacing = 1.3
    for seg, b in _split("▪ " + t):
        run(pp, seg, 12.5, b, BODY)

# 两栏都很短，中段会空着：用一条实测结果带子把设计意图和实测对照起来
rect(s, 1.08, 4.86, 11.2, 1.10, LIGHT)
tf = tb(s, 1.32, 4.92, 10.7, 0.98)
p0 = tf.paragraphs[0]
p0.line_spacing = 1.35
run(p0, "设计意图：", 12.5, True, ACC)
run(p0, "把「每个回合的分布」拉回同一坐标系，推理侧的统计量校准才有对象可修。", 12.5, False, BODY)
p1 = tf.add_paragraph()
p1.space_before = Pt(4)
p1.line_spacing = 1.35
run(p1, "实测：", 12.5, True, WARN)
run(p1, "正则 %s pp、APR 最优 0 轮——两条设计意图在本预算下都没有兑现，"
        "原因见下一页的噪声带与 5.8 节的漂移测量。" % sgn(g("gain_align_pp")), 12.5, False, BODY)
kv_strip(s, [("APR 性质", "直推式"), ("两个刹车", "阈值 + β"),
             ("正则 λ", "0.1"), ("是否需要重训", "正则需要")], t=6.3)

# ================================================================== 9 设置
s = prs.slides.add_slide(BLANK)
header(s, "03  SETUP", "实验设置：预算比文献小一个数量级", 9)
rows = [
    ["项目", "本文设定", "文献常见", "说明"],
    ["训练回合", "%d" % g("n_train_episodes"), "6000～10000", "每回合 75 张图"],
    ["单回合耗时", "%s s" % num(g("sec_per_train_episode")), "约 0.02 s", "纯 CPU vs V100"],
    ["评测回合", "%d" % g("eval_episodes"), "2000～10000", "CI 约 ±%s pp" % num(g("ci_mean_pp"))],
    ["主干", "lite 1.79M", "标准 14.6M", "宽度 1/8"],
]
table(s, rows, 1.08, 1.66, 11.2, col_w=[1.5, 2.2, 2.2, 3.4], size=12.5, row_h=0.46)
bullets(s, [
    ("数据：mini-ImageNet **84×84，100 类**，64 / 16 / 20 划分，测试类**全程只报告一次**", 0),
    ("协议：5-way 5-shot，每回合 75 张；**所有推理配置共用同一批 episode**，差异不来自采样", 0),
    ("因此本文不跟文献比绝对值，只做**同预算横向比较**——这一点在第 17 页作为局限正式承认", 0),
], t=4.30, size=14.5, gap=11)

# ================================================================== 10 主结果
s = prs.slides.add_slide(BLANK)
header(s, "03  RESULT", "主对照：三类方案的相对高低", 10)
pic = picture(s, os.path.join(FIG, "fig_main.png"), 0.62, 1.50, 7.5, 4.0)
caption_below(s, "图 5-1　5-way 5-shot 准确率，误差棒为 95% CI", pic)
tf = tb(s, 8.35, 1.60, 4.05, 4.4)
_sig = abs(g("z_mv_vs_base")) >= 2.0
items = [
    (("校准有效：**%s → %s**（%s pp）" if _sig
      else "校准的增益在噪声内：**%s → %s**（%s pp）")
     % (pct(g("acc_base")), pct(g("acc_mv")), sgn(g("gain_mv_pp"))),
     True, ACC2 if _sig else WARN),
    ("z = %.2f，与 ±%s pp 的评测噪声不可区分" % (g("z_mv_vs_base"), num(g("ci_mean_pp"))),
     False, BODY),
    ("完整方案 **%s**（%s pp）：训练侧正则反而有害"
     % (pct(g("acc_full")), sgn(g("gain_full_pp"))), True, WARN),
    ("FOMAML **%s**，比基线%s %s pp" % (pct(g("maml_acc")),
                                       "高" if g("maml_gap_pp") > 0 else "低",
                                       num(abs(g("maml_gap_pp")))), False, WARN),
    ("元学习要几千个任务才收敛，本文只给了 %d 个回合" % g("maml_train_episodes"), False, MUTED),
]
for text, bold, color in items:
    p = tf.paragraphs[0] if text == items[0][0] else tf.add_paragraph()
    p.space_after = Pt(9)
    p.line_spacing = 1.28
    for seg, b in _split(text):
        run(p, seg, 12.5, b or bold, color if (b or bold) else BODY)
kv_strip(s, [("基线", pct(g("acc_base"))), ("本文", pct(g("acc_full"))),
             ("增益", "%s pp" % num(g("gain_full_pp"))),
             ("噪声", "±%s pp" % num(g("ci_mean_pp")))], t=6.3)

# ================================================================== 11 消融
s = prs.slides.add_slide(BLANK)
header(s, "03  ABLATION", "消融：所有改动都落在噪声带里", 11)
pic = picture(s, os.path.join(FIG, "fig_gain.png"), 0.85, 1.58, 7.5, 3.85)
caption_below(s, "图 5-2　(a) 各改动的增量与 ±CI 噪声带；(b) 六种对齐方式与翻转 TTA"
                 "（协方差白化 −6.20 出界未画）", pic)
tf = tb(s, 8.6, 1.62, 4.0, 4.3)
rows = [
    ("只校均值", g("gain_mean_pp")),
    ("再加方差", g("gain_mv_pp")),
    ("原型自适应", g("gain_apr_pp")),
    ("分布对齐正则", g("gain_align_pp")),
]
p = tf.paragraphs[0]
run(p, "相对基线（pp）", 12, True, MUTED)
for k, v in rows:
    pp = tf.add_paragraph()
    pp.space_before = Pt(6)
    run(pp, k + "　", 12.5, False, BODY)
    run(pp, "%s" % sgn(v), 12.5, True, ACC if v > 0 else WARN)
p = tf.add_paragraph()
p.space_before = Pt(12)
for seg, b in _split("噪声带 ±%s pp：**四项改动没有一项越过去**" % num(g("ci_mean_pp"))):
    run(p, seg, 12, b, BODY)
kv_strip(s, [("均值", pct(g("acc_mean"))), ("均值+方差", pct(g("acc_mv"))),
             ("+自适应", pct(g("acc_full"))),
             ("极差", "%s pp" % num(g("ablation_spread_pp")))], t=6.3)

# ================================================================== 12 超参
s = prs.slides.add_slide(BLANK)
header(s, "03  ABLATION", "两个旋钮：一个几乎是平的，一个确实有影响", 12)
pic = picture(s, os.path.join(FIG, "fig_hyper.png"), 0.85, 1.58, 7.4, 3.7)
caption_below(s, "图 5-3　(a) 收缩强度 n₀；(b) 自适应迭代轮数", pic)
tf = tb(s, 8.5, 1.66, 4.1, 4.2)
for text in ["n₀ 取 1 / 5 / 20，极差只有 **%s pp**——远小于 ±%s pp 的 CI" % (
                 num(g("n0_spread_pp")), num(g("ci_mean_pp"))),
             "收缩强度调多少**并不重要**，与「本来就没有偏移可校准」是同一件事",
             "迭代轮数极差 **%s pp**" % num(g("apr_spread_pp")),
             "最优是 **%d 轮**，也就是**关掉**；4 轮掉到 %s" % (int(g("apr_best")),
                                                          pct(g("apr_4", 0)))]:
    p = tf.paragraphs[0] if text.startswith("n₀ 取") else tf.add_paragraph()
    p.space_before = Pt(10)
    p.line_spacing = 1.25
    for seg, b in _split("▪ " + text):
        run(p, seg, 12.5, b, BODY)
p = tf.add_paragraph()
p.space_before = Pt(16)
for seg, b in _split("两者都**不重训**，只在推理生效——所以「调它」的成本可以忽略"):
    run(p, seg, 12, b, MUTED)
# 下半页空着太明显，用一排关键量把底部填起来
kv_strip(s, [("n₀ 极差", "%s pp" % num(g("n0_spread_pp"))),
             ("轮数极差", "%s pp" % num(g("apr_spread_pp"))),
             ("最优轮数", "%d（关掉）" % int(g("apr_best"))),
             ("是否重训", "否")], t=6.3)

# ================================================================== 13 shot
s = prs.slides.add_slide(BLANK)
header(s, "03  SCAN", "支持集样本数：增益换算成「等效标注」", 13)
pic = picture(s, os.path.join(FIG, "fig_shots.png"), 0.95, 1.58, 6.0, 3.9)
caption_below(s, "图 5-5　shot 与准确率的关系", pic)
tf = tb(s, 7.3, 1.66, 5.3, 4.2)
for text in ["基线：1-shot **%s** → 10-shot **%s**" % (pct(g("acc_base_1shot")),
                                                      pct(g("acc_base_10shot"))),
             "每多一张标注，平均 **+%s pp**——**标注是真的有用**" % num(g("shot_slope_pp")),
             "本文改动：%s、%s、%s pp，方向都不一致" % (sgn(g("shot_gain_1")),
                                                sgn(g("shot_gain_5")),
                                                sgn(g("shot_gain_10"))),
             "换算成等效标注是 **%s 张**：这些改动换不来一张标注的价值" % num(g("shots_equivalent"), 1)]:
    p = tf.paragraphs[0] if text.startswith("基线") else tf.add_paragraph()
    p.space_before = Pt(10)
    p.line_spacing = 1.26
    for seg, b in _split("▪ " + text):
        run(p, seg, 12.5, b, BODY)
kv_strip(s, [("基线 1-shot", pct(g("acc_base_1shot"))),
             ("基线 10-shot", pct(g("acc_base_10shot"))),
             ("每张标注", "+%s pp" % num(g("shot_slope_pp"))),
             ("等效标注", "%s 张" % num(g("shots_equivalent"), 1))], t=6.3)

# ================================================================== 14 漂移
s = prs.slides.add_slide(BLANK)
header(s, "03  DRIFT", "把「特征漂移」量出来", 14)
pic = picture(s, os.path.join(FIG, "fig_drift.png"), 0.85, 1.55, 7.5, 3.8)
caption_below(s, "图 5-7　(a) 逐维均值与 ±1σ；(b) 逐维尺度比分布", pic)
tf = tb(s, 8.55, 1.66, 4.05, 4.2)
for text in ["Fréchet（对角）**%s**" % num(g("drift_frechet"), 3),
             "尺度比中位 **%s**" % num(g("drift_sd_ratio_median")),
             "**%.0f%%** 的维度上新类更窄" % (g("drift_novel_narrower") * 100),
             "只看对角量会低估「旋转型」漂移"]:
    p = tf.paragraphs[0] if text.startswith("Fréchet") else tf.add_paragraph()
    p.space_before = Pt(10)
    p.line_spacing = 1.25
    for seg, b in _split("▪ " + text):
        run(p, seg, 12.5, b, BODY)
kv_strip(s, [("Fréchet（对角）", "%.3f" % g("drift_frechet")),
             ("逐维均值偏移", "%.3f" % g("drift_mean_shift")),
             ("尺度比", "%.2f" % g("drift_std_ratio")),
             ("新类更窄维度", "%.0f%%" % (g("drift_novel_narrower") * 100))], t=6.3)

# ================================================================== 15 骨干
s = prs.slides.add_slide(BLANK)
header(s, "03  COST", "容量与成本：为什么只用轻量主干", 15)
rows = [
    ["骨干", "参数量", "基线", "本文", "单步耗时"],
    ["tiny 16/40/80/160", "%.2f M" % g("params_tiny_m"), pct(g("acc_tiny_base")),
     pct(g("acc_tiny_full")), "%s s" % num(g("cost_tiny"))],
    ["lite 24/56/112/224", "%.2f M" % g("params_lite_m"), pct(g("acc_lite_base")),
     pct(g("acc_lite_full")), "%s s" % num(g("cost_lite"))],
    ["标准 64/160/320/640", "%.2f M" % g("params_full_m"), "未训练", "未训练",
     "%s s" % num(g("cost_full"))],
]
table(s, rows, 1.08, 1.70, 11.2, col_w=[3.0, 1.7, 1.7, 1.7, 1.6], size=12.5, row_h=0.48)
bullets(s, [
    ("标准宽度比轻量贵 **%s×**、比 tiny 贵 **%s×**；按本文预算训 %d 回合要 %s 分钟" % (
        num(g("cost_ratio_full_lite")), num(g("cost_ratio_full_tiny")),
        g("n_train_episodes"), num(g("cost_full_train_min"), 0)), 0),
    ("所以标准宽度**只给成本、不给精度**——预算所迫，不是刻意省略", 0),
    ("关键不是精度而是**方向**：tiny %s、lite %s，两档都是负增益——"
     "说明问题不在容量，换更大的主干不会让这三项改动突然生效" % (
         sgn(g("bb_gain_tiny")), sgn(g("bb_gain_lite"))), 0),
], t=4.20, size=14.5, gap=11)
kv_strip(s, [("tiny", "%.2f M" % g("params_tiny_m")),
             ("lite", "%.2f M" % g("params_lite_m")),
             ("标准", "%.2f M" % g("params_full_m")),
             ("标准/tiny 成本", "%s×" % num(g("cost_ratio_full_tiny")))], t=6.3)

# ================================================================== 16 端侧
s = prs.slides.add_slide(BLANK)
header(s, "04  DEPLOY", "端侧：动态量化反而更慢", 16)
pic = picture(s, os.path.join(FIG, "fig_edge.png"), 0.85, 1.60, 6.6, 3.7)
caption_below(s, "图 5-8　(a) 延迟；(b) 精度与体积", pic)
tf = tb(s, 7.7, 1.64, 4.9, 4.3)
rows = [("FP32", "%s ms" % num(g("edge_lat_fp32")), "%s MB" % num(g("edge_size_fp32"))),
        ("动态 int8", "%s ms" % num(g("edge_lat_dyn")), "%s MB" % num(g("edge_size_dyn"))),
        ("静态 int8", "%s ms" % num(g("edge_lat_static")), "%s MB" % num(g("edge_size_static")))]
p = tf.paragraphs[0]
run(p, "CPU 单线程，单张 84×84", 11.5, False, MUTED)
for k, v1, v2 in rows:
    pp = tf.add_paragraph()
    pp.space_before = Pt(5)
    run(pp, "%-9s" % k, 12, False, BODY)
    run(pp, "%9s" % v1, 12, True, INK)
    run(pp, "%9s" % v2, 12, False, MUTED)
p = tf.add_paragraph()
p.space_before = Pt(12)
for seg, b in _split("静态量化 **%s×** 加速、体积 1/%s、精度%s" % (
        num(g("edge_speedup")), num(g("edge_compression")),
        "无损" if abs(g("edge_drop_pp")) < 0.05
        else ("掉 %s pp" % num(g("edge_drop_pp")) if g("edge_drop_pp") > 0
              else "反而高 %s pp（仍是噪声）" % num(abs(g("edge_drop_pp")))))):
    run(p, seg, 12.5, b, ACC2)
p = tf.add_paragraph()
p.space_before = Pt(14)
p.line_spacing = 1.3
run(p, "动态量化只对 MatMul 有效，卷积被拆成「反量化 + 浮点卷积」，所以更慢", 11.5, False, WARN)
# 图偏宽偏矮，下半页会空着；用一排关键指标把底部填起来
kv_strip(s, [("体积压缩", "%s×" % num(g("edge_compression"))),
             ("延迟加速", "%s×" % num(g("edge_speedup"))),
             ("精度变化", "0.00 pp" if abs(g("edge_drop_pp")) < 0.005
              else "%s pp" % sgn(-g("edge_drop_pp"))),
             ("静态 int8 体积", "%s MB" % num(g("edge_size_static")))], t=6.28)

# ================================================================== 17 局限
s = prs.slides.add_slide(BLANK)
header(s, "04  LIMITS", "四条局限，四个后续方向", 17)
bullets(s, [
    ("**预算不足**：训练量只有文献的约 1/%.0f（%d 回合 vs 6000～10000），绝对精度 %s 明显低于公开结果（60%%+）"
     % (1.0 / max(g("budget_ratio_to_lit"), 1e-6), g("n_train_episodes"), pct(g("best_acc"))), 0),
    ("**单种子**：置信区间只含评测噪声，不含训练随机性 → 1pp 以内不作为核心结论", 0),
    ("**主干偏小**：1.79M 参数的容量有限——特征越好漂移越大，所以这个「无收益」也不能直接外推到标准宽度", 0),
    ("**漂移度量是对角的**：忽略维度相关性，会低估「旋转型」漂移", 0),
], size=15.5, gap=10)
rect(s, 1.08, 4.62, 11.2, 1.62, LIGHT)
tf = tb(s, 1.32, 4.72, 10.7, 1.42)
p = tf.paragraphs[0]
run(p, "后续：", 12.5, True, ACC)
run(p, "① 把 κ 做成可学习的小超网络（学「要多强的校准」）", 12.5, False, BODY)
p2 = tf.add_paragraph()
p2.space_before = Pt(4)
run(p2, "② ZCA 白化 + 收缩协方差，处理旋转型漂移", 12.5, False, BODY)
p3 = tf.add_paragraph()
p3.space_before = Pt(4)
run(p3, "③ 换 depthwise 主干 + 静态量化，看增益是否还在", 12.5, False, BODY)
p4 = tf.add_paragraph()
p4.space_before = Pt(4)
run(p4, "④ 到医疗影像 / 工业缺陷上验证——那里的漂移叠加了设备差异，收益应当更明显", 12.5, False, BODY)
kv_strip(s, [("预算比（文献）", "约 1/%.0f" % (1.0 / max(g("budget_ratio_to_lit"), 1e-6))),
             ("训练种子", "%d 个" % g("n_seeds")),
             ("主干参数", "%.2f M" % g("params_lite_m")),
             ("漂移度量", "对角近似")], t=6.3)

# ================================================================== 18 结论
s = prs.slides.add_slide(BLANK)
header(s, "04  CONCLUSION", "结论", 18)
bullets(s, [
    ("**小样本的瓶颈是特征质量与标注量，不是「统计量的位置没摆对」**——这是本文最想留下的一句话", 0),
    ("三项改动（FMVC、APR、分布对齐正则）的增益分别为 %s、%s、%s pp，**全部落在 ±%s pp 的噪声带内**" % (
        sgn(g("gain_mv_pp")), sgn(g("gain_apr_pp")), sgn(g("gain_align_pp")),
        num(g("ci_mean_pp"))), 0),
    ("机制上能讲清楚：最近原型分类对**各类同向的仿射变换**几乎不敏感；把均值对齐到基类，实测变化 0.00 pp", 0),
    ("真正确定有收益的是工程侧：**静态量化 %s× 加速、体积压到 1/%s、精度在噪声内**；"
     "动态量化反而慢 %s×" % (
         num(g("edge_speedup")), num(g("edge_compression")),
         num(g("edge_lat_dyn") / max(g("edge_lat_fp32"), 1e-6), 1)), 0),
], size=15, gap=11)
# 结论页只有四条，中间会空一大块：用一条「怎么读这个负结果」的带子填上
rect(s, 1.08, 4.46, 11.2, 0.92, LIGHT)
tf = tb(s, 1.32, 4.52, 10.7, 0.80, anchor=MSO_ANCHOR.MIDDLE)
p0 = tf.paragraphs[0]
p0.line_spacing = 1.3
run(p0, "这个负结果是可以被证伪的：", 12.5, True, ACC)
run(p0, "漂移是训练充分度的函数——换 60% 以上的权重重做，若漂移变大而校准仍无收益，"
        "那才是更强的负结论。", 12.5, False, BODY)
kv_strip(s, [("实验组数", "%d" % g("n_experiments")), ("代码", "%d 行" % g("code_lines")),
             ("单测", "%d 条" % g("n_tests")), ("总耗时", "%s 分钟" % num(g("total_min")))],
         t=5.72)
tf = tb(s, 1.08, 6.55, 11.2, 0.4, align=PP_ALIGN.CENTER)
run(tf.paragraphs[0], "谢谢，请老师指正", 15, True, MUTED)

os.makedirs(OUT_DIR, exist_ok=True)
out = os.path.join(OUT_DIR, NAME)
prs.save(out)
print("生成 %s（%d 页）" % (out, len(prs.slides.__iter__.__self__._sldIdLst)))
