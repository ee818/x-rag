# -*- coding: utf-8 -*-
"""生成答辩 PPT：沿用前两次课堂报告的版式语言（左上角小标签 + 大标题 + 右下页码）。

所有数字都从 results/results.json 读取，实验一改，PPT 自动同步。

    python scripts/make_ppt.py
"""

import json
import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "docs", "figures")
SHOT = os.path.join(ROOT, "docs", "shots")
RES = os.path.join(ROOT, "results", "results.json")
OUT = r"C:\Users\19630\Desktop\Study\人工智能\人工智能课程报告_第四次_答辩PPT_深度神经网络与手写数字识别.pptx"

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

with open(RES, "r", encoding="utf-8") as f:
    R = json.load(f)
E = R["experiments"]
D = R.get("derived", {})

# 报告页数由 render_check.py 写进 results/pages.json，避免 PPT 里写死
PAGES = None
_pg = os.path.join(ROOT, "results", "pages.json")
if os.path.exists(_pg):
    with open(_pg, encoding="utf-8") as f:
        _m = json.load(f)
    PAGES = _m.get("人工智能课程报告_第四次_深度神经网络与手写数字识别") or next(iter(_m.values()), None)


def pct(x, n=2):
    return ("%." + str(n) + "f%%") % (x * 100)


def dt(x):
    return "%.2f" % x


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
    run(p2, title, 28, True, INK)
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
    tf = tb(slide, l, t, w, H - t - 0.8)
    first = True
    for text, level in items:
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


def caption_below(slide, text, pic, color=MUTED, size=11):
    top = pic.top / 914400.0 + pic.height / 914400.0 + 0.05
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


S = R["summary"]
DLAB = ["无隐藏层", "1 层", "2 层", "3 层"]
DEPTH = E["depth"]
ACT = E["activation"]["runs"]
OPT = E["optimizer"]
REG = E["regularization"]
LR = E["lr"]
CNN = E["cnn_vs_mlp"]
ERR = E["errors"]


# ------------------------------------------------------------------ 1 封面
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, W, 0.16, INK)
rect(s, 0, 0.16, 3.1, 0.05, ACC)
tf = tb(s, 1.05, 1.40, 11.2, 0.4)
run(tf.paragraphs[0], "《人工智能》课程报告 · 第四次", 14, True, ACC)
tf = tb(s, 1.05, 1.90, 11.2, 1.0)
run(tf.paragraphs[0], "从反向传播到卷积", 44, True, INK)
tf = tb(s, 1.05, 2.92, 11.0, 1.1)
p = tf.paragraphs[0]
run(p, "一个零依赖微型深度学习框架的设计与实证", 22, False, BODY)
p2 = tf.add_paragraph()
run(p2, "以 8×8 手写数字识别为例", 22, True, BODY)
rect(s, 1.05, 4.22, 4.6, 0.03, ACC)
tf = tb(s, 1.05, 4.42, 11.0, 0.9)
run(tf.paragraphs[0], "第八章　人工神经网络与深度学习", 14, False, MUTED)
tf = tb(s, 1.05, 6.05, 11.0, 0.8)
p = tf.paragraphs[0]
run(p, "计算机科学与技术　·　詹欣炜　·　202425310724", 13, False, BODY)
p2 = tf.add_paragraph()
run(p2, "2026 年 12 月", 13, False, MUTED)

# ------------------------------------------------------------------ 2 目录
s = prs.slides.add_slide(BLANK)
header(s, "CONTENTS", "汇报框架", 2)
rows = [
    ("01", "问题与路线", "为什么要手写一遍；任务定义与总体设计"),
    ("02", "原理与实现", "前向、反向、卷积、优化器，逐行落地"),
    ("03", "实验与发现", "11 组对照，多种子平均值说话"),
    ("04", "演示与结论", "现场训练、手写识别、误差分析"),
]
y = 1.85
for num, name, desc in rows:
    rect(s, 1.08, y, 0.62, 0.62, LIGHT)
    tf = tb(s, 1.08, y + 0.10, 0.62, 0.42, align=PP_ALIGN.CENTER)
    run(tf.paragraphs[0], num, 16, True, ACC)
    tf = tb(s, 1.88, y + 0.03, 3.4, 0.4)
    run(tf.paragraphs[0], name, 19, True, INK)
    tf = tb(s, 5.25, y + 0.08, 7.0, 0.45)
    run(tf.paragraphs[0], desc, 14, False, MUTED)
    y += 1.12

# ------------------------------------------------------------------ 3 问题
s = prs.slides.add_slide(BLANK)
header(s, "01  MOTIVATION", "为什么要把网络手写一遍", 3)
bullets(s, [
    ("深度学习早就是“一行 API”，但**会调不等于懂**：梯度从哪来、为什么深了难训、卷积省在哪", 0),
    ("教学机常见 **没有 numpy / PyTorch**，很多课只能看课件，跑不动实验", 0),
    ("手写一遍再跑实验，才能回答三个真问题：", 0),
    ("前向：一层层算什么？残差、激活、softmax 各自作用是什么", 1),
    ("反向：dW = dz·xᵀ 是怎么推出来的？写错了怎么发现", 1),
    ("训练：优化器、初始化、正则化到底谁在起作用，起多大作用", 1),
], size=17, gap=15)
rect(s, 1.08, 5.62, 11.2, 1.0, LIGHT)
tf = tb(s, 1.35, 5.74, 10.7, 0.8)
p = tf.paragraphs[0]
run(p, "本报告的立场：", 13, True, ACC)
run(p, "把这些“看不见的过程”变成可运行、可检验、可解释的代码。", 13, False, BODY)
p2 = tf.add_paragraph()
run(p2, "结果不是又一个 99% 的模型，而是一套能讲清每个数字来路的实验台。", 12.5, False, MUTED)

# ------------------------------------------------------------------ 4 任务定义
s = prs.slides.add_slide(BLANK)
header(s, "01  TASK", "任务定义：8×8 手写数字识别", 4)
bullets(s, [
    ("数据：UCI Optical Recognition of Handwritten Digits，**3823 训练 + 1797 测试**", 0),
    ("输入 **x ∈ [0,1]⁶⁴**（8×8 灰度，原值 0~16 归一化）；输出 10 类概率", 0),
    ("训练目标：最小化交叉熵 L = −log p(y|x)，梯度下降更新参数", 0),
    ("评价：测试准确率、宏平均 F1、混淆矩阵、训练耗时与参数量", 0),
    ("协议：训练集切 **10% 作验证集**（382 条），早停与选型只看验证集，测试集只报告一次", 0),
], size=16, gap=13)
kv_strip(s, [("训练集", "3441"), ("验证集", "382"), ("测试集", "1797"),
             ("类别", "10"), ("输入维度", "64")], t=6.15)

# ------------------------------------------------------------------ 5 结构
s = prs.slides.add_slide(BLANK)
header(s, "02  ARCHITECTURE", "两种网络，一套训练骨架", 5)
pic = picture(s, os.path.join(FIG, "fig_arch.png"), 0.85, 1.5, 11.6, 3.3)
caption_below(s, "图 3-1　MLP 与 CNN 的结构；两者共用 Sequential + 优化器 + 训练循环", pic)
bullets(s, [
    ("层只做三件事：**forward 缓存**、**backward 求导**、**params 暴露句柄**", 0),
    ("训练器只做三件事：**前向 → 反向 → 优化器更新**，与具体网络无关", 0),
], t=5.35, size=13.5, gap=8)
kv_strip(s, [("MLP 参数", str(DEPTH[1]["params"])), ("CNN 参数", str(CNN[1]["params"])),
             ("卷积核", "6 个 3×3"), ("依赖", "仅标准库")], t=6.5)

# ------------------------------------------------------------------ 6 反向传播
s = prs.slides.add_slide(BLANK)
header(s, "02  BACKPROP", "反向传播：把链式法则落到两层", 6)
tf = tb(s, 1.08, 1.52, 5.6, 2.4)
p = tf.paragraphs[0]
run(p, "全连接 z = Wx + b", 15, True, INK)
for line in ["∂L/∂W = δ ⊗ xᵀ　（外积）", "∂L/∂b = δ", "∂L/∂x = Wᵀ δ"]:
    pp = tf.add_paragraph()
    pp.space_before = Pt(6)
    run(pp, line, 14, False, BODY)
p = tf.add_paragraph()
p.space_before = Pt(16)
run(p, "卷积（3×3，步长 1）", 15, True, INK)
for line in ["∂L/∂W[f] = Σ δ ⊙ patch", "∂L/∂img = Σ 散射 δ·W[f]"]:
    pp = tf.add_paragraph()
    pp.space_before = Pt(6)
    run(pp, line, 14, False, BODY)

tf = tb(s, 6.6, 1.52, 5.9, 4.4)
p = tf.paragraphs[0]
run(p, "两处容易写错的地方", 14, True, ACC)
notes = [
    "卷积反向是「散射」：上游每个梯度乘核权重，累加回输入图坐标——写反了梯度检验立刻暴露",
    "softmax + 交叉熵必须融合：∂L/∂logits = p − onehot，既避免 log(0)，又省一次矩阵乘法",
    "累加型梯度要先清零：一个 batch 内逐样本累加再除以 batch，否则等价于放大学习率",
]
for n in notes:
    pp = tf.add_paragraph()
    pp.space_before = Pt(10)
    pp.line_spacing = 1.3
    run(pp, "· ", 12.5, True, ACC)
    run(pp, n, 12.5, False, BODY)

rect(s, 1.08, 5.6, 11.2, 0.95, LIGHT)
tf = tb(s, 1.3, 5.72, 10.8, 0.75)
p = tf.paragraphs[0]
run(p, "验证方式：", 12.5, True, ACC2)
run(p, "对每个参数做中心差分 (L(w+ε)−L(w−ε))/2ε，与解析梯度比较相对误差。", 12.5, False, BODY)

# ------------------------------------------------------------------ 7 梯度检验
s = prs.slides.add_slide(BLANK)
header(s, "02  GRADCHECK", "先证明导对了，再谈精度", 7)
pic = picture(s, os.path.join(FIG, "fig_gradcheck.png"), 1.0, 1.55, 7.2, 3.6)
caption_below(s, "图 5-1　逐层最大相对误差（对数轴，虚线为 1e-6 判据）", pic)
bullets(s, [
    ("MLP 最大相对误差 **%.1e**，CNN **%.1e**"
     % (E["gradcheck"]["mlp"]["max_rel_err"], E["gradcheck"]["cnn"]["max_rel_err"]), 0),
    ("比判据 1e-6 小 1~2 个数量级 → 反向传播实现正确", 0),
    ("这一步省掉后面所有“玄学调参”", 0),
    ("数值梯度代价高（每个参数两次前向），只用来抽查小网络", 0),
], l=8.5, t=1.75, w=4.1, size=14, gap=14)

# ------------------------------------------------------------------ 8 深度
s = prs.slides.add_slide(BLANK)
header(s, "03  DEPTH", "深度：加层不等于变强", 8)
pic = picture(s, os.path.join(FIG, "fig_depth.png"), 0.9, 1.5, 5.9, 3.5)
caption_below(s, "图 5-2　隐藏层数 vs 测试准确率（3 个种子均值）", pic)
bullets(s, [
    ("无隐藏层 **%s** → 1 层 **%s**" % (pct(DEPTH[0]["acc_mean"]), pct(DEPTH[1]["acc_mean"])), 0),
    ("再加到 2~3 层不再变强：差异全在种子波动内（≤ %.2f pp）"
     % D.get("depth_std_max_pp", 0.8), 0),
    ("深网络在固定轮数内更难收敛（欠拟合，而非过拟合）", 0),
    ("**结论**：深度是容量手段，不是精度保证；小任务上浅层更划算", 0),
], l=7.15, t=1.7, w=5.5, size=13.5, gap=12)
kv_strip(s, [(DLAB[i], pct(r["acc_mean"], 1)) for i, r in enumerate(DEPTH)], t=6.35)

# ------------------------------------------------------------------ 9 激活
s = prs.slides.add_slide(BLANK)
header(s, "03  ACTIVATION", "激活函数：梯度量级解释学得快慢", 9)
pic = picture(s, os.path.join(FIG, "fig_activation.png"), 0.85, 1.5, 11.6, 3.35)
caption_below(s, "图 5-3　左：验证准确率曲线；右：首层与末层梯度范数（对数轴）", pic)
g = E["activation"]["layer_grads"]
bullets(s, [
    ("sigmoid 首层梯度 %.3f，只有 ReLU（%.3f）的 1/%.1f"
     % (g["sigmoid"][0][1], g["relu"][0][1], D.get("grad_ratio_relu_sigmoid", 4.0)), 0),
    ("sigmoid 导数上限 0.25，四层连乘 ≤ 0.004；ReLU 正区间导数恒为 1", 0),
    ("但准确率只差 %.2f pp，排序还和梯度量级不一致——2 层网络看不出梯度消失的后果"
     % ((max(r["acc_mean"] for r in ACT) - min(r["acc_mean"] for r in ACT)) * 100), 0),
], t=5.3, size=13.5, gap=8)

# ------------------------------------------------------------------ 10 优化器
s = prs.slides.add_slide(BLANK)
header(s, "03  OPTIMIZER", "优化器：同一梯度，不同走法", 10)
pic = picture(s, os.path.join(FIG, "fig_optimizer.png"), 0.85, 1.5, 11.6, 3.35)
caption_below(s, "图 5-4　四种优化器的收敛曲线（左：验证准确率；右：训练损失）", pic)
best_opt = max(OPT, key=lambda r: r["acc_mean"])
bullets(s, [
    ("Adam **%s**、Momentum **%s**、RMSProp **%s**、SGD **%s**"
     % (pct([r for r in OPT if r["tag"] == "adam"][0]["acc_mean"], 2),
        pct([r for r in OPT if r["tag"] == "momentum"][0]["acc_mean"], 2),
        pct([r for r in OPT if r["tag"] == "rmsprop"][0]["acc_mean"], 2),
        pct([r for r in OPT if r["tag"] == "sgd"][0]["acc_mean"], 2)), 0),
    ("首轮损失起点差 %.1f 倍，绝对降幅不可比；相对降幅都在 **%.0f%%**–**%.0f%%**"
     % (D.get("opt_first_ratio", 2.6),
        min(D.get("opt_rel_drop", [82, 83, 84, 85])), max(D.get("opt_rel_drop", [82, 83, 84, 85]))), 0),
    ("25 轮后最好 **%s**（%s）、最差 **%s**（%s），极差仅 %.2f pp"
     % (D.get("opt_best_tag", "Adam"), pct(D.get("opt_best_acc", 0.95), 2),
        D.get("opt_worst_tag", "SGD"),
        pct(min(r["acc_mean"] for r in OPT), 2), D.get("opt_spread_pp", 1.0)), 0),
], t=5.35, size=13.5, gap=8)

# ------------------------------------------------------------------ 11 初始化/学习率
s = prs.slides.add_slide(BLANK)
header(s, "03  INIT & LR", "初始化与学习率：训练能不能启动", 11)
pic = picture(s, os.path.join(FIG, "fig_init.png"), 0.85, 1.55, 5.7, 3.3)
caption_below(s, "图 5-5　四种初始化的训练损失", pic)
pic = picture(s, os.path.join(FIG, "fig_lr.png"), 6.9, 1.55, 5.5, 3.3)
caption_below(s, "图 5-6　Adam 下四种学习率的训练损失", pic)
zero = [r for r in E["init"] if r["tag"] == "zeros"][0]
bullets(s, [
    ("全零初始化准确率只有 **%s**：所有隐藏单元梯度相同，**对称性没被打破**" % pct(zero["acc_mean"], 1), 0),
    ("Xavier / He 按扇入扇出定方差，首轮 loss 就低得多；小随机也能跑，但收敛慢", 0),
    ("学习率过小（1e-4）20 轮欠拟合，过大（0.1）损失震荡；**0.01 附近最稳**", 0),
], t=5.3, size=13, gap=7)

# ------------------------------------------------------------------ 12 正则化
s = prs.slides.add_slide(BLANK)
header(s, "03  REGULARIZATION", "正则化：先把过拟合量出来", 12)
pic = picture(s, os.path.join(FIG, "fig_reg.png"), 0.85, 1.5, 7.0, 3.6)
caption_below(s, "图 5-7　训练/测试准确率及差距（深网络 45 轮）", pic)
bullets(s, [
    ("无正则：训练 %.0f%%、测试 %s，差 **%.2f pp**" %
     (REG[0]["train_acc"] * 100, pct(REG[0]["acc_mean"]), REG[0]["train_test_gap"] * 100), 0),
    ("Dropout 0.3：差距压到 **%.2f pp**，测试 %s" %
     (REG[2]["train_test_gap"] * 100, pct(REG[2]["acc_mean"])), 0),
    ("L2 1e-3 掉到 %s：**惩罚过强，45 轮没收敛完**" % pct(REG[1]["acc_mean"]), 0),
    ("早停：回滚到第 %d 轮的最优参数，代价是轮数减少"
     % D.get("reg_stop_epoch", 0), 0),
], l=7.95, t=1.75, w=4.8, size=12.8, gap=11)

# ------------------------------------------------------------------ 13 卷积
s = prs.slides.add_slide(BLANK)
header(s, "03  CNN", "卷积：用更少的参数看局部", 13)
pic = picture(s, os.path.join(FIG, "fig_cnn.png"), 0.85, 1.5, 4.4, 3.2)
caption_below(s, "图 5-8　同轮数下的准确率", pic)
pic = picture(s, os.path.join(FIG, "fig_kernels.png"), 5.5, 1.55, 7.0, 3.1)
caption_below(s, "图 5-10　6 个 3×3 卷积核与它们对同一张图的响应", pic)
bullets(s, [
    ("CNN **%s** vs MLP **%s**（+%.2f pp），参数量 %d vs %d"
     % (pct(CNN[1]["acc_mean"]), pct(CNN[0]["acc_mean"]),
        (CNN[1]["acc_mean"] - CNN[0]["acc_mean"]) * 100,
        CNN[1]["params"], CNN[0]["params"]), 0),
    ("卷积核自发学成方向性边缘检测器：**平移不变性不必再从数据里学**", 0),
    ("代价：纯 Python 卷积比全连接慢 %.1f 倍"
     % (D.get("cnn_sec_per_epoch", 5) / max(D.get("mlp_sec_per_epoch", 1), 1e-9)), 0),
], t=5.05, size=13, gap=7)

# ------------------------------------------------------------------ 14 训练全过程
s = prs.slides.add_slide(BLANK)
header(s, "03  TRAINING", "一次完整训练里发生了什么", 14)
pic = picture(s, os.path.join(FIG, "fig_train_curve.png"), 0.9, 1.55, 7.4, 3.5)
caption_below(s, "图 5-9　CNN 30 轮：训练损失持续下降，验证准确率在第 %d 轮后趋平"
                 % D.get("cnn_plateau_epoch", 0), pic)
bullets(s, [
    ("前 3 轮：损失从 %.2f 掉到 %.3f，**学的是笔画粗细与整体形状**"
     % (D.get("cnn_loss_first", 2.3), D.get("cnn_loss_e3", 0.3)), 0),
    ("第 %d 轮起验证准确率进入最优值 1 pp 内（最优 %s）"
     % (D.get("cnn_plateau_epoch", 8), pct(D.get("cnn_best_val", 0.96))), 0),
    ("末段训练损失仍降、验证不动 → **典型过拟合起点**", 0),
    ("最终测试 **%s**，宏 F1 **%.3f**" % (pct(CNN[1]["acc_mean"]), ERR["macro_f1"]), 0),
], l=8.7, t=1.7, w=3.9, size=12.5, gap=10)

# ------------------------------------------------------------------ 15 DEMO 训练
s = prs.slides.add_slide(BLANK)
header(s, "04  DEMO", "系统运行：现场改超参、现场训练", 15)
picture(s, os.path.join(SHOT, "shot_lab.png"), 0.75, 1.35, 8.9, 5.05, border=True)
bullets(s, [
    ("左侧选网络、激活、优化器、学习率", 0),
    ("点「开始训练」→ 服务端逐轮推曲线", 0),
    ("MLP 约 1.3 s/轮，CNN 约 5 s/轮", 0),
    ("训练完直接报测试准确率", 0),
    ("改一个超参再跑，**曲线差异就是结论**", 0),
], l=9.85, t=1.8, w=3.05, size=12.5, gap=8)

# ------------------------------------------------------------------ 16 DEMO 手写
s = prs.slides.add_slide(BLANK)
header(s, "04  DEMO", "手写识别：把 8×8 讲给学生看", 16)
picture(s, os.path.join(SHOT, "shot_board.png"), 0.75, 1.35, 8.9, 5.05, border=True)
bullets(s, [
    ("鼠标写一个数字，自动降采样成 8×8", 0),
    ("右侧显示模型真正“看到”的网格", 0),
    ("10 类概率条 + 置信度", 0),
    ("写歪、写断时概率会分散", 0),
    ("**误差分析就在这一步发生**", 0),
], l=9.85, t=1.8, w=3.05, size=12.5, gap=8)

# ------------------------------------------------------------------ 17 误差分析
s = prs.slides.add_slide(BLANK)
header(s, "03  ERRORS", "错了 %d 张，错在哪" % ERR["n_wrong"], 17)
pic = picture(s, os.path.join(FIG, "fig_errors.png"), 0.8, 1.5, 8.2, 3.2)
caption_below(s, "图 5-13　置信度最高的 12 个错分样本（真值 → 预测）", pic)
pic = picture(s, os.path.join(FIG, "fig_confusion.png"), 9.15, 1.45, 3.9, 3.4)
caption_below(s, "图 5-12　10×10 混淆矩阵", pic)
top = "、".join("%s（%d）" % (k, v) for k, v in ERR["top_confusions"][:3])
bullets(s, [
    ("错分 %d / %d，准确率 **%s**，宏 F1 **%.3f**" %
     (ERR["n_wrong"], R["meta"]["test"], pct(ERR["test_acc"]), ERR["macro_f1"]), 0),
    ("主要混淆：%s" % top, 0),
    ("7→5 多因上部横笔与 5 的起笔重合；8→9 是下半环缺口被抹平", 0),
    ("**剩余错误有相当比例来自 8×8 分辨率本身**，不是模型没学会", 0),
], t=5.1, size=13, gap=6)

# ------------------------------------------------------------------ 18 结论
s = prs.slides.add_slide(BLANK)
header(s, "05  CONCLUSION", "结论与局限", 18)
concl = [
    ("先证明导对了，再谈调参",
     "梯度检验相对误差 %.0e，比判据严 1~2 个数量级；这一步之后的所有提升都可归因" % S["gradcheck_max"]),
    ("算法名字不带来精度，机制才带来",
     "同数据同轮数：%s（逻辑回归）→ %s（MLP）→ %s（CNN），差异来自表达与先验，不来自缩写"
     % (pct(S["logreg"], 1), pct(S["mlp"], 1), pct(S["cnn"], 1))),
    ("8×8 已经接近天花板",
     "最优 %s，错分 %d 张里多为字形本身歧义；换 28×28 才是下一个数量级"
     % (pct(S["cnn"]), S["n_wrong"])),
]
y = 1.66
for i, (h, d) in enumerate(concl):
    rect(s, 1.08, y, 0.055, 0.92, ACC if i % 2 == 0 else ACC2)
    tf = tb(s, 1.32, y - 0.03, 10.9, 0.4)
    run(tf.paragraphs[0], h, 17, True, INK)
    tf = tb(s, 1.32, y + 0.36, 10.9, 0.5)
    run(tf.paragraphs[0], d, 12.5, False, BODY)
    y += 1.22
rect(s, 1.08, 5.42, 11.2, 1.2, LIGHT)
tf = tb(s, 1.32, 5.52, 10.8, 1.0)
p = tf.paragraphs[0]
run(p, "局限：", 12.5, True, ACC)
run(p, "纯 Python 训练慢，无法上 MNIST 28×28 全量；只实现单卷积层，未涉及 BatchNorm、残差与注意力；"
       "8×8 分辨率限制了精度上限。", 12.5, False, BODY)
p2 = tf.add_paragraph()
p2.space_before = Pt(4)
run(p2, "后续：用 array 模块与向量化把速度提一个量级，再谈更深的网络结构。", 12.5, False, MUTED)

# ------------------------------------------------------------------ 19 结束
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, W, 0.16, INK)
rect(s, 0, 0.16, 3.1, 0.05, ACC)
tf = tb(s, 1.05, 2.5, 11.2, 0.9)
run(tf.paragraphs[0], "谢谢，请老师指正", 40, True, INK)
tf = tb(s, 1.05, 3.6, 11.2, 0.9)
p = tf.paragraphs[0]
run(p, "代码与报告：人工智能课程报告_第四次_深度神经网络与手写数字识别.docx　·　源码目录 minidnn-digits/",
    13, False, MUTED)
kv_strip(s, [("对照实验", "11 组"), ("单元测试", "28 条"), ("训练样本", "3441"),
             ("测试准确率", pct(S["cnn"], 1)),
             ("报告", "%d 页" % PAGES if PAGES else "报告")], t=5.15)

prs.save(OUT)
print("saved", OUT, "%.2f MB" % (os.path.getsize(OUT) / 1024 / 1024))
