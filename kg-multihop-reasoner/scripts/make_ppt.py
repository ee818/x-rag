# -*- coding: utf-8 -*-
"""生成答辩 PPT：沿用第一次课堂报告的版式语言（左上标题 + 大字号正文 + 右下页码），
增加色块、图示与截图，保持极简、专业。"""

import os
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "docs", "figures")
SHOT = os.path.join(ROOT, "docs", "shots")
OUT = r"C:\Users\19630\Desktop\Study\人工智能\人工智能课程报告_第三次_答辩PPT_知识图谱多跳推理智能体.pptx"

INK = RGBColor(0x12, 0x30, 0x4A)
BODY = RGBColor(0x25, 0x36, 0x4A)
MUTED = RGBColor(0x6E, 0x82, 0x94)
ACC = RGBColor(0x1C, 0x6F, 0xB8)
ACC2 = RGBColor(0x2E, 0x8B, 0x6F)
LIGHT = RGBColor(0xF2, 0xF6, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "微软雅黑"

W, H = 13.333, 7.5
prs = Presentation()
prs.slide_width = Inches(W)
prs.slide_height = Inches(H)
BLANK = prs.slide_layouts[6]


def tb(slide, l, t, w, h, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.paragraphs[0].alignment = align
    return tf


def run(p, text, size=18, bold=False, color=BODY, font=FONT, italic=False):
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.name = font
    r.font.color.rgb = color
    return r


def rect(slide, l, t, w, h, color, line=None, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(l), Inches(t), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = color
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1)
    s.shadow.inherit = False
    return s


def header(slide, kicker, title, page=None):
    rect(slide, 0.93, 0.62, 0.075, 0.46, ACC)
    tf = tb(slide, 1.08, 0.50, 11.0, 0.72)
    p = tf.paragraphs[0]
    run(p, kicker, 12, True, ACC)
    p2 = tf.add_paragraph()
    run(p2, title, 28, True, INK)
    if page is not None:
        tf2 = tb(slide, 11.9, 6.86, 0.75, 0.3, align=PP_ALIGN.RIGHT)
        run(tf2.paragraphs[0], "%02d" % page, 11, False, MUTED)


def bullets(slide, items, l=1.08, t=1.62, w=11.2, size=17, gap=10, leading=1.35):
    tf = tb(slide, l, t, w, H - t - 0.8)
    first = True
    for text, level in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = 0
        p.space_after = Pt(gap)
        p.line_spacing = leading
        if level == 0:
            run(p, "▪  ", size, True, ACC)
            for seg, bold in _split(text):
                run(p, seg, size, bold, BODY)
        else:
            p.space_before = Pt(0)
            run(p, "     ", size - 1, False, MUTED)
            for seg, bold in _split(text):
                run(p, seg, size - 1.5, bold, MUTED if not bold else BODY)
    return tf


def _split(text):
    """用 **粗体** 标记强调片段"""
    out, buf, bold = [], "", False
    i = 0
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


def picture(slide, path, l, t, maxw, maxh, border=False):
    """按最大边框等比缩放并水平居中，顶部对齐（便于图注紧随其下）。"""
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
    top = pic.top / 914400.0 + pic.height / 914400.0 + 0.06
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
        rect(slide, x, t, cw, 0.66, LIGHT)
        tf = tb(slide, x + 0.1, t + 0.06, cw - 0.2, 0.56, anchor=MSO_ANCHOR.MIDDLE)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run(p, k, 9, False, MUTED)
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.space_before = Pt(1)
        run(p2, v, 13, True, INK)


# ---------------------------------------------------------------- 1 封面
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, W, 0.16, INK)
rect(s, 0, 0.16, 3.1, 0.05, ACC)
tf = tb(s, 1.05, 1.45, 11.2, 0.4)
run(tf.paragraphs[0], "《人工智能》课程报告 · 第三次", 14, True, ACC)
tf = tb(s, 1.05, 1.95, 11.2, 1.0)
run(tf.paragraphs[0], "大模型推理路径搜索", 44, True, INK)
tf = tb(s, 1.05, 2.95, 11.0, 1.1)
p = tf.paragraphs[0]
run(p, "基于 A*/MCTS 启发式搜索与遗传算法优化的", 22, False, BODY)
p2 = tf.add_paragraph()
run(p2, "知识图谱多跳推理智能体", 22, True, BODY)
rect(s, 1.05, 4.25, 4.6, 0.03, ACC)
tf = tb(s, 1.05, 4.45, 11.0, 0.9)
p = tf.paragraphs[0]
run(p, "第五章 搜索策略　·　第六章 智能计算及应用　·　第七章 机器学习", 14, False, MUTED)
tf = tb(s, 1.05, 6.05, 11.0, 0.8)
p = tf.paragraphs[0]
run(p, "计算机科学与技术　·　詹欣炜　·　202425310724", 13, False, BODY)
p2 = tf.add_paragraph()
run(p2, "2026 年 11 月", 13, False, MUTED)

# ---------------------------------------------------------------- 2 目录
s = prs.slides.add_slide(BLANK)
header(s, "CONTENTS", "汇报框架", 2)
rows = [
    ("01", "问题定义", "多跳推理为什么会组合爆炸；本报告要解决什么"),
    ("02", "系统设计", "知识图谱 + 五层架构 + 带反思的智能体闭环"),
    ("03", "三条技术路线", "搜索策略（五）· 智能计算（六）· 机器学习（七）"),
    ("04", "实验与结论", "七类策略对比、留出集验证、参数敏感性与局限"),
]
y = 1.85
for num, name, desc in rows:
    rect(s, 1.08, y, 0.62, 0.62, LIGHT)
    tf = tb(s, 1.08, y + 0.10, 0.62, 0.42, align=PP_ALIGN.CENTER)
    run(tf.paragraphs[0], num, 16, True, ACC)
    tf = tb(s, 1.88, y + 0.03, 3.1, 0.4)
    run(tf.paragraphs[0], name, 19, True, INK)
    tf = tb(s, 4.95, y + 0.08, 7.3, 0.45)
    run(tf.paragraphs[0], desc, 14, False, MUTED)
    y += 1.12

# ---------------------------------------------------------------- 3 问题定义
s = prs.slides.add_slide(BLANK)
header(s, "01  PROBLEM", "多跳推理的难点：组合爆炸", 3)
bullets(s, [
    ("知识图谱规模：**85 个实体、329 条边**（13 类基础关系 + 逆关系），平均出度 **7.74**", 0),
    ("五跳朴素展开 ≈ 7.74 的 5 次方 ≈ **2.8 万个状态**，正确答案往往只有 1 条路径", 0),
    ("问句“机房A 的服务器过热告警，应该由谁处理”需要 **5 跳**证据链才到达“运维工程师”", 0),
    ("生成式模型直接回答：事实易幻觉、过程不可追溯、约束无保障", 0),
    ("因此把问题形式化为：**带类型/关系/跳数/途经点约束的最短路径搜索**", 0),
], size=17, gap=14)
rect(s, 1.08, 5.55, 11.2, 1.05, LIGHT)
tf = tb(s, 1.35, 5.68, 10.7, 0.85)
p = tf.paragraphs[0]
run(p, "关键判断：", 13, True, ACC)
run(p, "正确答案由算法与知识保证，语言模型只负责“怎么说”。", 13, False, BODY)
p2 = tf.add_paragraph()
run(p2, "搜索效率决定系统可用性 —— 这正是第五章、第六章、第七章要解决的问题。", 12.5, False, MUTED)

# ---------------------------------------------------------------- 4 系统架构
s = prs.slides.add_slide(BLANK)
header(s, "02  ARCHITECTURE", "系统总体架构", 4)
picture(s, os.path.join(FIG, "fig_architecture.png"), 1.0, 1.45, 8.4, 5.1)
bullets(s, [
    ("**五层结构**：数据 → 算法 → 智能体 → 服务 → 展示", 0),
    ("**硬环节可审计**：解析、搜索、校验、证据链均为确定性算法", 0),
    ("**软环节可替换**：问句解析与措辞留给大模型，接口已隔离", 0),
    ("**零第三方依赖**：仅标准库，任意教学机一键运行", 0),
], l=9.55, t=1.75, w=3.3, size=13.5, gap=12)
kv_strip(s, [("实体", "85"), ("边", "329"), ("查询", "20 条"),
             ("策略", "7 类"), ("单元测试", "20 条")], t=6.7)

# ---------------------------------------------------------------- 5 搜索策略
s = prs.slides.add_slide(BLANK)
header(s, "03-1  SEARCH  ·  第五章", "搜索策略：从盲目搜索到 A*", 5)
tf = tb(s, 1.08, 1.55, 11.2, 0.9)
p = tf.paragraphs[0]
run(p, "统一骨架：优先队列按 f 弹出节点，f=g 为 UCS，f=h 为贪心，f=g+h 为 A*。", 15, False, BODY)
p2 = tf.add_paragraph()
run(p2, "差别只在“把搜索力气花在哪儿”。", 15, True, INK)
rows = [
    ("BFS / UCS", "f = g", "26.45", "100%", "正确但慢，作为基线"),
    ("DFS", "栈", "33.55", "65%", "扎进旁支回不来"),
    ("贪心最佳优先", "f = h", "46.40", "80%", "只看启发，反复打转"),
    ("A*（概率型 h）", "f = g + h", "19.40", "100%", "可采纳但剪枝弱"),
    ("A*（距离型 h）", "f = g + h", "10.30", "100%", "本系统主策略"),
    ("A*（GA 优化 h）", "f = g + h", "8.45", "100%", "权重经进化得到"),
]
tb_l, tb_t, tb_w = 1.08, 2.62, 7.55
colw = [2.35, 1.45, 1.2, 0.95, 1.6]
hdr = ["策略", "排序依据", "平均扩展", "命中率", "说明"]
x = tb_l
for i, htxt in enumerate(hdr):
    tf = tb(s, x, tb_t, colw[i], 0.32)
    run(tf.paragraphs[0], htxt, 11.5, True, MUTED)
    x += colw[i]
rect(s, tb_l, tb_t + 0.33, tb_w, 0.012, RGBColor(0xD8, 0xE1, 0xEC))
y = tb_t + 0.42
for r in rows:
    x = tb_l
    for i, cell in enumerate(r):
        tf = tb(s, x, y, colw[i], 0.34)
        run(tf.paragraphs[0], cell, 11.5, i == 2, INK if i == 2 else BODY)
        x += colw[i]
    y += 0.42
rect(s, 8.95, 2.55, 3.35, 3.05, LIGHT)
tf = tb(s, 9.15, 2.68, 3.0, 2.85)
p = tf.paragraphs[0]
run(p, "实验发现", 12, True, ACC)
for txt in ["同叫 A*，零启发 26.45，学习型 10.30，GA 8.45",
            "加速不来自 A* 框架，而来自 h",
            "可采纳 ≠ 高效：概率型 h∈[0,1] 被 g 淹没，优先队列退化为层序",
            "效率与最优性必须显式权衡"]:
    pp = tf.add_paragraph()
    pp.space_before = Pt(7)
    pp.line_spacing = 1.3
    run(pp, "· ", 11.5, True, ACC)
    run(pp, txt, 11.5, False, BODY)

kv_strip(s, [("A* 零启发", "26.45"), ("A* 学习型 h", "10.30"),
             ("A* GA 优化 h", "8.45"), ("相对 BFS 降幅", "−68%")], t=6.28)

# ---------------------------------------------------------------- 6 机器学习
s = prs.slides.add_slide(BLANK)
header(s, "03-2  MACHINE LEARNING  ·  第七章", "让启发式从数据里长出来", 6)
bullets(s, [
    ("把“这一步是否通向答案”当作**二分类**：路径上的状态为正例，其余为负例", 0),
    ("样本：12 训练查询 → **1570 状态（正例 3.95%）**；8 测试查询 → 937 状态", 0),
    ("特征 6 维：类型匹配、末跳关系匹配、类型先验、关系先验、节点度、已用跳数比", 0),
    ("两个模型：逻辑回归（平滑加权）与决策树 ID3（合取规则、可读）", 0),
], t=1.55, size=15, gap=11, w=5.85)
pic = picture(s, os.path.join(FIG, "fig_confusion.png"), 7.15, 1.5, 5.2, 3.4)
caption_below(s, "图 7-1　测试集 937 条状态上的混淆矩阵", pic)
kv_strip(s, [("LR 的 AUC", "0.962"), ("LR 的召回", "1.00"),
             ("DT 的 F1", "0.658"), ("DT 准确率", "0.971")], t=5.75, l=1.08, w=6.2)

# ---------------------------------------------------------------- 7 GA
s = prs.slides.add_slide(BLANK)
header(s, "03-3  EVOLUTION  ·  第六章", "遗传算法：端到端调启发式权重", 7)
pic = picture(s, os.path.join(FIG, "fig_ga.png"), 1.0, 1.62, 7.0, 4.1)
caption_below(s, "图 6-1　适应度收敛曲线（种群 24，24 代）", pic)
bullets(s, [
    ("实数编码 6 维向量 w∈[−4,4]；锦标赛 + **BLX-α** + 高斯变异 + 精英保留", 0),
    ("适应度 **60·成功率 − 1.8·扩展量 − 4·跳数 − 稀疏正则**", 0),
    ("为什么不用梯度：F(w) 依赖 A* 的离散弹出顺序，不可微", 0),
    ("24 代 / **526 次评估 / 538 ms**；扩展量 10.30 → **8.45**", 0),
    ("前 3 代快速爬升，之后平台期：成功率饱和、地形平坦", 0),
], l=8.2, t=1.62, w=4.1, size=12.5, gap=10)
kv_strip(s, [("第 0 代最优", "37.26"), ("末代最优", "39.67"),
             ("评估次数", "526"), ("回代扩展量", "8.45")], t=6.3)

# ---------------------------------------------------------------- 8 MCTS
s = prs.slides.add_slide(BLANK)
header(s, "03-4  MCTS  ·  第六章", "蒙特卡洛树搜索：另一种搜索范式", 8)
tf = tb(s, 1.08, 1.55, 11.2, 0.55)
p = tf.paragraphs[0]
run(p, "UCT = 利用项 Q/N + 探索项 c·√(lnN/N)：既聚焦有希望的分支，又保留探索。", 15, False, BODY)
pic = picture(s, os.path.join(FIG, "fig_mcts_budget.png"), 1.0, 2.2, 6.4, 3.7)
caption_below(s, "图 5-3　迭代预算与搜索代价：50 次迭代即 100% 命中", pic)
bullets(s, [
    ("rollout 不是纯随机：按 **1/(1+h)** 加权抽样，否则回报几乎全为 0", 0),
    ("回报 **1 − 0.05·depth**，让更短的解拿更高分", 0),
    ("c：0.2→2.0 时扩展 21.6→129.4，**探索系数极度敏感**", 0),
    ("预算：50→800 迭代，命中率恒为 100%，代价却翻 4 倍", 0),
    ("定位：不依赖可采纳性、可随时中止（anytime）", 0),
], l=7.75, t=2.2, w=4.5, size=12.5, gap=10)

# ---------------------------------------------------------------- 9 主实验
s = prs.slides.add_slide(BLANK)
header(s, "04-1  EXPERIMENT", "七类策略在同一基准上的对比", 9)
pic = picture(s, os.path.join(FIG, "fig_search_compare.png"), 0.85, 1.42, 11.6, 4.1)
caption_below(s, "图 5-1　20 条多跳查询上的平均扩展节点数与答案命中率", pic)
kv_strip(s, [("BFS", "26.45"), ("A* 学习h", "10.30"), ("A* GA h", "8.45"),
             ("MCTS", "49.55"), ("留出集A*", "13.38")], t=6.12)

# ---------------------------------------------------------------- 10 权衡
s = prs.slides.add_slide(BLANK)
header(s, "04-2  TRADE-OFF", "加权 A*：效率与正确性不可兼得", 10)
pic = picture(s, os.path.join(FIG, "fig_tradeoff.png"), 0.9, 1.6, 6.6, 4.0)
caption_below(s, "图 5-2　w 从 1.0 增至 3.0 时的扩展量与命中率", pic)
bullets(s, [
    ("w=1.4 是**甜点**：扩展 7.75，命中与最优率仍为 100%", 0),
    ("w=1.6 / 2.0 各有 2 条查询停在“合理但非标准答案”的实体上 → 90%", 0),
    ("w=3.0 扩展最少（6.45），但 1 条路径比最优长 1 跳", 0),
    ("原因：多个合理答案 + 金标准粒度 → 命中率**非单调**", 0),
    ("工程结论：w 必须可配置，并用硬校验兜底，不能默认取大", 0),
], l=7.8, t=1.62, w=4.45, size=13, gap=11)

# ---------------------------------------------------------------- 11 DEMO 工作台
s = prs.slides.add_slide(BLANK)
header(s, "05-1  DEMO", "系统运行：推理工作台", 11)
picture(s, os.path.join(SHOT, "shot_workbench.png"), 0.75, 1.38, 8.9, 5.0, border=True)
bullets(s, [
    ("左侧：提问、**策略切换**、跳数预算", 0),
    ("右侧：结论 + 置信度 + 证据链", 0),
    ("搜索轨迹：扩展顺序编号，命中节点高亮", 0),
    ("解释：为什么是这条路径", 0),
    ("候选答案与解析细节可核对", 0),
], l=9.85, t=1.8, w=3.05, size=12.5, gap=7)

# ---------------------------------------------------------------- 12 DEMO 反思
s = prs.slides.add_slide(BLANK)
header(s, "05-2  DEMO", "反思机制：把失败变成可解释的失败", 12)
picture(s, os.path.join(SHOT, "shot_reflect.png"), 0.75, 1.38, 8.9, 5.0, border=True)
bullets(s, [
    ("预算收紧到 3 跳 + DFS → **失败**", 0),
    ("一级反思：回退 BFS，复核是不是策略错", 0),
    ("二级反思：放宽 3→5 跳，重新规划 → **成功**", 0),
    ("全程 7.3 ms，两次反思合计 0.11 ms", 0),
    ("真无解时如实报告，不编造路径", 0),
], l=9.85, t=1.8, w=3.05, size=12.5, gap=7)

# ---------------------------------------------------------------- 13 结论
s = prs.slides.add_slide(BLANK)
header(s, "06  CONCLUSION", "结论与局限", 13)
concl = [
    ("启发式的质量决定一切", "同框架下 A* 扩展量 26.45 → 10.30 → 8.45，算法名字不带来加速"),
    ("端到端 ≠ 逐点最优", "逻辑回归与 GA 在“已用跳数比”上符号相反，说明分类最优不等于搜索最优"),
    ("反思让失败可解释", "策略回退与约束放宽各 0.05 ms，却决定了答案可用与否"),
]
y = 1.7
for i, (h, d) in enumerate(concl):
    rect(s, 1.08, y, 0.055, 0.92, ACC if i % 2 == 0 else ACC2)
    tf = tb(s, 1.32, y - 0.03, 10.9, 0.4)
    run(tf.paragraphs[0], h, 17, True, INK)
    tf = tb(s, 1.32, y + 0.36, 10.9, 0.5)
    run(tf.paragraphs[0], d, 13, False, BODY)
    y += 1.22
rect(s, 1.08, 5.42, 11.2, 1.25, LIGHT)
tf = tb(s, 1.32, 5.52, 10.8, 1.05)
p = tf.paragraphs[0]
run(p, "局限：", 12.5, True, ACC)
run(p, "图谱规模小（85 实体），毫秒级差异易被常数开销掩盖；金标准粒度导致命中率非单调；"
       "解析仍为规则实现；未处理时序与不确定性。", 12.5, False, BODY)
p2 = tf.add_paragraph()
p2.space_before = Pt(4)
run(p2, "后续：真实工单图谱 → 大模型解析 + 算法校验 → 概率边与最大可信度路径。", 12.5, False, MUTED)

# ---------------------------------------------------------------- 14 结束
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, W, 0.16, INK)
rect(s, 0, 0.16, 3.1, 0.05, ACC)
tf = tb(s, 1.05, 2.55, 11.2, 0.9)
run(tf.paragraphs[0], "谢谢，请老师指正", 40, True, INK)
tf = tb(s, 1.05, 3.65, 11.2, 0.9)
p = tf.paragraphs[0]
run(p, "代码与报告：人工智能课程报告_第三次_知识图谱多跳推理智能体.docx　·　源码目录 kg-multihop-reasoner/", 13, False, MUTED)
kv_strip(s, [("策略对比", "7 类"), ("查询基准", "20 条"), ("单元测试", "20 条"),
             ("实验耗时", "4 s"), ("报告", "43 页")], t=5.2)

prs.save(OUT)
print("saved", OUT, os.path.getsize(OUT))
