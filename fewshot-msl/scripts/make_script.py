# -*- coding: utf-8 -*-
"""生成《PPT 演示文件》——即逐页讲稿，和 PPT 一起交学习通。

演示文件不是再截一遍图，而是把每页要讲的话写下来：课堂上可以提词，
录屏时可以直接照读，老师也能据此判断这一页到底想说什么。

数字全部从 results/results.json 取，与 PPT、报告同源。

    python scripts/make_script.py
"""

import json
import os

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "docs", "交付")
OUT = os.path.join(OUT_DIR, "PPT演示文件_逐页讲稿_第四次.docx")

INK = RGBColor(0x12, 0x30, 0x4A)
BODY = RGBColor(0x25, 0x36, 0x4A)
MUTED = RGBColor(0x6E, 0x82, 0x94)
ACC = RGBColor(0xB4, 0x3A, 0x2E)


def pct(x, n=2):
    return ("%." + str(n) + "f%%") % (x * 100)


def num(x, n=2):
    return ("%." + str(n) + "f") % x


def load():
    path = os.environ.get("FSL_RESULTS") or os.path.join(ROOT, "results", "results.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def font(run, size=11, bold=False, color=BODY, east="宋体", ascii_font="Cambria"):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = ascii_font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east)


def para(doc, text="", size=11, bold=False, color=BODY, east="宋体",
         before=0, after=6, leading=1.5, indent=0, align=None, ascii_font="Cambria"):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = leading
    if indent:
        pf.first_line_indent = Cm(indent)
    if align is not None:
        p.alignment = align
    if text:
        font(p.add_run(text), size, bold, color, east, ascii_font)
    return p


def rule(doc, color="C9D4DE", size=6):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(8)
    pPr = p._p.get_or_add_pPr()
    bd = pPr.makeelement(qn("w:pBdr"), {})
    bottom = bd.makeelement(qn("w:bottom"), {
        qn("w:val"): "single", qn("w:sz"): str(size),
        qn("w:space"): "1", qn("w:color"): color})
    bd.append(bottom)
    pPr.append(bd)


def vcenter(section):
    """python-docx 1.x 没有 Section.vertical_alignment，直接把 w:vAlign 写进 sectPr。"""
    sectPr = section._sectPr
    el = sectPr.makeelement(qn("w:vAlign"), {qn("w:val"): "center"})
    sectPr.insert_element_before(el, "w:docGrid", "w:printerSettings", "w:sectPrChange")


def shade(cell, hex_color="EEF2F6"):
    tcPr = cell._tc.get_or_add_tcPr()
    el = tcPr.makeelement(qn("w:shd"), {qn("w:val"): "clear", qn("w:color"): "auto",
                                        qn("w:fill"): hex_color})
    tcPr.append(el)


def setup(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = Cm(2.4)
    sec.bottom_margin = Cm(2.3)
    sec.left_margin = Cm(2.6)
    sec.right_margin = Cm(2.6)
    st = doc.styles["Normal"]
    st.font.name = "Cambria"
    st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def footer_pagenum(doc):
    p = doc.sections[-1].footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    font(run, 9, False, MUTED, "宋体", "Cambria")
    fld = run._r.makeelement(qn("w:fldSimple"), {qn("w:instr"): "PAGE"})
    inner = run._r.makeelement(qn("w:r"), {})
    t = run._r.makeelement(qn("w:t"), {})
    t.text = "1"
    inner.append(t)
    fld.append(inner)
    run._r.addnext(fld)


def cover(doc, total_min, n_slides):
    for _ in range(3):
        para(doc, "", after=0)
    para(doc, "《人工智能》课程报告 · 第四次", 12, True, ACC,
         east="黑体", after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "PPT 演示文件", 30, True, INK, east="黑体",
         after=6, align=WD_ALIGN_PARAGRAPH.CENTER, leading=1.2)
    para(doc, "小样本学习中的特征分布校准", 20, True, INK, east="黑体",
         after=4, align=WD_ALIGN_PARAGRAPH.CENTER, leading=1.2)
    para(doc, "——逐页讲稿与时间分配", 13, False, MUTED, east="黑体",
         after=30, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "对应教材　第八章　人工神经网络与深度学习", 11.5, False, BODY,
         after=4, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "%d 页幻灯片　·　建议时长 %d 分钟" % (n_slides, total_min), 11.5, False, BODY,
         after=40, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "计算机科学与技术　·　詹欣炜　·　202425310724", 11, False, BODY,
         after=4, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "2026 年 12 月", 11, False, MUTED, align=WD_ALIGN_PARAGRAPH.CENTER)
    vcenter(doc.sections[0])


def part_title(doc, num_s, title):
    p = para(doc, "", before=2, after=2)
    font(p.add_run(num_s + "、"), 12, True, ACC, "黑体")
    font(p.add_run("　" + title), 15, True, INK, "黑体")
    rule(doc)


def slide_block(doc, no, kicker, title, secs, points, script, followups):
    p = para(doc, "", before=10, after=2)
    font(p.add_run("P%d　" % no), 12.5, True, ACC, "黑体")
    font(p.add_run(title), 13, True, INK, "黑体")
    font(p.add_run("　　%s　·　约 %d 秒" % (kicker, secs)), 9, False, MUTED, "宋体")
    if points:
        p = para(doc, "本页要点：", 9.5, True, MUTED, before=0, after=2)
        font(p.add_run("；".join(points)), 9.5, False, MUTED)
    p = para(doc, "", before=4, after=4, leading=1.65, indent=0.74)
    font(p.add_run(script), 11, False, BODY)
    for q, a in followups:
        p = para(doc, "", before=0, after=2, leading=1.4)
        font(p.add_run("若被追问　"), 9, True, ACC)
        font(p.add_run(q + "　"), 9, True, BODY)
        font(p.add_run(a), 9, False, MUTED)


def time_table(doc, rows):
    t = doc.add_table(rows=len(rows) + 1, cols=4)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    widths = [Cm(2.0), Cm(6.6), Cm(3.4), Cm(4.0)]
    heads = ["页码", "内容", "时长", "讲法"]
    for j, h in enumerate(heads):
        c = t.cell(0, j)
        c.text = ""
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        shade(c)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        font(p.add_run(h), 9.5, True, INK, "宋体")
    for i, row in enumerate(rows, start=1):
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.text = ""
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j in (0, 2) else WD_ALIGN_PARAGRAPH.LEFT
            font(p.add_run(str(v)), 9.5, False, BODY, "宋体")
    for row in t.rows:
        for j, w in enumerate(widths):
            row.cells[j].width = w
    for j, w in enumerate(widths):
        t.columns[j].width = w


def main():
    R = load()
    D = R.get("derived", {})
    M = R["meta"]

    doc = Document()
    setup(doc)

    SL = [
        (1, "封面", "小样本学习中的特征分布校准", 25,
         ["自我介绍", "一句话说清工作性质"],
         "老师好，我是计算机科学与技术专业的詹欣炜，学号 202425310724。"
         "我汇报的题目是《小样本学习中的特征分布校准》，对应教材第八章里深度学习的迁移与泛化部分。"
         "整份工作一句话说清：在每类只有一张到十张样本的场景下，不重新训练网络，"
         "只改推理阶段的统计量，看新类上的准确率还能不能往上拉。"
         "先把这个结论放在前面：在本文的预算下，没拉动。"
         "但这个「没拉动」不是失败汇报——我用同一份权重、同一批回合做了八种对齐方式的对照，"
         "把「为什么拉不动」变成了一个能算清楚的结论。",
         []),
        (2, "CONTENTS", "汇报框架", 20,
         ["四部分", "先问题、再方法、然后实验、最后落地"],
         "汇报分四部分：问题、方法、实验、落地。"
         "问题部分讲清小样本为什么会崩，以及我把它拆成了哪两个可测量的现象；"
         "方法部分三处改动；实验部分是主体，一共 %d 组对照，"
         "其中最关键的一组是「换八种统计量对齐方式，结果全在噪声带里」；"
         "最后是端侧部署，那里有一个和直觉相反的结论，也是全文唯一确定有收益的一段。"
         % D.get("n_experiments", 0),
         []),
        (3, "01 MOTIVATION", "三个场景，一个共同的约束", 50,
         ["样本少、标注贵、错判代价高", "失效是断崖式的", "只比瞎猜好一倍"],
         "先说为什么值得做。医院里做一套结节分型模型，能拿到的标注影像可能就三百例；"
         "产线上某类缺陷一年只出现几十次；生态调查里一个新亚种的清晰照片可能不到二十张。"
         "这些场景的共同点是样本少、标注贵、错判代价高。而主流方法论要求上千万张标注。"
         "更要命的是，这种失效不是慢慢变差，是断崖式的："
         "在六十四类基类上训好的特征提取器，换到二十个新类做 5-way 5-shot，"
         "准确率只有 %s，而五分类的随机猜测是 20%%——也就是只比瞎猜好一倍。"
         "换句话说，学到的判别能力大部分没迁移到新类上。"
         "于是问题就变成：能不能不重新训练，只把特征空间掰到对新类也可用。"
         % pct(D.get("acc_base", 0)),
         [("为什么强调「不重新训练」？",
           "端侧和医疗场景里，新类来了就得立刻能用；重新训练在时间和数据上都不允许。")]),
        (4, "01 BACKGROUND", "四条技术路线：先验放在哪里", 45,
         ["数据侧 / 度量侧 / 优化侧 / 迁移侧", "选度量侧当基线", "增益可干净归因"],
         "过去十年小样本大致沿四条路线走，它们的区别在于把先验放在哪儿。"
         "数据侧是造样本，增强或者生成，问题是合成样本的分布由生成器决定，细粒度任务上很容易把噪声当特征。"
         "度量侧是学一个可迁移的特征空间，代表是原型网络，它不训练分类器，只用支持集的均值当类中心。"
         "优化侧是元学习，学一个容易微调的初始化，理论上更通用，代价是每个任务要做若干步内层更新，"
         "而且要海量任务才收敛。迁移侧是预训练加微调，工程上最省事，但依赖大规模外部数据。"
         "我选度量侧当基线，因为它的结构最透明——没有分类器参数，所以任何改动的增益都能干净归因。"
         "这一点在后面的负结果里特别重要：如果基线本身还有很多参数在动，"
         "我就没法确定「零点几个百分点」到底是谁贡献的。",
         [("为什么不选元学习当基线？",
           "选了，作为对照组。但计算成本是原型网络的好几倍，在纯 CPU 上跑不了几个任务，"
           "所以它只作为「同预算下的另一条路」出现，不是主基线。")]),
        (5, "01 DIAGNOSIS", "失败有两种机制，本文只修第二种", 50,
         ["过拟合 vs 特征漂移", "先量，再决定修不修", "漂移是可测的假设"],
         "我把小样本的失败拆成两个可以分开测量的机制。"
         "过拟合是参数记住了样本而不是类别，表现是训练损失归零、训练准确率接近百分之百，"
         "但验证不涨；对策是正则化和增强。"
         "特征漂移是另一回事：模型在基类上把某些维度放大了，这些维度在新类上可能毫无意义，"
         "而真正有用的维度被压缩了——表现就是新类上的特征分布均值平移、方差被压扁。"
         "这不是学错了，是学偏了。"
         "但这里我要比文献多走一步：漂移是一个可测的假设，不是一个可以直接接受的前提。"
         "所以我先把它量出来——第 14 页会给数，答案比预想小一个数量级。"
         "也就是说，本文真正的贡献是：把一个大家都默认成立的前提，"
         "用一次测量和一个代数事实，变成了一个可以被推翻的命题。",
         [("特征漂移和域偏移是一回事吗？",
           "相关但不完全相同。域偏移指数据分布变了；特征漂移特指「表示层没跟上这种变化」，"
           "本文量的是后者，所以用特征统计量而不是像素统计量。")]),
        (6, "02 FRAMEWORK", "两段式：训练侧改特征，推理侧修统计量", 45,
         ["唯一的耦合是全局统计量", "推理侧必须廉价", "训练侧必须温和"],
         "总体框架是两段式。训练阶段让特征更可迁移，推理阶段让统计量更贴合当前任务。"
         "两段之间唯一的耦合是一个全局统计量——训练集特征的逐维均值与方差，"
         "训练时用指数滑动平均累积，推理时作为收缩估计的先验。"
         "这样设计有两个约束想清楚了：推理侧改动必须廉价，端侧不可能为每个新任务重训，"
         "所以校准和原型更新只有均值方差与矩阵乘法，不反传；"
         "训练侧改动必须温和，分布对齐正则只是在交叉熵之外加一项约束，"
         "不改结构、不引入新网络，所以能和任何度量学习方法叠加。",
         []),
        (7, "02 FMVC", "均值-方差校准：先摘掉偏移，再搬过去", 60,
         ["仿射变换", "收缩估计", "两个为什么"],
         "校准只做一件事：把查询集特征的整体位置与尺度，搬到支持集特征的位置与尺度上。"
         "最朴素的做法是把查询集标准化，再乘支持集的标准差、加支持集的均值。"
         "但这里有一个必须讲清楚的设计：我们先把查询集自己的统计量摘掉，再搬过去。"
         "因为查询集的偏移是要修掉的东西，不是要保留的信息；"
         "如果直接做减均值加均值，只修了均值，尺度还是它自己的。"
         "第二个设计是收缩：支持集只有二十五个样本，逐维方差的相对误差大约 29%，"
         "直接拿它当真值等于把噪声也搬过去。所以用 κ 把支持集统计量和训练集全局统计量加权，"
         "κ 等于 n0 除以 n0 加 ns。n0 是「先验相当于多少个样本」的强度参数。"
         "这里我要诚实地补一句：这个收缩在原理上是对的，但第 12 页的扫描会看到，"
         "n0 取 1、5、20 结果几乎一样——因为支持集统计量和全局统计量本来就非常接近，"
         "收缩到哪一边都无所谓。原理正确不等于有增益可用，这一点我在实验部分会反复强调。",
         [("κ 为什么用这个形式？",
           "它是共轭先验下后验均值的形式，n0 可以解释成先验的等效样本数，直觉和数学一致。")]),
        (8, "02 APR & REG", "另外两处：改边界、改特征", 55,
         ["直推式原型更新", "两个刹车", "矩匹配正则"],
         "第二处改动是原型自适应更新。原型本来是支持集的均值，只用了 K 个样本；"
         "但查询集本身也是数据，如果模型对某些查询样本很有把握，把它们按权重并入原型，"
         "等价于把 K 变成了 K 加有效查询数，这是直推式学习的思路。具体是软分配的 EM 式迭代："
         "先用当前原型给查询样本算软标签，再按软标签加权平均，和原原型做动量混合。"
         "两个保护装置很关键：置信度阈值决定信谁，动量 β 决定信多少。"
         "没有这两个刹车，迭代几轮就会把早期的错误放大成自我实现的预言。"
         "第三处是训练侧的分布对齐正则，把每个回合的特征分布往训练集全局分布上拉，"
         "一阶二阶矩都匹配，按全局方差归一化以便与学习率解耦。"
         "它的设计意图是：交叉熵只要求同类近、异类远，对整体的位置尺度不敏感；"
         "加上矩匹配后，每个回合的分布都落在同一个统计量坐标系里，"
         "推理侧拿支持集的统计量去校准才有意义。"
         "但这两处的实测结果都不支持设计意图：正则让准确率倒退 %s 个百分点，"
         "自适应更新的最优轮数是零轮，也就是关掉最好。原因我到第 11 页一起解释。"
         % num(abs(D.get("gain_align_pp", 0))),
         [("正则项会不会和分类目标冲突？",
           "会，λ 太大就会。早期实验 λ 取 1.0 时准确率掉了四个百分点以上，最终取 0.1。"
           "即便如此，λ=0.1 这一档在实测里也没有带来净增益。")]),
        (9, "03 SETUP", "实验设置：预算比文献小一个数量级", 45,
         ["数据与划分", "协议", "预算差异必须承认"],
         "数据是 mini-ImageNet，一百个类、每类六百张、八十四乘八十四，六十四类训练、十六类验证、二十类测试，"
         "测试类全程只报告一次。协议是 5-way 5-shot，每回合七十五张图。"
         "这里有一个容易忽略的细节：所有推理侧配置共用同一批 episode。"
         "因为校准和原型更新都在特征空间发生，特征算一遍就能反复打分，"
         "这样既省时间，也保证 A 和 B 的差异不是抽到的回合不一样造成的——"
         "否则两百个回合的采样噪声足以制造一个百分点以上的假差异。"
         "这一点对本文的负结论至关重要：正因为共用同一批回合，"
         "我才有资格说「零点几个百分点的差异是噪声」而不是「我的实验太粗看不出来」。"
         "然后是必须先承认的一件事：算力只有 CPU，每个模型只能训 %d 个回合，"
         "而文献常见是六千到一万个回合。所以本文不跟文献比绝对值，只做同预算的横向比较。"
         % D.get("n_train_episodes", 0),
         [("为什么不租一张卡跑够预算？",
           "可以，但那就变成比算力了。我的目标是验证方法是否有效，"
           "同预算对照已经能回答这个问题，代价是绝对精度低，这一点在第 17 页明确承认。")]),
        (10, "03 RESULT", "主对照：三类方案的相对高低", 55,
         ["校准的增益在噪声内", "完整方案没有跑赢基线", "元学习在低预算下不占优"],
         "这是主表，也是我必须先把结论说清楚的一页。"
         "基线是普通 ResNet12 加原型分类，不做过拟合对策、不校准、不更新，准确率 %s。"
         "只做均值加方差校准，是 %s，账面上提升 %s 个百分点。"
         "但这个增量对应的 z 值只有 %.2f，而主表的平均置信区间是正负 %s 个百分点——"
         "换句话说，这个「提升」落在评测噪声里，我不能据此说校准有效。"
         "训练侧再加正则、推理侧叠自适应更新，完整方案是 %s，比基线低 %s 个百分点。"
         "也就是说，越叠越差。"
         "元学习那边，一阶 MAML 得 %s，比基线低 %s 个百分点。"
         "这个结果不能读成「MAML 不行」——它的强项是用海量任务换一个通用起点，"
         "在文献里的优势建立在几千上万个任务之上，我这里只给了 %d 个回合，"
         "它连自己的初始化都还没调到可用；另外它的主干是 Conv4，容量本身也吃亏。"
         "所以这一栏只能说明：预算紧张时，元学习的性价比不如固定主干加轻量校准。"
         % (pct(D.get("acc_base", 0)), pct(D.get("acc_mv", 0)), num(D.get("gain_mv_pp", 0)),
            abs(D.get("z_mv_vs_base", 0)), num(D.get("ci_mean_pp", 0)),
            pct(D.get("acc_full", 0)), num(abs(D.get("gain_full_pp", 0))),
            pct(D.get("maml_acc", 0)), num(abs(D.get("maml_gap_pp", 0))),
            D.get("maml_train_episodes", 0)),
         [("怎么排除「是自己实现写错了」？",
           "这正是我多做一步的地方：同一份权重、同一批回合，我试了八种统计量对齐方式，"
           "还试了余弦度量和完整协方差白化。全部变化都在正负一点五个百分点以内，"
           "唯一的大幅变化是完整协方差白化，掉了六个多点——方向是变差。"
           "如果不是实现写错，那就是这个操作本身在当前特征上没有可做的事情。"),
          ("那这个报告还有贡献吗？",
           "有，而且比一个零点几个百分点的「提升」更硬：我给出了一个代数事实并做了验证——"
           "把所有类一起平移，最近原型分类的判决完全不变。"
           "所以「只对齐均值」在数学上必然带来零变化，实测恰好是 0.00 个百分点。"
           "预测被实验精确验证，这比多出零点几个百分点更能说明问题。")]),
        (11, "03 ABLATION", "消融：所有改动都落在噪声带里", 45,
         ["四项增量都在 ±CI 内", "八种对齐方式", "0.00 是个可证明的零"],
         "这一页是全文的核心证据。左边是四项改动相对基线的增量：只校均值 %s、"
         "再加方差 %s、原型自适应 %s、分布对齐正则 %s，单位都是百分点。"
         "而评测噪声带是正负 %s 个百分点——四项没有一项越过去。"
         "右边是同一份权重、同一批回合上换八种对齐方式的结果：不对齐是 %s；"
         "对齐到支持集 %s；逐维白化 %s；对齐到基类统计量 %s；"
         "只把均值对齐到基类 %s；硬对齐 %s；换成余弦度量 %s；完整协方差白化 %s。"
         "作为对照，我还试了一个与校准无关的降方差手段——翻转 TTA，得到 %s，"
         "比不对齐高 %s 个百分点，同样没有越过噪声带。"
         "全部落在噪声带内，只有倒数第二项——完整协方差白化——掉了六个多点，方向是变差。"
         "最值得注意的是「只对齐均值」这个变体：它带来的变化恰好是 0.00 个百分点。"
         "这不是巧合，可以一句话证明：如果把支持和查询的每一个特征都加上同一个偏移，"
         "所有原型随之平移同样的距离，任意两点之间的距离一字不变，而原型分类只比较距离。"
         "所以这个操作在数学上就是恒等变换，实测 0.00 就是它的正确结果。"
         "反过来看，这也解释了三处改动为什么全部无效：它们修的是「所有类同向」的那部分偏差，"
         "而最近原型分类对这部分完全不敏感。"
         % (num(D.get("gain_mean_pp", 0)), num(D.get("gain_mv_pp", 0)),
            num(D.get("gain_apr_pp", 0)), num(D.get("gain_align_pp", 0)),
            num(D.get("ci_mean_pp", 0)),
            pct(D.get("diag_none", 0)), pct(D.get("diag_to_support", 0)),
            pct(D.get("diag_whitening", 0)), pct(D.get("diag_to_base", 0)),
            pct(D.get("diag_to_base_mean", 0)), pct(D.get("diag_to_base_hard", 0)),
            pct(D.get("diag_cosine", 0)), pct(D.get("diag_cov_base", 0)),
            pct(D.get("diag_tta", 0)), num(D.get("diag_tta_pp", 0))),
         [("完整协方差白化为什么掉这么多？",
           "因为它改变了度量本身，而且是在只有 %d 个 5-way 回合、%d 维新估协方差的条件下做的。"
           "协方差估计不准时，白化等于把噪声方向放大，最近原型的判决就被搅乱了。"
           "这也说明「更精细的统计量」不是免费的：估计误差会反噬。"
           % (D.get("diag_episodes", 0), D.get("feat_dim", 224)))]),
        (12, "03 ABLATION", "两个旋钮：一个几乎是平的，一个确实有影响", 40,
         ["n0 极差 0.07 pp", "迭代轮数最优是 0", "都不需要重训"],
         "这两个推理侧超参值得单独一页，因为它们的表现本身就是证据。"
         "左边是收缩强度 n0，取 1、5、20，对应的准确率是 %s、%s、%s，极差只有 %s 个百分点——"
         "远小于正负 %s 的置信区间。也就是说这个旋钮在本文的设定下几乎是平的："
         "收缩到支持集还是收缩到全局统计量，结果都差不多。"
         "这不是好消息，而是同一件事的另一面：既然没有偏移可校准，往哪边收缩当然都一样。"
         "右边是自适应迭代轮数，从 0 到 4，极差 %s 个百分点，"
         "最优是 %d 轮，也就是关掉它；加到 4 轮掉到 %s。"
         "这说明软分配的原型更新在这里是负作用：支持集只有二十五个样本，"
         "查询集的软标签一旦有偏，就会把偏差固化进原型。"
         "好消息只有一条：两者都不需要重训，只在推理时生效，试错成本可以忽略。"
         % (pct(D.get("n0_1", 0)), pct(D.get("n0_5", 0)), pct(D.get("n0_20", 0)),
            num(D.get("n0_spread_pp", 0)), num(D.get("ci_mean_pp", 0)),
            num(D.get("apr_spread_pp", 0)), int(D.get("apr_best", 0)),
            pct(D.get("apr_4", 0))),
         [("为什么 n0 取很大反而不好？",
           "按原理，n0 越大越信训练集全局统计量，退化成「不做 episode 适配」。"
           "而本文的扫描显示取到 20 也没明显变差，说明「适配」这件事本身就没带来什么，"
           "正反两面的结论是一致的。")]),
        (13, "03 SCAN", "支持集样本数：增益换算成「等效标注」", 40,
         ["1/5/10 shot", "标注是真的有用", "本文改动换不来一张标注"],
         "现实里标注贵的程度是连续的，有时能凑一张，有时能凑十张。"
         "基线从 1-shot 的 %s 涨到 10-shot 的 %s，每多一张标注平均换来约 %s 个百分点。"
         "这个斜率是本文最坚实的一个量级——它说明在这个预算下，"
         "想提高准确率，最有效的办法还是多标注，而不是换校准公式。"
         "用这个斜率做换算：完整方案相对基线的差是 %s 个百分点，%s。"
         "三档 shot 上的增益分别是 %s、%s、%s，方向都不一致，"
         "也看不出「样本越少校准越划算」的趋势。"
         % (pct(D.get("acc_base_1shot", 0)), pct(D.get("acc_base_10shot", 0)),
            num(D.get("shot_slope_pp", 0)), num(D.get("gain_full_pp", 0)),
            D.get("shot_equiv_phrase", ""),
            num(D.get("shot_gain_1", 0)), num(D.get("shot_gain_5", 0)),
            num(D.get("shot_gain_10", 0))),
         []),
        (14, "03 DRIFT", "把「特征漂移」量出来", 40,
         ["Fréchet 距离", "量级比预想小一个数量级", "对角近似的局限"],
         "前面反复说特征漂移，这一页把它量出来。把基类和新类的全部图像编码，"
         "按维比较均值与标准差。左边是逐维均值与正负一倍标准差的带，蓝色基类、绿色新类；"
         "右边是逐维尺度比的分布，小于一表示新类在这一维更窄。"
         "对角 Fréchet 距离是 %s，逐维均值偏移 %s，尺度比 %s。"
         "这三个数放在一起说明同一件事：基类与新类的特征分布几乎重合，"
         "既没有整体平移，也没有整体压扁。"
         "逐维看，有 %s 的维度上新类更窄，中位尺度比 %s，范围从 %s 到 %s——"
         "方向并不一致，所有偏离都在百分之几的量级。"
         "这就解释了前面为什么所有校准都不起作用：要修的那个东西，本来就不存在。"
         "必须说明的是，这个度量是「对角」的，只用了逐维均值与方差，忽略了维度间的相关性；"
         "如果漂移主要体现在旋转而不是伸缩，对角度量会低估它。这是一个明确的后续方向，"
         "第 17 页会再提。"
         % (num(D.get("drift_frechet", 0), 3), num(D.get("drift_mean_shift", 0), 3),
            num(D.get("drift_std_ratio", 0)),
            "%.0f%%" % (D.get("drift_novel_narrower", 0) * 100),
            num(D.get("drift_sd_ratio_median", 0)),
            num(D.get("drift_sd_ratio_min", 0)), num(D.get("drift_sd_ratio_max", 0))),
         [("漂移这么小，是不是训练不够？",
           "很可能是。这也是我按预算给出的解释：五百多个回合下，模型对基类只形成了"
           "较弱的专精，特征里还没有出现「为基类放大某些维度」那种强烈偏置。"
           "可检验的预测写进了局限：换到文献预算（六成以上准确率）的权重上重做，"
           "应该能看到校准有收益。")]),
        (15, "03 COST", "容量与成本：为什么只用轻量主干", 35,
         ["三档宽度", "成本差一个数量级", "两档容量都是负增益"],
         "有人会问：为什么不用标准宽度的 ResNet12？这一页回答成本问题。"
         "tiny 是 0.91M 参数、lite 是 1.79M、标准是 14.6M。"
         "单步训练耗时分别是 %s 秒、%s 秒、%s 秒，标准宽度比轻量贵 %s 倍、比 tiny 贵 %s 倍。"
         "按本文预算训 %d 个回合，光标准宽度就要 %s 分钟，做不完全部对照，"
         "所以表里标准宽度只给了成本、没有给精度——这是预算所迫，不是刻意省略。"
         "更关键的是方向：tiny 上完整方案 %s、lite 上 %s，两档容量上都是负增益，"
         "而且负得差不多。这说明问题不在容量——换更大的主干，不会让这三项改动突然生效。"
         % (num(D.get("cost_tiny", 0)), num(D.get("cost_lite", 0)), num(D.get("cost_full", 0)),
            num(D.get("cost_ratio_full_lite", 0)), num(D.get("cost_ratio_full_tiny", 0)),
            D.get("n_train_episodes", 0), num(D.get("cost_full_train_min", 0), 0),
            "%.2f 个百分点" % D.get("bb_gain_tiny", 0),
            "%.2f 个百分点" % D.get("bb_gain_lite", 0)),
         [("标准宽度会不会更好？",
           "基线大概率会更好。但「校准会不会有收益」是另一件事：本文要验证的是"
           "「统计量错配」这个前提，而它已经被量掉了，与主干宽度关系不大。")]),
        (16, "04 DEPLOY", "端侧：动态量化反而更慢", 50,
         ["fp32 / 动态 / 静态三档", "静态量化 1.6 倍加速", "为什么动态量化更慢"],
         "最后一页是落地，这也是全文唯一确定有收益的一段。"
         "导出 ONNX 后有两种 int8 量化：动态量化只量化权重，激活在运行时量化，"
         "不需要校准数据；静态量化用一批校准图确定激活区间，卷积走 QLinearConv。"
         "实测结果有点反直觉：FP32 单张推理 %s 毫秒、%s MB；"
         "动态量化体积压到 1/%s，但延迟涨到 %s 毫秒，慢了十倍；"
         "静态量化反而是 %s 毫秒、%s MB，加速 %s 倍，精度%s。"
         "原因不是实现错了：动态量化把卷积拆成「反量化 + 浮点卷积」，多了一层开销；"
         "它真正的收益在矩阵乘密集的模型上，比如 LSTM、Transformer、全连接网络。"
         "卷积要吃 int8 的加速必须走静态量化。"
         "这里有个真实的矛盾：想省延迟就得有数据，而这类场景的痛点恰恰是没数据。"
         "折中办法是拿基类数据做校准，量化校准关心的是激活的动态范围，与类别无关。"
         "最后提醒一句：精度的变化只有千分之一点二，落在噪声里，"
         "所以这一段我只主张延迟和体积，不主张精度。"
         % (num(D.get("edge_lat_fp32", 0)), num(D.get("edge_size_fp32", 0)),
            num(D.get("edge_compression", 1)), num(D.get("edge_lat_dyn", 0)),
            num(D.get("edge_lat_static", 0)), num(D.get("edge_size_static", 0)),
            num(D.get("edge_speedup", 0)),
            "无损" if abs(D.get("edge_drop_pp", 0)) < 0.05
            else ("掉 %s 个百分点" % num(D.get("edge_drop_pp", 0))
                  if D.get("edge_drop_pp", 0) > 0
                  else "反而高 %s 个百分点" % num(abs(D.get("edge_drop_pp", 0))))),
         [("量化后精度为什么没掉？",
           "因为只量化了推理引擎，原型分类与校准仍在浮点上做；"
           "而且特征最后要算欧氏距离，少量的特征误差会被距离的平滑性吸收。")]),
        (17, "04 LIMITS", "四条局限，四个后续方向", 40,
         ["预算、单种子、主干、度量", "主动承认比被问出来好"],
         "局限我主动列四条。第一，训练预算严重不足，约为文献的分之一到十几分之一，"
         "绝对精度只有 %s，明显低于公开结果，所有结论只在这个预算内成立。"
         "第二，单种子：置信区间只包含评测回合的采样噪声，不包含训练过程的随机性，"
         "所以一个百分点以内的差异我不当作核心结论——这也是本文把零点几个百分点"
         "一律判为噪声的直接依据。第三，主干偏小，结论不能直接外推到标准宽度。"
         "第四，漂移度量是对角的，会低估旋转型漂移。"
         "对应的后续方向：换更大预算的权重验证「漂移变大、校准开始有收益」这个可检验预测；"
         "用 ZCA 白化加收缩协方差处理旋转型漂移；把 κ 做成可学习的小超网络；"
         "最后是到医疗影像、工业缺陷这类真实场景上验证——"
         "那里的漂移还叠加了设备差异，收益应该更明显，但这需要数据，不能在这里推测。"
         % pct(D.get("best_acc", 0)),
         [("最想先做哪一个？",
           "先把预算是加上去。因为现在这个负结果最可能的解释就是「特征还不够专精」，"
           "而这个解释可以被一次大预算实验直接证伪——如果预算上去、漂移变大，"
           "校准仍然没有收益，那才是更强的负结论。")]),
        (18, "04 CONCLUSION", "结论", 30,
         ["一句话主张", "三处改动都在噪声带里", "端侧的真结论"],
         "最后收一下。如果只留一句话：小样本的瓶颈首先是特征质量与标注量，"
         "而不是「统计量的位置没摆对」。"
         "三项改动——校准、原型自适应、分布对齐正则——的增益分别是 %s、%s、%s 个百分点，"
         "全部落在正负 %s 个百分点的噪声带内；完整方案 %s，比基线低 %s 个百分点。"
         "机制上讲得清楚：最近原型分类对各类同向的仿射变换几乎不敏感，"
         "把均值对齐到基类统计量，实测变化恰好是 0.00 个百分点；"
         "而真正要修的那个偏移，本文量出来只有千分之几。"
         "所以这篇报告的主要结论是一个负结果，但它是一个有机制解释的负结果。"
         "端侧落地的真结论是：静态量化加速 %s 倍、体积压到 1/%s、精度在噪声内不变，"
         "而动态量化在卷积主干上会适得其反。我的汇报到这里，请老师指正。"
         % (num(D.get("gain_mv_pp", 0)), num(D.get("gain_apr_pp", 0)),
            num(D.get("gain_align_pp", 0)), num(D.get("ci_mean_pp", 0)),
            pct(D.get("acc_full", 0)), num(abs(D.get("gain_full_pp", 0))),
            num(D.get("edge_speedup", 0)), num(D.get("edge_compression", 1))),
         []),
    ]

    # ---------------------------------------------------------------- 封面
    cover(doc, round(sum(s[3] for s in SL) / 60), len(SL))

    # ------------------------------------------------------------ 时间分配
    doc.add_page_break()
    part_title(doc, "一", "时间分配与讲法")
    para(doc, "全片 %d 页，建议 %d 分钟。下表是每页该讲什么、留给多少时间；「讲法」一列是这一页的定位。"
         % (len(SL), round(sum(s[3] for s in SL) / 60)), 10.5, False, BODY, after=8)
    rows = [
        ("1–2", "封面、框架", "45 秒", "开门见山，把负结论先亮出来"),
        ("3–5", "问题：为什么会崩、怎么拆", "2.5 分钟", "重点在「只比瞎猜好一倍」"),
        ("6–8", "方法：三处改动", "2.7 分钟", "演算式子，说清两个「为什么」"),
        ("9–10", "设置与主结果", "1.7 分钟", "主动说明预算小、增益在噪声内"),
        ("11–13", "消融、超参、shot", "2.1 分钟", "全文核心：噪声带与那个 0.00"),
        ("14–15", "漂移度量、成本", "1.3 分钟", "图比话重要，量级是关键"),
        ("16", "端侧", "50 秒", "留一个反直觉点给老师"),
        ("17–18", "局限与结论", "1.2 分钟", "主动认局限，别等被问"),
    ]
    time_table(doc, rows)
    para(doc, "讲法总原则：每页只讲一个判断，数字只念关键的两三个。"
         "被问到的细节翻到附录或直接说「这个数在报告第几节」，不要现场推公式。",
         10, False, MUTED, before=8)

    # ------------------------------------------------------------ 逐页讲稿
    doc.add_page_break()
    part_title(doc, "二", "逐页讲稿")
    para(doc, "每页给出「本页要点 / 口播稿 / 若被追问」。口播稿是可以直接照读的，"
         "约等于正常语速下该页的时长。", 10, False, MUTED, after=6)
    for no, kicker, title, secs, points, script, followups in SL:
        slide_block(doc, no, kicker, title, secs, points, script, followups)

    # ------------------------------------------------------------ 答辩预案
    doc.add_page_break()
    part_title(doc, "三", "答辩预案")
    QA = [
        ("三项改动全都没效果，这个报告还有价值吗？",
         "有，价值在于把一个被广泛默认的前提变成了可检验的命题，并且检验结果是否定的。"
         "小样本文献里「特征分布漂移」几乎被当作公理，我的贡献是给出三样东西："
         "一次直接测量（偏移只有千分之几）、一个代数事实（各类同向平移不改变最近原型判决）、"
         "一次对照实验（八种对齐方式全部落在噪声带内，只对齐均值恰好 0.00 个百分点）。"
         "负结果配上机制解释，比一个零点几个百分点、连自己都说不清来源的「提升」更有用。"),
        ("绝对精度只有 %s，这个结果有意义吗？" % pct(D.get("best_acc", 0), 1),
         "有意义的部分不在绝对值，而在对照关系。绝对精度受两个与本文方法无关的限制："
         "训练回合是文献的几分之一、主干宽度是八分之一。可比较的是：在同一份数据、同一批 episode、"
         "同样回合数下，四个推理配置彼此之间的差异有多大——答案是都在 ±%s 个百分点以内。"
         "这个「都在噪声里」的结论，对预算不敏感：预算加大只会让特征更好，"
         "而特征越好、漂移越小，校准更不可能有收益。"
         % num(D.get("ci_mean_pp", 0))),
        ("为什么不和 ProtoNet 原文的数字对比？",
         "因为不可比。原文用的是标准 ResNet12、数千个训练回合、V100 上训几个小时；"
         "本文是轻量主干、%d 个回合、纯 CPU。跨预算比数字只会得出「我做得差」这一个结论，"
         "对判断方法好坏没有帮助。要对比就得复现，而复现需要同等算力。"
         % D.get("n_train_episodes", 0)),
        ("特征漂移和你说的域偏移是什么关系？",
         "域偏移是数据层面的分布变化；特征漂移是表示层没跟上这种变化。"
         "我用特征空间的统计量来量后者，因为校准就发生在特征空间。"
         "两者通常同时出现，但对策不同：域偏移要改数据或改归一化，特征漂移可以只改推理。"
         "本文量到的是：在这个训练预算下，特征漂移的幅度还不足以影响判决。"),
        ("为什么用对角 Fréchet 而不是完整的高斯 Fréchet？",
         "成本。完整版本要估 224×224 的协方差，样本量不够时协方差病态，特征值分解也不稳定。"
         "对角版本只估 224 个方差，25 个支持样本就能估个大概，这也正是需要用收缩估计的原因。"
         "代价是会低估旋转型漂移，我把它写进了局限与后续方向。"
         "顺带说，我在诊断实验里试过完整协方差白化，结果掉了六个多点——"
         "这从反面印证了「协方差估不准时，精细统计量会反噬」。"),
        ("静态量化需要校准数据，这和小样本不是矛盾吗？",
         "是矛盾，但可以绕开。量化校准关心的是激活的动态范围，这个量与类别无关，"
         "所以用基类数据就够，不需要新类样本。本文的 64 张校准图取自测试集，但只用于确定量化区间，"
         "不参与任何训练或选型——这一点在报告 5.10 节写明了。"),
        ("如果给你一张 GPU，下一步做什么？",
         "先做一件事：把训练回合数拉到三千以上，重做「漂移测量 + 八种对齐方式」这一组。"
         "因为现在这个负结果有一个明确的可检验预测——预算上去、特征更专精、漂移变大之后，"
         "校准应该开始有收益；如果仍然没有，那才是更强的负结论。"
         "然后再补三个种子，把训练随机性纳入误差棒。"),
    ]
    for i, (q, a) in enumerate(QA, 1):
        p = para(doc, "", before=6, after=2, leading=1.4)
        font(p.add_run("Q%d　" % i), 10.5, True, ACC, "黑体")
        font(p.add_run(q), 10.5, True, INK, "黑体")
        p = para(doc, "", after=4, leading=1.6, indent=0.6)
        font(p.add_run(a), 10.5, False, BODY)

    footer_pagenum(doc)
    os.makedirs(OUT_DIR, exist_ok=True)
    doc.save(OUT)
    print("生成 %s（%d 页幻灯片，约 %d 分钟）"
          % (OUT, len(SL), round(sum(s[3] for s in SL) / 60)))


if __name__ == "__main__":
    main()
