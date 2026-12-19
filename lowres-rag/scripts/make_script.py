# -*- coding: utf-8 -*-
"""生成《PPT 演示文件》——逐页讲稿，与 PPT 一起交。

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
OUT = os.path.join(OUT_DIR, "PPT演示文件_逐页讲稿_第五次.docx")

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
    para(doc, "《人工智能》课程报告 · 第五次", 12, True, ACC,
         east="黑体", after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "PPT 演示文件", 30, True, INK, east="黑体",
         after=6, align=WD_ALIGN_PARAGRAPH.CENTER, leading=1.2)
    para(doc, "面向低资源语言的大模型幻觉抑制", 19, True, INK, east="黑体",
         after=4, align=WD_ALIGN_PARAGRAPH.CENTER, leading=1.2)
    para(doc, "——逐页讲稿与时间分配", 13, False, MUTED, east="黑体",
         after=30, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "对应专题　大语言模型与检索增强生成（跨语言 RAG 方向）", 11.5, False, BODY,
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


# ================================================================== 逐页内容
def build_slides(D):
    q = lambda k, d=0.0: (D.get(k) if D.get(k) is not None else d)
    return [
        (1, "封面", "面向低资源语言的大模型幻觉抑制", 40,
         ["题目与副标题", "一句话说清做了什么"],
         "各位老师好，我报告的是第五次作业：面向低资源语言的大模型幻觉抑制。"
         "做法是给大模型配一套跨语言的检索增强——双语对比编码器负责把低资源语言的问题"
         "和英文证据对上，句级重排负责把候选排序修一修，最后加一个事实一致性校验分支，"
         "判定答案在证据里找不到依据时，改成拒答。",
         [("低资源语言具体指什么？",
           "本文指非洲的低资源语言。AfriQA 覆盖十种，我取了斯瓦希里语、约鲁巴语、豪萨语、"
           "契维语四种，理由是它们都用拉丁字母，可以排除字符集干扰；"
           "而且分属东非、西非两个语区，结论不至于只在某一地区成立。")]),

        (2, "01 问题", "它不会说不知道，它会把问题重写一遍", 55,
         ["0.5B 模型的实测行为", "拒答率与无据幻觉率"],
         "先看一个现象。我拿一个 0.5B 参数的指令模型，不给任何证据，直接用斯瓦希里语提问。"
         "它的拒答率只有 %s%%，也就是说绝大多数题目它都答了。"
         "但那些答案基本是把问题换一种说法重写一遍——语法看着像斯瓦希里语，内容在原地打转。"
         "这些字符在对应的英文证据里一个都找不到，占 %s%%。"
         "所以它不是答错，是答了但没根据，这就是本文要处理的幻觉。"
         % (q("llm_ab_no"), q("llm_hal_no")),
         [("为什么不换个更大的模型测？",
           "因为要在纯 CPU 环境里跑上百题，7B 级模型的时间成本承受不了。"
           "而且这里要的是对照关系：同一个模型在不同证据条件下的差异。"
           "0.5B 的绝对水平很低，这一点我在局限里写明了。")]),

        (3, "01 问题", "标准 RAG 直接搬过去，会断在三处", 60,
         ["词表、语义空间、知识库", "每一处都配一个实测数字"],
         "把标准 RAG 原样搬到低资源语言，会断在三处。第一处是词表：问题与英文文档几乎没有共同词，"
         "只剩下人名地名这类专名还能对上——BM25 在含专名的题上是 %s%%，不含专名的只剩 %s%%。"
         "第二处是语义空间：多语言编码器的跨语言对齐在低资源语言上其实没建立起来，"
         "零样本的 Recall@1 只有 %s%%，比字面匹配的 %s%% 还低。"
         "第三处是知识库：小且脏，%d 段里约三分之一是噪声，排序稍差就把噪声送进生成器。"
         % (q("r1_bm25_ent"), q("r1_bm25_noent"), q("r1_zero"), q("r1_bm25"), q("kb_size")),
         []),

        (4, "02 基线", "用了多语言模型不等于对齐已经成立", 60,
         ["逐语言对照", "英文提问作为诊断"],
         "这一页是最重要的基线图。四种语言上，零样本稠密检索全线低于字面匹配。"
         "但请注意一个诊断性的细节：同一个编码器，把问题换成英文译文，Recall@1 立刻到 %s%%，"
         "甚至略高于单语 BM25 的 %s%%。"
         "这说明模型的语义能力没有问题，缺的只是低资源语言那一侧到共享空间的映射。"
         "这个判断决定了后面该修哪里。"
         % (q("r1_zero_en"), q("r1_bm25_mono")),
         [("为什么 BM25 会这么强？",
           "因为知识库只有三千多段，而九成以上的问题里带着专有名词。"
           "在这种规模下人名几乎就是唯一标识符，字面命中就等于锁定段落。"
           "换成十万段、有大量重名的真实知识库，字面匹配的优势才会消失。")]),

        (5, "03 方案", "框架：三处改动，全部落在检索与校验", 50,
         ["三个部件的位置", "哪些可训练、哪些零参数"],
         "方案就是三处改动。编码器可训练，重排与校验不引入任何参数，全部在推理期完成。"
         "这样设计的好处是每个部件的作用可以单独量出来：换掉一个，其他都不动，"
         "指标变化就能归因到它身上。",
         []),

        (6, "03 方案", "① 双语对比语义编码器", 65,
         ["InfoNCE 与难负例", "斯瓦希里语留作零样本检验"],
         "编码器这一段的关键不是用对比学习这件事，而是两个具体决定。"
         "第一个是难负例：随机负例太容易，模型几步就能把它们推开，梯度随即消失；"
         "所以我先用微调前的双塔检索一遍，取每个问题排名前三十里非正确答案的前两个当难负例。"
         "第二个是训练语言里刻意不含斯瓦希里语。这样一来，斯瓦希里语在微调后的表现"
         "就不能解释成记住了训练过的语言，只能解释成跨语言对齐本身起了作用。"
         "训练用了 %d 对，%d 个 epoch，loss 从 %.2f 降到 %.2f。"
         % (q("train_pairs_all"), q("train_epochs"), q("train_loss_first"), q("train_loss")),
         [("为什么不用翻译把问题变成英文再检索？",
           "那依赖机器翻译质量，而低资源语言的翻译本身就是瓶颈。"
           "本文把人工英译当作上界参考单独列了一行，就是提醒它不是一个可实现的方案。")]),

        (7, "03 方案", "② 对比式重排：融合而不是替换", 55,
         ["句级 late interaction", "α 取 0.7 的理由"],
         "重排的做法是把段落重新打开：切句、逐句编码，用问题与该段最相似的前三句的相似度衡量相关性。"
         "这里我踩过一个坑：直接用 MaxSim 替换一阶段排序，效果反而变差。"
         "原因是单个句子的偶然匹配会把整段顶到前面。所以最后是融合：名次先验占七成，句级信号占三成。"
         "这个设计的另一面是它的天花板——重排只能在候选集里重新排队，"
         "候选集里没有的东西，它变不出来。",
         []),

        (8, "03 方案", "③ 事实一致性校验：三步，宁拒勿编", 60,
         ["字面、语义、修正三判据", "取向：宁可少答"],
         "校验分支做三步。第一步字面核对，看答案串能不能在证据里找到，顺便数一数有几段支持它。"
         "第二步语义核对，字面没中不代表错，可能只是改写了，这时看答案和证据句的跨语言相似度。"
         "第三步，判定无据时不让它直接输出，而是从证据里按类型规则重抽一个候选，抽不出就拒答。"
         "整套规则的取向是宁可少答也不编造，代价一定是覆盖率下降，后面会把这对数字一起给。",
         [("阈值 0.45 是怎么定的？",
           "在抽样上粗调得到的，没有做细致搜索。"
           "它的作用是区分证据本身不相关、和证据相关但答案被改写过这两种情况。"
           "这条界线偏保守，会让一部分改写型正确答案被拒答，这一点在局限里写了。")]),

        (9, "04 实验", "设置：单变量对照", 45,
         ["数据、知识库、系统数量", "为什么绝对指标不高"],
         "实验设置上只有一条原则：所有系统共用同一份知识库、同一批题目、同一个生成器，"
         "唯一变化的变量是怎么找证据、怎么验证据。这样做的代价是绝对指标不高，"
         "好处是每个百分点都能归因。检索侧 %d 题，生成侧因为要跑真实模型，降到 %d 题。"
         % (q("n_test"), q("llm_n")),
         []),

        (10, "04 实验", "检索：微调追上一大步，但没有超过字面匹配", 60,
         ["整体 Recall 对比", "单语上界的位置"],
         "这是检索的主结果。微调把跨语言召回从 %s%% 提到 %s%%，是全文最大的改进；"
         "但它仍然低于字面匹配的 %s%%。融合之后是 %s%%，只比 BM25 高 %s 个百分点，落在噪声里。"
         "最上面那条红线是单语上界 %s%%，也就是假设有完美翻译能拿到的水平，本文离它还有一段距离。"
         % (q("r1_zero"), q("r1_ft"), q("r1_bm25"), q("r1_hybrid_ft"),
            q("d_ft_hybrid_bm25"), q("r1_bm25_mono")),
         [("所以你的方法其实没有超过基线？",
           "在 Recall@1 上确实没有。本文能证明的是：对比微调把跨语言检索从完全不可用"
           "修到了接近字面匹配的水平，同时换来一个更有扩展性的方案——换语言不用改检索式。"
           "但准确率上没有超越，这一点我不打算含糊过去。")]),

        (11, "04 实验", "逐语言：增益来自对齐，不是记忆", 55,
         ["四语言对照表", "未训练语言的迁移"],
         "这张表是本文最想让人记住的。四种语言里，契维语训练对最多，增益也最大，%s 个点；"
         "约鲁巴语、豪萨语依次递减。但斯瓦希里语这一行是例外：它完全没有参与训练，"
         "却拿到了 %s 个点的提升，比训练过的豪萨语还高。"
         "这说明对比学习学到的确实有跨语言的成分。不过增益大小并不只由训练对数量决定，"
         "语言与英语的正字法距离可能也在起作用——这一点我没有做进一步拆解。"
         % (q("d_ft_zero_twi"), q("d_ft_zero_swa")),
         []),

        (12, "04 实验", "代价：单语能力被吃掉", 50,
         ["灾难性遗忘的量化", "工程后果"],
         "这一页讲代价。同一个编码器，把输入换成英文问题，微调前是 %s%%，微调后掉到 %s%%，"
         "少了 %s 个百分点。这是典型的灾难性遗忘：拿单语能力换跨语言能力。"
         "工程后果很直接——线上如果两种流量都有，要么保留两个模型，要么在目标函数里加一项单语保持。"
         "这类代价在只报告跨语言指标的论文里通常看不到，我觉得应该记在账上。"
         % (q("r1_zero_en"), q("r1_ft_en"), abs(q("d_ft_en_ft"))),
         [("这个退化能不能避免？",
           "可以缓解，但很难完全避免。常见做法是在混合训练集里加单语对比样本，"
           "或者加正则项约束原模型的输出分布。本文没做，因为时间预算全花在主实验上了。")]),

        (13, "04 实验", "重排与融合：两次空手而归", 55,
         ["Recall@1 完全不动", "机制解释"],
         "重排试了两次、两个阶段，结果一致：Recall@1 完全不动。"
         "机制是确定的——融合公式里名次先验让第一名领先第二名 0.35 分，"
         "而句级信号最多只能贡献 0.18，所以第一名几乎不可能被后位翻上来。"
         "换句话说，重排只能在前两名之后洗牌。融合也是同一个道理：零样本时它是负收益，"
         "微调后才变成微弱的正收益，同一方法随两路强弱翻转。"
         "所以我把结论写成：融合是锦上添花，不是雪中送炭。",
         []),

        (14, "04 实验", "训练轮数：增益与遗忘同时发生", 45,
         ["逐 epoch 的两条曲线", "为什么不拿测试集选型"],
         "因为出现英文能力下降这个现象，我把每个 epoch 的检查点都单独评了一遍。"
         "两条曲线同时发生：跨语言召回随轮数上升，英文召回随轮数下降。"
         "这里要说明一个取舍：数据只有 train 和 test，没有验证集，用测试集挑 epoch 就是信息泄露，"
         "所以我直接报告既定配置的结果，这张图只用来解释现象，不用来选型。",
         []),

        (15, "04 实验", "生成：有没有证据是量级差别，证据好坏几乎没差别", 60,
         ["五种证据配置的最终去向", "四类结果分开统计", "可答率与幻觉率不成比例"],
         "生成侧我换了真实模型，因为抽取式代理根本不会编造，量不出幻觉。"
         "五种配置共用同一个提示词、同一个模型、同一套解码，唯一变量是给它哪几段证据。"
         "不给证据时无据幻觉 %s%%，只有 %s%% 承认不知道；给了证据之后掉到 %s%% 上下。"
         "但请注意一件事：三种检索给出的证据，含正解的比例分别是 %s%%、%s%%、%s%%，"
         "差十几个点，可是幻觉率几乎一样。这说明 0.5B 用不了更好的证据——"
         "检索的改进要传导到生成侧，前提是生成器有利用证据的能力。"
         % (q("llm_hal_no"), q("llm_ab_no"), q("llm_hal_bm25"),
            q("llm_evi_bm25"), q("llm_evi_zero"), q("llm_evi_ft")),
         [("为什么准确率这么低？",
           "因为生成器是 0.5B 小模型，在这四种非洲语言上基本不具备答题能力，"
           "绝对准确率就是零。本文的结论建立在幻觉率与接地率上，不建立在准确率上，"
           "这一点在报告里反复标注了。"),
          ("证据质量差那么多，生成侧怎么会看不出来？",
           "两个原因。一是模型看不懂证据的相关性；二是它接上证据后默认变保守，"
           "拒答率从两成升到六成，把差异吸收掉了。这本身就是结论——"
           "弱生成器会把检索侧的收益吃掉。")]),

        (16, "04 实验", "校验：幻觉清零了，但错误只是换了类别", 55,
         ["幻觉率归零是构造出来的", "有据但错扩大", "作答率反而上升"],
         "加上校验之后，微调证据这一路的幻觉率从 %s%% 降到 %s%%，看起来很漂亮。"
         "但这一页真正的信息在后面：同一批结果里，「有据但错」从 %s%% 升到 %s%%，"
         "作答率反而从 %s%% 升到 %s%%。为什么？因为校验并不是简单拒答，"
         "它会把答案替换成证据里的片段——等于让一个弱抽取器替模型作答。"
         "所以准确的说法是：幻觉率这个指标可以被规则轻易清零，"
         "只报它一个数字，会得出完全相反的结论。"
         % (q("llm_hal_ft"), q("llm_hal_post_ft"), q("llm_mis_ft"),
            q("llm_mis_post_ft"), q("llm_ans_ft"), q("llm_ans_post_ft")),
         [("那这个校验分支到底有用吗？",
           "看你怎么定义有用。它让每个答案都可核对——答了就有出处，或者干脆不答；"
           "但它不提高准确率，甚至会把无法核对的错误换成看起来有据的错误。"
           "对错答代价高的场景，前者更可接受；对覆盖率敏感的场景，这一套就不合算。")]),

        (17, "05 结论", "四条可以带走的判断", 55,
         ["部件收益排序", "交易的时机", "幻觉指标可被清零"],
         "总结四条。第一，三个部件里只有编码器有量级上的收益，%s%% 到 %s%%，但它换掉的是单语能力。"
         "第二，这笔交易在第一轮就完成了：跨语言涨 %s 个点、英文掉 %s 个点，之后三轮原地踏步，"
         "所以不是训多了才遗忘。第三，后处理的天花板由一阶段召回决定，"
         "重排对 Recall@1 的贡献是零。第四，幻觉率可以被规则清零，"
         "%s%% 降到 %s%%，但代价是有据但错从 %s%% 涨到 %s%%。"
         "还有一条副结论：在小知识库、问题带专名的设定下，字面匹配是一个被严重低估的强基线。"
         % (q("r1_zero"), q("r1_ft"), q("ab_d_native_ep1"), abs(q("ab_d_en_ep1")),
            q("llm_hal_ft"), q("llm_hal_post_ft"), q("llm_mis_ft"), q("llm_mis_post_ft")),
         []),

        (18, "05 结论", "局限与后续", 45,
         ["样本量与生成器", "幻觉判定没有人工校准"],
         "最后是局限。生成侧只有 %d 题，95%% 置信半宽最坏到正负 %s 个百分点；"
         "生成器是 0.5B，只能说明相对差异；证据按句窗送入，绝对可答率被低估；"
         "幻觉判定是启发式规则、没有人工校准，这是最容易被质疑的一点。"
         "后续四件事：换更大知识库、把训练信号做到片段级、目标函数加单语保持项、人工校准两百题。"
         "以上，请老师提问。"
         % (q("llm_n"), q("llm_ci")),
         [("如果重做一次，最想改哪里？",
           "把幻觉判定的人工校准补上。现在所有结论都压在一个启发式规则上，"
           "规则一变数字就变，这是最脆弱的一环。")]),
    ]


TIMING = [
    ("P1–P4", "问题与基线：幻觉现象、三处断裂、谁更可靠", "3.5 分钟", "先给现象再给数字"),
    ("P5–P8", "方案：三个部件的设计与取舍", "3.8 分钟", "每个部件都讲一个为什么不那样做"),
    ("P9–P14", "检索实验：主结果、逐语言、代价、消融", "5.3 分钟", "重点是没超过基线这件事"),
    ("P15–P16", "生成实验：幻觉率与校验的代价", "1.9 分钟", "两个数字一起给，别只报幻觉"),
    ("P17–P18", "结论与局限", "1.5 分钟", "局限要主动说，别等老师问"),
]

def build_qa(D):
    q = lambda k, d=0.0: (D.get(k) if D.get(k) is not None else d)
    return [
    ("你的方法在 Recall@1 上没有超过 BM25，那这个工作的价值在哪？",
     "价值在于把一个被默认的前提变成了可检验的命题。跨语言 RAG 的文献里，"
     "多语言编码器能跨语言检索这件事几乎被当成公理，我量到的却是它在低资源语言上不如字面匹配。"
     "然后我进一步拆开：把问题换成英文译文，同一模型立刻反超——这定位了缺口在对齐而不在能力。"
     "最后给出可行的补法以及它的代价。负结果配上机制解释，比一个说不清来源的零点几个点更有用。"),
    ("为什么幻觉率这么高？是不是判定规则太严？",
     "判定规则是基于词项覆盖率 0.8 的宽松版，不是严格子串匹配。"
     "幻觉率高主要有两个原因：一是生成器只有 0.5B，在非洲语言上倾向于把问题重写一遍；"
     "二是证据本身经常是错的——检索 Recall@1 只有三成左右，三段证据里很可能没有答案。"
     "第二个原因恰恰是本文想说明的：幻觉不只是生成端的问题，检索不到就是幻觉的源头。"),
    ("为什么不用更大的多语言模型，比如 BGE-M3 或者 LaBSE？",
     "两个限制。第一是 CPU 环境，那个量级的模型编码三千段文本加一万八千句要几十分钟；"
     "第二是可比性，我要做单变量对照，换模型就得把所有配置重跑一遍。"
     "不过这个批评是对的：我报告的是在这个规模下的结论，不是多语言编码器上限的结论。"),
    ("只测了四种语言，能推广到其他低资源语言吗？",
     "不能直接推广。四种语言同属拉丁字母书写，如果是埃塞俄比亚文或阿拉伯字母的语言，"
     "分词和字符集都会引入新的变量。我能说的是这套方法的思路是语言无关的，"
     "但具体增益需要逐语言重测。"),
    ("0.5B 模型上得到的幻觉结论，对大模型成立吗？",
     "形态会变、方向大概一致。0.5B 的幻觉表现为吐出伪句子，大模型则表现为顺畅地编事实，"
     "但两者的共同点是：证据里没有的东西，它不会主动承认没有。"
     "严格来说，本文只对 0.5B 负责；要谈大模型，得按同样协议重跑一遍。"),
    ("为什么生成侧只做 %d 题？" % D.get("llm_n", 0),
     "时间。纯 CPU 上一条生成大约 2.4 秒，但预填充是瓶颈，五种配置并行解码才勉强跑得动；"
     "整轮生成花了十五分钟。%d 题的 95%% 置信半宽最坏约正负 %s 个百分点，"
     "所以我在报告里只用它比较方向，不比较小数点。" % (
         D.get("llm_n", 0), D.get("llm_ci", 0))),
    ("重排为什么完全没有效果？是不是实现有问题？",
     "不是实现问题，机制可以算出来。融合公式是 0.7 乘以名次倒数加 0.3 乘以 MaxSim。"
     "第一名基础分 0.70，第二名 0.35，差 0.35；MaxSim 通常在 0 到 0.6 之间，乘 0.3 最多 0.18。"
     "所以第一名翻不上来是设计使然。我也试过纯 MaxSim 替换，那样反而更差——"
     "两种极端都试过，结论是这个信号本身不足以决定第一名。"),
    ("如果有 GPU，下一步做什么？",
     "三件事：把生成侧换成 7B 级模型重跑同一套协议、把负例池从 2 个扩到跨 batch 的队列、"
     "把训练信号从段落级做到片段级。第三件事最有希望——因为现在训练时正例是整段的平均向量，"
     "而下游需要的是答案所在那几句，两者本来就不一致。"),
]


def main():
    D = load().get("derived", {})
    SL = build_slides(D)
    doc = Document()
    setup(doc)
    total_min = max(1, round(sum(s[3] for s in SL) / 60))
    cover(doc, total_min, len(SL))

    doc.add_page_break()
    part_title(doc, "一", "时间分配（讲之前先看这张表）")
    para(doc, "总时长按 %d 分钟准备。课堂报告建议控制在 13–15 分钟，留 2 分钟提问；"
              "时间紧时优先压缩 P9 与 P14，不要压缩 P15–P16，那里是本文的核心数字。"
         % total_min, 10.5, False, BODY, after=8, leading=1.6)
    time_table(doc, TIMING)

    doc.add_page_break()
    part_title(doc, "二", "逐页讲稿")
    para(doc, "每一页给三段东西：要点（提词用）、可以直接照读的话、以及可能被追问的问题。"
              "其中的数字全部由脚本从 results/derived.json 填入，与报告、PPT 同源。",
         10, False, MUTED, after=6, leading=1.5)
    for no, kicker, title, secs, points, script, followups in SL:
        slide_block(doc, no, kicker, title, secs, points, script, followups)

    doc.add_page_break()
    part_title(doc, "三", "预设问答（按被问概率排序）")
    for i, (qq, aa) in enumerate(build_qa(D), 1):
        p = para(doc, "", before=7, after=2, leading=1.4)
        font(p.add_run("Q%d　" % i), 10.5, True, ACC, "黑体")
        font(p.add_run(qq), 10.5, True, INK, "黑体")
        p = para(doc, "", after=4, leading=1.62, indent=0.6)
        font(p.add_run(aa), 10.5, False, BODY)

    footer_pagenum(doc)
    os.makedirs(OUT_DIR, exist_ok=True)
    doc.save(OUT)
    print("生成 %s（%d 页幻灯片，约 %d 分钟）"
          % (OUT, len(SL), round(sum(s[3] for s in SL) / 60)))


if __name__ == "__main__":
    main()
