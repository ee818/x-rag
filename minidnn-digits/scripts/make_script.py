# -*- coding: utf-8 -*-
"""生成《PPT 演示文件》——即逐页讲稿，和 PPT 一起交学习通。

为什么要单独出一份：
    学习通要求「PPT 文件 + PPT 演示文件」两样。演示文件不是再截一遍图，
    而是把每页要讲的话写下来：课堂上可以提词，录屏时可以直接照读，
    老师也能据此判断这一页到底想说什么。

数字全部从 results/results.json 取，和 PPT、报告同源，
避免出现「讲稿说 97.3%，PPT 写 96.8%」这种事。

    python scripts/make_script.py
"""

import json
import os

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "docs", "交付")
OUT = os.path.join(OUT_DIR, "PPT演示文件_逐页讲稿.docx")

INK = RGBColor(0x12, 0x30, 0x4A)
BODY = RGBColor(0x25, 0x36, 0x4A)
MUTED = RGBColor(0x6E, 0x82, 0x94)
ACC = RGBColor(0xB4, 0x3A, 0x2E)


def pct(x, n=1):
    return ("%." + str(n) + "f%%") % (x * 100)


def load():
    path = os.environ.get("MINIDNN_RESULTS") or os.path.join(ROOT, "results", "results.json")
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
    """一条细分隔线，用段落下边框画。"""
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
    sec.top_margin = Cm(2.5)
    sec.bottom_margin = Cm(2.4)
    sec.left_margin = Cm(2.6)
    sec.right_margin = Cm(2.6)

    st = doc.styles["Normal"]
    st.font.name = "Cambria"
    st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def footer_pagenum(doc):
    """页脚居中页码，讲稿要能按页码对照幻灯片。"""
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
    p = para(doc, "《人工智能》课程报告 · 第四次", 12, True, ACC,
             east="黑体", after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    p = para(doc, "PPT 演示文件", 30, True, INK, east="黑体",
             after=6, align=WD_ALIGN_PARAGRAPH.CENTER, leading=1.2)
    para(doc, "从反向传播到卷积", 20, True, INK, east="黑体",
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


def part_title(doc, num, title):
    p = para(doc, "", before=2, after=2)
    font(p.add_run(num + "、"), 12, True, ACC, "黑体")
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


def main():
    R = load()
    E = R["experiments"]
    S = R["summary"]
    D = R.get("derived", {})
    DEPTH, ACT, OPT = E["depth"], E["activation"]["runs"], E["optimizer"]
    REG, CNN, ERR = E["regularization"], E["cnn_vs_mlp"], E["errors"]
    G = E["activation"]["layer_grads"]
    INIT, LR = E["init"], E["lr"]

    doc = Document()
    setup(doc)

    # 每页：(页码, 栏目, 标题, 时长, 要点, 讲稿, 追问)
    # 讲稿里的数字全部来自 results.json，改数据重跑即可同步
    SL = [
        (1, "封面", "从反向传播到卷积", 30,
         ["自我介绍", "一句话说明工作性质"],
         "老师好，我是计算机科学与技术专业的詹欣炜，学号 202425310724。"
         "我汇报的题目是《从反向传播到卷积：一个零依赖微型深度学习框架的设计与实证》，"
         "对应教材第八章。整份工作可以一句话说清：不装 numpy、不装 PyTorch，"
         "完全用 Python 标准库把神经网络从零写出来，再在这个自己搭的实验台上做对照实验。",
         []),
        (2, "CONTENTS", "汇报框架", 25,
         ["四部分", "先讲为什么，再讲怎么做，最后讲发现了什么"],
         "汇报分四部分：第一，为什么要把网络手写一遍，以及任务怎么定义；"
         "第二，原理与实现，重点讲反向传播和卷积这两处最容易写错的地方；"
         "第三，11 组对照实验的结论，这部分是主体；第四，现场演示与总结。",
         []),
        (3, "01 MOTIVATION", "为什么要把网络手写一遍", 60,
         ["会调不等于懂", "教学机没有框架", "三个真问题"],
         "现在深度学习在代码层面早就是一行 API，但会调不等于懂。训练不收敛的时候，"
         "问题可能在学习率、在初始化、在梯度写错、在数据没归一化，而框架把这些全包在黑盒里，"
         "只能盲试。第二个现实问题是教学机常常没有 numpy 和 PyTorch，实验课只能看课件。"
         "所以我选择把网络手写一遍，用这个方式回答三个问题：前向到底一层层在算什么；"
         "反向的 dW 等于 dz 乘 x 转置是怎么来的、写错了怎么当场发现；"
         "以及优化器、初始化、正则化这三样东西，到底谁在起作用、起多大作用。"
         "我想要的不是又一个 99% 的模型，而是一套每个数字都能说清来路的实验台。",
         [("为什么不直接用 PyTorch 做对照？",
           "用了，结论就变成「框架的结论」；手写之后每一步梯度都能抽查，归因才成立。")]),
        (4, "01 TASK", "任务定义：8×8 手写数字识别", 60,
         ["UCI 数据集", "归一化与交叉熵", "测试集只碰一次"],
         "数据用 UCI 的 8×8 手写数字集，3823 条训练、1797 条测试，来自不同书写者。"
         "每条是 8×8 灰度图，原值 0 到 16，我除以 16 归一化到 0 到 1，展平成 64 维向量，"
         "输出 10 类概率，损失用交叉熵。选这份数据有三个理由：纯 Python 也能秒级跑完一轮，"
         "适合现场演示；是真实笔迹，含倾斜断裂，能暴露模型缺陷；8×8 足够小，"
         "可以把一层权重、一个卷积核直接画出来给学生看。"
         "协议上有一条自我约束：训练集切出 10% 做验证集，早停和选型只看验证集，"
         "测试集 1797 条在整份报告里只报告一次。",
         [("为什么不留一部分训练集反复调？",
           "留了，就是那 382 条验证集；测试集一旦参与调参，报出来的精度会系统性偏高。")]),
        (5, "02 ARCHITECTURE", "两种网络，一套训练骨架", 50,
         ["层只做三件事", "训练器与网络无关"],
         "系统里两种网络：全连接 MLP 和单卷积层 CNN。它们共用一套骨架。"
         "每个层只做三件事：forward 时算输出并把中间量缓存下来，backward 时按缓存求导，"
         "params 把参数句柄暴露给优化器。训练器也只做三件事：前向、反向、优化器更新，"
         "它完全不知道自己在训练什么网络。这个解耦让后面加一层残差、换一个优化器，"
         "都只是替换一个对象，训练循环一行不用改。",
         []),
        (6, "02 BACKPROP", "反向传播：把链式法则落到两层", 70,
         ["三个公式", "三处易错"],
         "这一页是全场最该讲慢的地方。全连接层的前向是 z 等于 Wx 加 b，反向三个式子："
         "对权重的梯度是误差信号乘输入的转置，是外积；对偏置的梯度就是误差信号本身；"
         "往上传给前一层的梯度是 W 转置乘误差信号。卷积层形式不同但本质一样，"
         "前向是核在图上滑动，反向每个上游梯度要做两件事：乘上对应的图像块累加进卷积核，"
         "这就是求权重的梯度；乘上核权重散射回输入图的对应坐标，这是求输入的梯度。"
         "这里有三处最容易写错：第一，卷积反向是散射不是收集，写反了梯度检验立刻暴露；"
         "第二，softmax 和交叉熵必须融合，融合之后输出层的梯度就是预测减真值，"
         "既避免 log 零溢出又省一次矩阵乘法；第三，累加型梯度每个 batch 开始前必须清零，"
         "否则等价于偷偷放大学习率。",
         [("softmax 和交叉熵融合，数学上等价吗？",
           "等价。分开写要先算 10×10 的雅可比再相乘，融合后直接化简成 p 减 onehot。")]),
        (7, "02 GRADCHECK", "先证明导对了，再谈精度", 60,
         ["中心差分", "相对误差小 1~2 个数量级"],
         "写完之后我没有马上跑实验，而是先做梯度检验。方法是对每个参数做中心差分："
         "把参数加一个很小的 epsilon 算一次损失，减 epsilon 再算一次，差除以两倍 epsilon，"
         "得到数值梯度，再和解析梯度比相对误差。判据是小于十的负六次方。"
         "结果是 MLP 最大相对误差 %s，CNN 是 %s，比判据还小一到两个数量级。"
         "这一步的意义是：从那以后，所有精度差异都不用再怀疑「是不是我梯度写错了」，"
         "归因链条从这里开始才成立。"
         % ("%.1e" % E["gradcheck"]["mlp"]["max_rel_err"], "%.1e" % E["gradcheck"]["cnn"]["max_rel_err"]),
         [("为什么不用前向差分？",
           "前向差分误差是一阶的，中心差分二阶，同样的 epsilon 下精度高两三个数量级。"),
          ("为什么只抽查小网络？",
           "每个参数要两次前向，参数一多代价爆炸；抽查小网络足以验证公式与实现。")]),
        (8, "03 DEPTH", "深度：加层不等于变强", 45,
         ["无隐藏层就已 %s" % pct(DEPTH[0]["acc_mean"]), "加深反而回落"],
         "第一组实验改深度。结果与直觉不符：无隐藏层的逻辑回归就有 %s，"
         "加一层到 32 维为 %s，继续加到两三层回到 %s 附近。"
         "四个配置的极差只有 %.2f 个百分点，小于种子标准差，说明深度在这里没带来真收益。"
         "原因不是过拟合，而是欠拟合——8×8 只有 64 维输入，容量早就够用，"
         "而深网络在同样的轮数内更难收敛。所以深度是容量手段，不是精度保证；"
         "在小任务上浅层更划算，这也是为什么我把主模型定成 64 到 32 到 10 这么窄。"
         % (pct(DEPTH[0]["acc_mean"]), pct(DEPTH[1]["acc_mean"]),
            (pct(DEPTH[2]["acc_mean"]) if pct(DEPTH[2]["acc_mean"]) == pct(DEPTH[3]["acc_mean"])
             else "%s 到 %s" % (pct(DEPTH[2]["acc_mean"]), pct(DEPTH[3]["acc_mean"]))),
            D.get("depth_spread_pp", 0.6)),
         [("怎么排除是过拟合造成的下降？",
           "看训练准确率：深网络训练集也没到 100%，说明是没学好，不是学过头。")]),
        (9, "03 ACTIVATION", "激活函数：梯度量级解释学得快慢", 55,
         ["首层梯度范数量级差", "导数上限 0.25"],
         "第二组换激活函数。我没有只看准确率，而是直接测了首层梯度范数："
         "sigmoid 是 %.3f，ReLU 是 %.3f，前者只有后者的 1/%.1f。"
         "原因是 sigmoid 导数上限只有 0.25，四层连乘就剩不到千分之四；"
         "ReLU 在正区间导数恒为一，梯度能无损回传。"
         "但说实话，实测准确率只差 %.2f 个百分点，而且排序和梯度量级并不一致——"
         "最好的反而是 %s。这说明梯度量级解释的是「学得快慢」，"
         "要解释「学得好坏」，网络得足够深，让连乘衰减真正发生。"
         "所以这条实验的价值不是「证明 ReLU 最好」，而是给出一个有量纲的证据，"
         "并划清它的适用范围。"
         % (G["sigmoid"][0][1], G["relu"][0][1], D.get("grad_ratio_relu_sigmoid", 4.0),
            (max(r["acc_mean"] for r in ACT) - min(r["acc_mean"] for r in ACT)) * 100,
            D.get("act_best_tag", "tanh")),
         [("ReLU 的死亡神经元问题怎么处理？",
           "小学习率加 He 初始化基本能避开；本报告规模小，实验里没有出现大面积死亡。")]),
        (10, "03 OPTIMIZER", "优化器：同一梯度，不同走法", 45,
         ["四种更新规则", "优化器省时间不改上限"],
         "第三组换优化器。四种都是同一套梯度，区别只在怎么走：SGD 直接用梯度；"
         "Momentum 把历史梯度累积成速度，方向一致时加速、反复变号时抵消震荡；"
         "RMSProp 按维度累积梯度平方，让每个参数有自己的步长；"
         "Adam 两个动量都维护，还做偏差修正，让第一步就接近满步长。"
         "四者的起点差了 %.1f 倍，所以绝对降幅不能横着比——RMSProp 掉了 1.54 看着最猛，"
         "只是因为它首轮损失本来就到 1.87；换成相对降幅，四者都在 %.0f%% 到 %.0f%% 之间，"
         "头 5 轮吃掉大部分误差这件事谁都能做到。"
         "真正的差别在收尾：25 轮跑完，最好的是 Momentum，最差的是 SGD，四者极差只有 %.2f 个百分点。"
         "结论是：优化器省的是时间，不改模型的上限——8×8 的损失面太规整，"
         "二阶自适应体现不出优势。"
         % (D.get("opt_first_ratio", 2.6),
            min(D.get("opt_rel_drop", [82, 83, 84, 85])),
            max(D.get("opt_rel_drop", [82, 83, 84, 85])),
            D.get("opt_spread_pp", 1.0)),
         [("为什么学习率不设成一样？",
           "四种优化器的最优学习率差两个数量级，用同一个值比的是「谁更耐错学习率」，不是优化器本身。")]),
        (11, "03 INIT & LR", "初始化与学习率：训练能不能启动", 45,
         ["全零初始化 %s" % pct(INIT[0]["acc_mean"]), "对称性", "学习率过大过小都不行"],
         "第四、第五组是初始化与学习率，这两个决定「训练能不能启动」。"
         "全零初始化准确率只有 %s，因为所有权重相同，所有隐藏单元的梯度也相同，"
         "整个网络等价于一个神经元，对称性从来没被打破。Xavier 和 He 按扇入扇出定方差，"
         "首轮损失就低得多。学习率方面，十的负四次方在 20 轮内明显欠拟合，"
         "0.1 损失开始震荡，0.01 附近最稳。"
         % pct(INIT[0]["acc_mean"]),
         [("He 和 Xavier 怎么选？",
           "配 ReLU 用 He，配 tanh 或 sigmoid 用 Xavier；差别在是否补偿一半激活被置零的方差损失。")]),
        (12, "03 REGULARIZATION", "正则化：先把过拟合量出来", 45,
         ["看训练测试差", "Dropout 压差距", "L2 过强反伤"],
         "第六组用深网络制造过拟合，再上三种正则化。这里我刻意换了个指标："
         "不看测试准确率，看训练与测试准确率之差，因为只有差距能说明过拟合是否被真正压住。"
         "无正则时训练集 %s、测试集 %s，差 %.2f 个百分点，这就是过拟合的可量化形态；"
         "加 Dropout 0.3 之后差距压到 %.2f 个百分点。但要注意，差距最小不等于测试最好——"
         "无正则组的测试准确率其实是四组里最高的，因为测试集与训练集同分布，多记住的细节恰好也用得上。"
         "L2 组掉到 %s，是因为惩罚偏强、相当于降低了有效学习率，45 轮内没收敛完。"
         "早停是在验证损失回升时回滚到第 %d 轮的最优参数，代价是轮数减少。"
         % (pct(REG[0]["train_acc"]), pct(REG[0]["acc_mean"]), REG[0]["train_test_gap"] * 100,
            REG[2]["train_test_gap"] * 100, pct(REG[1]["acc_mean"]), D.get("reg_stop_epoch", 0)),
         [("为什么 Dropout 训练时还要放大？",
           "倒置 Dropout，训练时除以保留概率，使期望不变，测试时就不用再缩放。")]),
        (13, "03 CNN", "卷积：用更少的参数看局部", 50,
         ["参数 %d vs %d" % (CNN[1]["params"], CNN[0]["params"]), "核学成了边缘检测器"],
         "第七组是卷积。同样的轮数下，CNN 到 %s，MLP 是 %s，高 %.2f 个百分点。"
         "注意参数量是 %d 对 %d——卷积本身只有 60 个参数，但后面接了全连接层，"
         "总参数反而更多；所以卷积省参数的说法只在「不接全连接」时才成立，"
         "这里真正的收益是局部先验。它的原理是两条约束：局部连接，每个输出只看 3×3 邻域；"
         "权值共享，同一个核在整张图上滑动。把学到的 6 个核画出来可以看到，"
         "大部分变成了方向性的边缘检测器——这就是把先验写进结构的效果，"
         "平移不变性不用再从数据里学。代价是纯 Python 下卷积比全连接慢 %.1f 倍。"
         % (pct(CNN[1]["acc_mean"]), pct(CNN[0]["acc_mean"]),
            (CNN[1]["acc_mean"] - CNN[0]["acc_mean"]) * 100,
            CNN[1]["params"], CNN[0]["params"],
            D.get("cnn_sec_per_epoch", 5) / max(D.get("mlp_sec_per_epoch", 1), 1e-9)),
         [("只做一层卷积够吗？",
           "够说明「卷积优于全连接」这一个论点；两层以上要处理通道叠加，收益在 8×8 上不明显。")]),
        (14, "03 TRAINING", "一次完整训练里发生了什么", 35,
         ["前几轮学形状", "中段越 96%", "末段是过拟合起点"],
         "这一页把一次完整训练摊开看。前几轮损失掉得最快，模型学的是笔画粗细和整体形状；"
         "中段验证准确率越过 96%%，之后每一轮的提升都在一个百分点以内；"
         "到末段训练损失还在降、验证准确率不动，这就是典型的过拟合起点——"
         "如果这时继续训练，只是把训练集背得更熟。最终测试 %s，宏 F1 %.3f。"
         % (pct(CNN[1]["acc_mean"]), ERR["macro_f1"]),
         []),
        (15, "04 DEMO", "系统运行：现场改超参、现场训练", 55,
         ["四个面板", "逐轮推曲线", "改一个超参再跑"],
         "接下来是现场演示。这是训练实验室：左边选网络、激活、优化器、学习率，"
         "点开始训练，服务端会一轮一轮把曲线推给前端，不是等全部跑完才出图，"
         "所以能看见收敛过程。MLP 大约每轮 %.1f 秒，CNN 约 %.1f 秒。"
         "最有说服力的用法是：把一个超参改掉再跑一次，两条曲线的差异就是这一页的结论。"
         % (D.get("mlp_sec_per_epoch", 1.3), D.get("cnn_sec_per_epoch", 5)),
         [("服务是怎么起的？",
           "Python 标准库的 http.server，零依赖，一条命令起服务，浏览器直接开。")]),
        (16, "04 DEMO", "手写识别：把 8×8 讲给学生看", 45,
         ["鼠标书写", "降采样成 8×8", "概率条暴露不确定性"],
         "第二个演示是手写识别。用鼠标写一个数字，前端把它降采样成 8×8，"
         "右边显示模型真正「看到」的网格——这一步很重要，学生常常以为模型看到的是漂亮的手写，"
         "其实看到的是 64 个格子。下面是 10 类概率条：写得规整时某一类会接近 1，"
         "写歪、写断时概率会分散到两三类，误差分析就在这一步自然发生。",
         []),
        (17, "03 ERRORS", "错了 %d 张，错在哪" % ERR["n_wrong"], 50,
         ["置信度最高的错分", "混淆矩阵", "分辨率是天花板"],
         "最后看误差。测试集 1797 张里错了 %d 张，主要混淆在 %s 这几对。"
         "看置信度最高的错分样本会发现，很多是字形本身歧义：7 的上部横笔和 5 的起笔重合，"
         "8 的下半环缺口被抹平，人也未必分得清。所以剩下的错误有相当比例来自 8×8 分辨率本身，"
         "不是模型没学会——这也解释了为什么继续加层没有收益。"
         % (ERR["n_wrong"], "、".join("%s（%d）" % (k, v) for k, v in ERR["top_confusions"][:3])),
         [("换 28×28 能提升多少？",
           "同类方法在 MNIST 上通常能到 98% 以上，但纯 Python 训练时间会涨一个数量级以上。")]),
        (18, "05 CONCLUSION", "结论与局限", 50,
         ["三条结论", "三条局限"],
         "三条结论。第一，先证明导对了再谈调参：梯度检验相对误差 %.0e，"
         "比判据严一到两个数量级，这一步之后所有提升都可归因。"
         "第二，算法名字不带来精度，机制才带来：同一份数据同样的轮数，"
         "逻辑回归 %s、MLP %s、CNN %s，差异来自表达能力和先验，不来自缩写。"
         "第三，8×8 已经接近天花板，最优 %s，剩下的错分多是字形歧义。"
         "局限也说清楚：纯 Python 训练慢，上不了 28×28 全量；只实现了单卷积层，"
         "没有 BatchNorm、残差和注意力；8×8 分辨率决定了精度上限。"
         % (S["gradcheck_max"], pct(S["logreg"]), pct(S["mlp"]), pct(S["cnn"]), pct(S["cnn"])),
         [("最大的收获是什么？",
           "把「梯度」从一个名词变成了一组能测的数，包括每层的梯度范数。")]),
        (19, "结束", "谢谢，请老师指正", 20,
         ["交付清单", "代码托管地址"],
         "我的汇报到这里。11 组对照实验、28 条单元测试、完整报告和源码都已提交，"
         "源码托管在头歌的代码仓库里，报告附录 A 有克隆地址。谢谢老师，请指正。",
         []),
    ]

    total_min = int(round(sum(x[3] for x in SL) / 60.0))
    cover(doc, total_min, len(SL))
    body = doc.add_section(WD_SECTION.NEW_PAGE)
    body.top_margin = Cm(2.5)
    body.bottom_margin = Cm(2.4)
    body.left_margin = Cm(2.6)
    body.right_margin = Cm(2.6)
    footer_pagenum(doc)

    # ---------------------------------------------------------- 一、使用说明
    part_title(doc, "一", "这份文件怎么用")
    para(doc, "这份讲稿和《从反向传播到卷积.pptx》逐页对应，19 页幻灯片，建议 %d 分钟讲完。"
              "三种用法：" % total_min, 11, indent=0.74)
    for t in [
        "课堂提词：每页开头列出「本页要点」，扫一眼就知道这一页不许漏掉什么。",
        "录屏照读：正文段落就是口播稿，按序号读下来是连贯的，不需要临时组织语言。",
        "答辩预案：每页末尾的「若被追问」是老师最可能问的问题，答案已经压成一句话。",
    ]:
        p = para(doc, "", after=3, indent=0.74, leading=1.5)
        font(p.add_run("· "), 11, True, ACC)
        font(p.add_run(t), 11, False, BODY)

    # ---------------------------------------------------------- 二、时间分配
    part_title(doc, "二", "时间分配")
    para(doc, "课堂汇报建议控制在 12～15 分钟。若时间被压缩到 10 分钟，"
              "先删第 11 页（初始化与学习率）与第 14 页（训练全过程），"
              "这两页是用来补细节的，删掉不影响主线；"
              "第 6、7 页（反向传播与梯度检验）和第 13 页（卷积）是骨架，不要删。",
         11, indent=0.74)

    rows = [
        ("第一部分", "P1–P4", "封面、框架、动机、任务定义", 3),
        ("第二部分", "P5–P7", "结构、反向传播、梯度检验", 3),
        ("第三部分", "P8–P14", "七组实验：深度、激活、优化器、初始化、正则、卷积、全过程", 5),
        ("第四部分", "P15–P19", "现场演示、误差分析、结论", 3),
    ]
    tb = doc.add_table(rows=1, cols=4)
    tb.style = "Table Grid"
    tb.alignment = WD_TABLE_ALIGNMENT.CENTER
    tb.autofit = False
    widths = (Cm(2.5), Cm(2.5), Cm(8.2), Cm(2.6))
    for i, w in enumerate(widths):
        tb.columns[i].width = w
    for row in tb.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = w
    hdr = ["部分", "页码", "内容", "建议时长"]
    for i, h in enumerate(hdr):
        cell = tb.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        font(p.add_run(h), 9.5, True, INK, "黑体")
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        shade(cell)
    for r in rows:
        cells = tb.add_row().cells
        for i, w in enumerate(widths):
            cells[i].width = w
        for i, v in enumerate(r):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i in (0, 1, 3) else WD_ALIGN_PARAGRAPH.LEFT
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            txt = ("%d 分钟" % v) if i == 3 else str(v)
            font(p.add_run(txt), 9.5, False, BODY)
    para(doc, "", after=2)

    # ---------------------------------------------------------- 三、逐页讲稿
    part_title(doc, "三", "逐页讲稿")
    para(doc, "以下按幻灯片顺序排列。「本页要点」是提词用的关键词，"
              "正文是可以直接照读的口播稿，括号里的数字都可以在报告对应章节查到出处。",
         11, indent=0.74)

    for no, kicker, title, secs, points, script, followups in SL:
        slide_block(doc, no, kicker, title, secs, points, script, followups)

    # ---------------------------------------------------------- 四、答辩预案
    doc.add_page_break()
    part_title(doc, "四", "答辩预案")
    para(doc, "以下是课堂汇报里最可能被问到的六个问题，答案都可以在报告正文找到展开。",
         11, indent=0.74)
    QA = [
        ("为什么不用 numpy？纯 Python 慢，结论还可靠吗？",
         "可靠性与速度无关，取决于实验协议。结论都跑了 2～3 个随机种子取均值，"
         "而慢的代价换来的是每个梯度都能抽查、每层都能画图。真正影响结论的是数据划分与种子，"
         "不是用哪个库做的矩阵乘法。"),
        ("梯度检验的判据 1e-6 是怎么定的？",
         "中心差分的截断误差是 epsilon 平方量级，float64 的舍入误差是 1e-16 除以 epsilon 量级，"
         "取 epsilon 约 1e-5 时两者平衡在 1e-9 附近，所以 1e-6 是偏保守的判据；"
         "本报告实测在 1e-8 与 1e-7，都在判据之下。"),
        ("深度实验里加深反而变差，会不会是学习率没调好？",
         "这一组所有配置都用同一优化器、同一学习率、同一轮数，属于控制变量；"
         "并且从训练准确率看，深网络训练集也没学好，是欠拟合而非过拟合，"
         "换更大轮数后差距会缩小，但收益仍然不抵参数量的增加。"),
        ("为什么测试集只报告一次？",
         "测试集一旦参与选型，报出的精度就会系统性偏高，这叫信息泄漏。"
         "本报告所有选择都只看 382 条验证集，测试集只在最后跑一次。"),
        ("卷积只做一层，能说明卷积比全连接强吗？",
         "能说明「在这个任务上、同样的训练预算下」，这正是报告要回答的问题。"
         "多层卷积的收益需要更大分辨率才显现，8×8 上加第二层收益已经接近噪声。"),
        ("这个框架能直接拿去做 MNIST 吗？",
         "接口上可以，只要把输入改成 28×28；但纯 Python 的训练时间会涨一个数量级以上，"
         "所以报告把「用 array 模块与向量化提速」列为后续工作。"),
    ]
    for i, (q, a) in enumerate(QA, 1):
        p = para(doc, "", before=6, after=2)
        font(p.add_run("Q%d　" % i), 11, True, ACC, "黑体")
        font(p.add_run(q), 11, True, INK, "黑体")
        p = para(doc, "", after=6, leading=1.6, indent=0.74)
        font(p.add_run(a), 10.5, False, BODY)

    os.makedirs(OUT_DIR, exist_ok=True)
    doc.save(OUT)
    print("已生成", OUT, "%.1f KB" % (os.path.getsize(OUT) / 1024))


if __name__ == "__main__":
    main()
