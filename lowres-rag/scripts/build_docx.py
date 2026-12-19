# -*- coding: utf-8 -*-
"""把 docs/report/p1~p3.html 编译成一份排版好的 Word 报告。

为什么自己写转换器
------------------
报告正文用 HTML 写（便于在浏览器里校版、也便于放进仓库），
但课程要求交 Word。与其手工在 Word 里排版，不如把“版式规则”写成代码：
字号、行距、图注、表头、页码、目录域一次性固定，改内容后重新编译即可。

用法：
    python scripts/build_docx.py                # 编译并写 docs/报告.docx
    python scripts/build_docx.py --no-toc       # 不插入目录域（调试用）

排版约定（与教学设计一致）
--------------------------
正文 宋体 12pt / 行距 1.55 / 首行缩进 2 字符 / 两端对齐
标题 黑体，一级 17pt 居中、二级 14pt、三级 12.5pt
图注 宋体 10.5pt 居中；表头 黑体 10.5pt 加浅底
代码 Consolas 8.5pt，浅灰底，不缩进
"""

import argparse
import json
import os
import re
import sys
from html.parser import HTMLParser

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_DIR = os.path.join(ROOT, "docs", "report")
OUT = os.path.join(ROOT, "docs", "人工智能课程报告_第五次_面向低资源语言的大模型幻觉抑制.docx")

INK = RGBColor(0x17, 0x30, 0x4C)
BODY = RGBColor(0x1F, 0x1F, 0x1F)
MUTED = RGBColor(0x44, 0x4C, 0x57)
ACCENT = RGBColor(0x1C, 0x4E, 0x86)


# --------------------------------------------------------------------------- #
# HTML → 内容块
# --------------------------------------------------------------------------- #
class ReportParser(HTMLParser):
    """只解析报告用到的标签子集：h1-3 / p / ul / li / table / figure / pre。"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks = []
        self.mode = None
        self.buf = []
        self.runs = []
        self.bold = False
        self.code = False
        self.ital = False      # <i>/<em>：正文里的变量与外文术语用斜体
        self.vert = 0          # 0 正常 / 1 上标 / -1 下标
        self.cls = ""
        self.table = None
        self.row = None
        self.cell = None
        self.fig = None
        self.pre_buf = []

    # ---- 工具
    def _flush_runs(self):
        # 表格单元格、表题、图注只需要纯文本，靠 buf 拼接。
        # 这里若照常「切段清 buf」，<b> 里的文字就会从 buf 里消失，
        # 表现为整格空白（表 5-3 的「本文完整方案」一行曾因此整行丢失）。
        if self.mode in ("cell", "caption", "figcaption"):
            return
        if self.buf:
            self.runs.append(("".join(self.buf), self.bold, self.code, self.vert, self.ital))
            self.buf = []

    def _text(self):
        self._flush_runs()
        return self.runs

    # ---- 标签
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class", "")
        if tag in ("h1", "h2", "h3"):
            self.mode = tag
            self.buf, self.runs = [], []      # 必须清 buf：上一段的残留会串到这一段开头
        elif tag == "p":
            self.mode = "p"
            self.cls = cls
            self.buf, self.runs = [], []
        elif tag == "br" and self.mode == "p":
            self.buf.append("\n")
        elif tag in ("b", "strong"):
            self._flush_runs()
            self.bold = True
        elif tag in ("code", "span") and cls == "code":
            self._flush_runs()
            self.code = True
        elif tag in ("sup", "sub"):
            self._flush_runs()
            self.vert = 1 if tag == "sup" else -1
        elif tag in ("i", "em"):
            self._flush_runs()
            self.ital = True
        elif tag == "ul":
            self.mode = "ul"
        elif tag == "li":
            self.mode = "li"
            self.buf, self.runs = [], []
        elif tag == "table":
            self.table = {"caption": "", "rows": [], "cls": cls}
            self.mode = "table"
        elif tag == "caption":
            self.mode = "caption"
            self.buf = []
        elif tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = {"text": "", "head": tag == "th", "cls": cls}
            self.mode = "cell"
            self.buf = []
        elif tag == "figure":
            self.fig = {"src": "", "caption": ""}
            self.mode = "figure"
        elif tag == "img" and self.fig is not None:
            self.fig["src"] = a.get("src", "")
        elif tag == "figcaption":
            self.mode = "figcaption"
            self.buf = []
        elif tag == "pre":
            self.mode = "pre"
            self.pre_buf = []
        elif tag == "div" and "pagebreak" in cls:
            self.blocks.append(("pagebreak",))

    def handle_endtag(self, tag):
        if tag in ("h1", "h2", "h3") and self.mode == tag:
            self.blocks.append((tag, self._text()))
            self.mode = None
        elif tag == "p" and self.mode == "p":
            self.blocks.append(("p", self._text(), self.cls))
            self.mode = None
            self.cls = ""
        elif tag in ("b", "strong"):
            self._flush_runs()
            self.bold = False
        elif tag in ("code", "span"):
            self._flush_runs()
            self.code = False
        elif tag in ("sup", "sub"):
            self._flush_runs()
            self.vert = 0
        elif tag in ("i", "em"):
            self._flush_runs()
            self.ital = False
        elif tag == "li" and self.mode == "li":
            self.blocks.append(("li", self._text()))
            self.mode = "ul"
        elif tag == "ul":
            self.mode = None
        elif tag == "caption":
            self.table["caption"] = "".join(self.buf).strip()
            self.mode = "table"
        elif tag in ("td", "th") and self.cell is not None:
            self.cell["text"] = "".join(self.buf).strip()
            self.row.append(self.cell)
            self.cell = None
            self.mode = "table"
        elif tag == "tr":
            if self.row:
                self.table["rows"].append(self.row)
            self.row = None
        elif tag == "table":
            self.blocks.append(("table", self.table))
            self.table = None
            self.mode = None
        elif tag == "figcaption":
            self.fig["caption"] = "".join(self.buf).strip()
            self.mode = "figure"
        elif tag == "figure":
            self.blocks.append(("figure", self.fig))
            self.fig = None
            self.mode = None
        elif tag == "pre":
            self.blocks.append(("pre", "".join(self.pre_buf)))
            self.mode = None

    def handle_data(self, data):
        if self.mode == "pre":
            self.pre_buf.append(data)
        elif self.mode in ("h1", "h2", "h3", "p", "li"):
            self.buf.append(data)
            self._flush_runs()
        elif self.mode in ("caption", "cell", "figcaption"):
            self.buf.append(data)

    def close(self):
        super().close()
        self.blocks = [b for b in self.blocks if b]


# --------------------------------------------------------------------------- #
# Word 构造
# --------------------------------------------------------------------------- #
def _set_east_asian(run, font_name, latin=None):
    """latin 为 None 时中西文统一用 font_name；指定后西文单独走 latin。
    标题里的英文用黑体会被拉成等宽，所以封面这类位置单独指定 Times。"""
    run.font.name = font_name
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), font_name)
    rFonts.set(qn("w:ascii"), latin or font_name)
    rFonts.set(qn("w:hAnsi"), latin or font_name)


def shade(paragraph_or_cell, hex_color):
    el = paragraph_or_cell._element
    pr = el.get_or_add_pPr() if hasattr(el, "get_or_add_pPr") else el.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    pr.append(shd)


def add_field(paragraph, instr, placeholder="1"):
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run._r.append(fld_begin)
    run2 = paragraph.add_run()
    instr_el = OxmlElement("w:instrText")
    instr_el.set(qn("xml:space"), "preserve")
    instr_el.text = instr
    run2._r.append(instr_el)
    run3 = paragraph.add_run()
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    run3._r.append(sep)
    paragraph.add_run(placeholder)
    run4 = paragraph.add_run()
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run4._r.append(end)


def setup_styles(doc):
    st = doc.styles
    normal = st["Normal"]
    normal.font.name = "宋体"
    normal.font.size = Pt(12)
    normal.font.color.rgb = BODY
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    pf = normal.paragraph_format
    pf.line_spacing = 1.53
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.first_line_indent = Pt(24)          # 两字符
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    specs = {"Heading 1": (17, True, WD_ALIGN_PARAGRAPH.CENTER, 18, 12),
             "Heading 2": (14, True, WD_ALIGN_PARAGRAPH.LEFT, 14, 8),
             "Heading 3": (12.5, True, WD_ALIGN_PARAGRAPH.LEFT, 10, 6)}
    for name, (size, bold, align, before, after) in specs.items():
        s = st[name]
        s.font.name = "黑体"
        s.font.size = Pt(size)
        s.font.bold = bold
        s.font.color.rgb = ACCENT if name == "Heading 1" else INK
        s._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        s.paragraph_format.alignment = align
        s.paragraph_format.space_before = Pt(before)
        s.paragraph_format.space_after = Pt(after)
        s.paragraph_format.first_line_indent = Pt(0)
        s.paragraph_format.keep_with_next = True
        s.paragraph_format.line_spacing = 1.3


def setup_page(doc):
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(2.7)
    sec.right_margin = Cm(2.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    # 页脚页码（封面用不同首页，不显示）
    sec.different_first_page_header_footer = True
    footer = sec.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(p, " PAGE ", "1")
    for r in p.runs:
        r.font.size = Pt(9)
        r.font.color.rgb = MUTED


def add_cover(doc, meta):
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    r = p.add_run(meta["course"])
    _set_east_asian(r, "黑体")
    r.font.size = Pt(15)
    r.font.color.rgb = MUTED
    r.font.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(28)
    p.paragraph_format.first_line_indent = Pt(0)
    # 标题允许用换行符指定断行位置，避免长标题把最后一个字挤到第二行
    lines = str(meta["title"]).split("\n")
    size = 30 if max(len(x) for x in lines) <= 11 else 26
    for i, ln in enumerate(lines):
        r = p.add_run(ln)
        _set_east_asian(r, "黑体", latin="Times New Roman")
        r.font.size = Pt(size)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0x12, 0x32, 0x5A)
        if i < len(lines) - 1:
            r.add_break()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(20)
    p.paragraph_format.first_line_indent = Pt(0)
    for i, line in enumerate(meta["subtitle"]):
        r = p.add_run(line)
        _set_east_asian(r, "黑体", latin="Times New Roman")
        r.font.size = Pt(15)
        r.font.color.rgb = RGBColor(0x20, 0x45, 0x6F)
        if i < len(meta["subtitle"]) - 1:
            r.add_break()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(26)
    p.paragraph_format.first_line_indent = Pt(0)
    r = p.add_run(meta["tag"])
    _set_east_asian(r, "宋体")
    r.font.size = Pt(11.5)
    r.font.color.rgb = MUTED

    # 信息表
    t = doc.add_table(rows=len(meta["meta"]), cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, (k, v) in enumerate(meta["meta"]):
        cells = t.rows[i].cells
        cells[0].width = Cm(3.2)
        cells[1].width = Cm(6.4)
        for j, txt in enumerate((k, v)):
            cell = cells[j]
            cell.width = Cm(3.2 if j == 0 else 6.4)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j == 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            r = p.add_run(txt)
            _set_east_asian(r, "宋体")
            r.font.size = Pt(12)
            r.font.color.rgb = BODY
    # 去掉边框
    tbl = t._element
    tblPr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement("w:%s" % edge)
        el.set(qn("w:val"), "none")
        borders.append(el)
    tblPr.append(borders)

    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def build_toc(doc, entries=None):
    """目录页。

    entries 为空时插入 TOC 域（Word 里按 F9 更新）；
    给了 entries（[(level, title, page)]）就直接排成静态目录——
    因为交上去的文档不能指望别人去按 F9，PDF 预览时域是空的。
    """
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_after = Pt(16)
    r = p.add_run("目　录")
    _set_east_asian(r, "黑体")
    r.font.size = Pt(16)
    r.font.bold = True
    r.font.color.rgb = ACCENT

    if not entries:
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Pt(0)
        add_field(p, ' TOC \\o "1-2" \\h \\z \\u ', "（打开文档后按 F9 更新目录）")
        doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        return

    from docx.enum.text import WD_TAB_ALIGNMENT, WD_TAB_LEADER

    usable = doc.sections[0].page_width - doc.sections[0].left_margin - doc.sections[0].right_margin
    for level, title, page in entries:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.first_line_indent = Pt(0)
        pf.space_before = Pt(0)
        pf.space_after = Pt(3 if level == 1 else 1)
        pf.left_indent = Cm(0 if level == 1 else 0.85)
        pf.line_spacing = 1.22
        pf.tab_stops.add_tab_stop(usable, WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        r = p.add_run(title)
        _set_east_asian(r, "黑体" if level == 1 else "宋体")
        r.font.size = Pt(11 if level == 1 else 10)
        r.font.bold = (level == 1)
        r.font.color.rgb = INK if level == 1 else BODY
        r2 = p.add_run("\t%d" % page)
        _set_east_asian(r2, "宋体")
        r2.font.size = Pt(10.5)
        r2.font.color.rgb = MUTED
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def _force_heading(p, size):
    """标题统一走黑体加粗：add_runs 会把样式里的黑体覆盖成宋体，
    结果 h3 看起来和正文一样。这里在最后统一再钉一遍。"""
    for r in p.runs:
        r.font.name = "Times New Roman"
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        r.font.bold = True
        r.font.size = Pt(size)


def add_runs(paragraph, runs, size=12, color=BODY):
    for run in runs:
        text, bold, code, vert = run[:4]
        ital = run[4] if len(run) > 4 else False
        r = paragraph.add_run(text)
        if code:
            _set_east_asian(r, "Consolas")
            r.font.size = Pt(size - 1)
            r.font.color.rgb = RGBColor(0x1B, 0x36, 0x5C)
        else:
            _set_east_asian(r, "宋体")
            r.font.size = Pt(size)
            r.font.color.rgb = color
        r.font.bold = bold
        if ital:
            r.font.italic = True
        if vert:
            r.font.superscript = vert > 0
            r.font.subscript = vert < 0


def add_paragraph(doc, runs, cls=""):
    if cls.startswith("cv-"):
        return
    p = doc.add_paragraph()
    add_runs(p, runs)
    if cls == "center":
        p.paragraph_format.first_line_indent = Pt(0)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif cls == "noindent":
        p.paragraph_format.first_line_indent = Pt(0)
    elif cls == "ref":
        # 文献条目几乎全是西文，两端对齐会把词距拉得很开，改左对齐 + 悬挂缩进
        p.paragraph_format.first_line_indent = Cm(-0.74)
        p.paragraph_format.left_indent = Cm(0.74)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.35
        p.paragraph_format.space_after = Pt(3)
    return p


def add_list_item(doc, runs):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent = Cm(0.74)
    p.paragraph_format.first_line_indent = Cm(-0.37)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(3)
    add_runs(p, runs, size=11.5)


def add_table(doc, spec):
    rows = spec["rows"]
    if not rows:
        return
    if spec.get("caption"):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True        # 表题与表体不许分页
        r = p.add_run(spec["caption"])
        _set_east_asian(r, "黑体")
        r.font.size = Pt(10.5)
        r.font.bold = True

    n_cols = max(len(r) for r in rows)
    t = doc.add_table(rows=len(rows), cols=n_cols)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    # 跨页时重复表头、且不允许一行被拆到两页
    hdr = t.rows[0]._tr
    trPr = hdr.get_or_add_trPr()
    if not trPr.find(qn("w:tblHeader")):
        trPr.append(trPr.makeelement(qn("w:tblHeader"), {}))
    for row in t.rows:
        tp = row._tr.get_or_add_trPr()
        if not tp.find(qn("w:cantSplit")):
            tp.append(tp.makeelement(qn("w:cantSplit"), {}))
    for i, row in enumerate(rows):
        for j in range(n_cols):
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15
            if j < len(row):
                item = row[j]
                txt = item["text"]
                p.alignment = (WD_ALIGN_PARAGRAPH.CENTER
                               if (item["head"] or j > 0 or len(txt) < 12)
                               else WD_ALIGN_PARAGRAPH.LEFT)
                r = p.add_run(txt)
                _set_east_asian(r, "黑体" if item["head"] else "宋体")
                r.font.size = Pt(10)
                r.font.bold = item["head"]
                if item["head"]:
                    r.font.color.rgb = RGBColor(0x16, 0x28, 0x3D)
                    shade(cell, "E8EFF7")
    # 短表整表不跨页：除最后一行外都置 keep_with_next，Word 会把这些行锁在一起。
    # 必须放在填完内容之后——cell.text = "" 会重建段落，之前设的属性会被丢掉。
    # 长表（>12 行）仍允许断开，否则整块溢到下一页、留下大片空白。
    if len(rows) <= 12:
        for row in t.rows[:-1]:
            for cell in row.cells:
                for para in cell.paragraphs:
                    para.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


MISSING_IMG = []


def add_figure(doc, fig, base_dir):
    src = fig["src"]
    path = os.path.normpath(os.path.join(base_dir, src))
    if not os.path.exists(path):
        # 图缺失时不能只留一个图题，否则文档里会出现「有题无图」
        MISSING_IMG.append((src, os.path.relpath(path, ROOT)))
    if os.path.exists(path):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True        # 图与图注不许分页
        width = Cm(14.6)
        p.add_run().add_picture(path, width=width)
    if fig["caption"]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.space_after = Pt(10)
        r = p.add_run(fig["caption"])
        _set_east_asian(r, "宋体")
        r.font.size = Pt(10.5)
        r.font.color.rgb = MUTED


def add_pre(doc, text):
    text = text.strip("\n")
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.left_indent = Cm(0.4)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT      # 代码不能被两端对齐撑开
    shade(p, "F6F8FB")
    lines = text.split("\n")
    for i, line in enumerate(lines):
        r = p.add_run(line.replace("\t", "    "))
        _set_east_asian(r, "Consolas")
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGBColor(0x1B, 0x24, 0x30)
        if i < len(lines) - 1:
            r.add_break()


def compile_docx(parts, out_path, meta, with_toc=True, data=None, toc_entries=None):
    doc = Document()
    setup_page(doc)
    setup_styles(doc)
    add_cover(doc, meta)
    if with_toc:
        build_toc(doc, toc_entries)

    for path in parts:
        with open(path, "r", encoding="utf-8") as f:
            html = f.read()
        # 去掉 script/style
        html = re.sub(r"<style[\s\S]*?</style>", "", html)
        html = re.sub(r"<script[\s\S]*?</script>", "", html)
        body = re.search(r"<body[^>]*>([\s\S]*)</body>", html)
        html = body.group(1) if body else html
        parser = ReportParser()
        parser.feed(html)
        parser.close()
        if data:
            parser.blocks = apply_tokens(parser.blocks, data)
        base = os.path.dirname(path)
        for blk in parser.blocks:
            kind = blk[0]
            if kind == "h1":
                p = doc.add_paragraph(style="Heading 1")
                add_runs(p, blk[1], size=17, color=ACCENT)
                p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
                _force_heading(p, 17)
            elif kind == "h2":
                p = doc.add_paragraph(style="Heading 2")
                add_runs(p, blk[1], size=14, color=INK)
                _force_heading(p, 14)
            elif kind == "h3":
                p = doc.add_paragraph(style="Heading 3")
                add_runs(p, blk[1], size=12.5, color=INK)
                _force_heading(p, 12.5)
            elif kind == "p":
                add_paragraph(doc, blk[1], blk[2] if len(blk) > 2 else "")
            elif kind == "li":
                add_list_item(doc, blk[1])
            elif kind == "table":
                add_table(doc, blk[1])
            elif kind == "figure":
                add_figure(doc, blk[1], base)
            elif kind == "pre":
                add_pre(doc, blk[1])
            elif kind == "pagebreak":
                doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # 让 Word 打开时自动更新目录与页码
    settings = doc.settings.element
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    settings.append(update)

    # 「关键词」不该和摘要分页：让它和前一段锁在同一页
    paras = doc.paragraphs
    for i, para in enumerate(paras):
        t = para.text.strip()
        if t.startswith("关键词") or t.startswith("关键字"):
            if i:
                paras[i - 1].paragraph_format.keep_with_next = True
            para.paragraph_format.keep_together = True

    if os.path.dirname(out_path):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
    doc.save(out_path)
    # 最后一道闸：占位符没被替换的会原样印进 Word，查一次 document.xml 更保险
    import zipfile
    with zipfile.ZipFile(out_path) as z:
        xml = z.read("word/document.xml").decode("utf-8", "replace")
    if "{{" in xml:
        raise SystemExit("生成失败：document.xml 里还有 %d 处未替换的 {{...}}" % xml.count("{{"))
    return out_path



# --------------------------------------------------------------------------- #
# 数据占位符：{{p:depth.0.acc_mean}} 之类，编译时从 results.json 取值
# --------------------------------------------------------------------------- #
TOKEN = re.compile(r"\{\{([a-z0-9]+):([A-Za-z0-9_.]+)\}\}")


def _lookup(data, path):
    cur = data
    for part in path.split("."):
        if isinstance(cur, list):
            cur = cur[int(part)]
        else:
            cur = cur[part]
    return cur


def _format(kind, value):
    if kind == "p":
        return "%.2f%%" % (value * 100)
    if kind == "pct":
        return "%.1f%%" % (value * 100)
    if kind == "pp":                        # 值本身已是百分数（如 37.89 表示 37.89%）
        return "%.2f%%" % value
    if kind == "pp1":
        return "%.1f%%" % value
    if kind == "f2s":                       # 带正负号，用于「相对基线」列
        return "0.00" if abs(value) < 0.005 else "%+.2f" % value
    if kind == "f1s":
        return "0.0" if abs(value) < 0.05 else "%+.1f" % value
    if kind == "p1":
        return "%.1f%%" % (value * 100)
    if kind == "f4":
        return "%.4f" % value
    if kind == "f3":
        return "%.3f" % value
    if kind == "f2":
        return "%.2f" % value
    if kind == "f1":
        return "%.1f" % value
    if kind == "f0":
        return "%.0f" % value
    if kind == "e":
        return "%.1e" % value
    if kind == "e0":
        return "%.0e" % value
    if kind == "i":
        return str(int(value))
    return str(value)


MISSING = []


def resolve_tokens(text, data):
    if not data:
        return text

    def rep(m):
        try:
            return _format(m.group(1), _lookup(data, m.group(2)))
        except Exception as exc:
            MISSING.append((m.group(0), type(exc).__name__))
            return m.group(0)

    return TOKEN.sub(rep, text)


def apply_tokens(blocks, data):
    """对所有文本块做一次占位符替换。"""
    out = []
    for blk in blocks:
        kind = blk[0]
        if kind in ("h1", "h2", "h3"):
            blk = (kind, [(resolve_tokens(r[0], data),) + tuple(r[1:]) for r in blk[1]])
        elif kind in ("p", "li"):
            blk = (kind, [(resolve_tokens(r[0], data),) + tuple(r[1:]) for r in blk[1]]) + tuple(blk[2:])
        elif kind == "table":
            spec = {"caption": resolve_tokens(blk[1]["caption"], data),
                    "rows": [[{"text": resolve_tokens(c["text"], data), "head": c["head"],
                               "cls": c["cls"]} for c in row] for row in blk[1]["rows"]]}
            blk = ("table", spec)
        elif kind == "figure":
            blk = ("figure", {"src": blk[1]["src"],
                              "caption": resolve_tokens(blk[1]["caption"], data)})
        elif kind == "pre":
            # 代码块里也会写 {{i:derived.total_min}} 这类占位符（比如复现步骤里的耗时注释）
            blk = ("pre", resolve_tokens(blk[1], data))
        out.append(blk)
    return out


META = {
    "course": "《人工智能》课程报告（第五次）",
    "title": "面向低资源语言的\n大模型幻觉抑制",
    "subtitle": ["——对比式跨语言检索增强与事实一致性校验",
                 "基于 AfriQA 四种非洲语言的检索、重排与生成实验"],
    "tag": "对应课程「大语言模型与检索增强生成」专题（跨语言 RAG 方向）",
    "meta": [("专业班级", "计算机科学与技术"), ("姓　　名", "詹欣炜"),
             ("学　　号", "202425310724"),
             ("完成日期", "2026 年 12 月")],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-toc", action="store_true")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--toc-json", default=None,
                    help="静态目录条目 JSON：[[level, title, page], ...]")
    args = ap.parse_args()
    parts = [os.path.join(REPORT_DIR, "p%d.html" % i) for i in (1, 2, 3)]
    parts = [p for p in parts if os.path.exists(p)]
    if not parts:
        print("没找到 docs/report/p1.html 等源文件")
        sys.exit(1)
    data = None
    res_path = os.environ.get("FSL_RESULTS") or os.path.join(ROOT, "results", "results.json")
    if os.path.exists(res_path):
        with open(res_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        # 正文里的路径形如 depth.0.acc_mean / derived.cnn_gain_pp，
        # 所以把 experiments 提到顶层，与 derived、meta 并列
        data = dict(raw.get("experiments") or {})
        data.update({k: v for k, v in raw.items() if k != "experiments"})
    toc_entries = None
    if args.toc_json and os.path.exists(args.toc_json):
        with open(args.toc_json, encoding="utf-8") as f:
            toc_entries = json.load(f)
    out = compile_docx(parts, args.out, META, with_toc=not args.no_toc, data=data,
                       toc_entries=toc_entries)
    if MISSING_IMG:
        print("有 %d 张图找不到（图题会孤零零留着）：" % len(MISSING_IMG))
        for src, path in MISSING_IMG:
            print("   %-34s %s" % (src, path))
        sys.exit(3)
    if MISSING:
        print("有 %d 处占位符没解析出来（会以原文留在文档里）：" % len(MISSING))
        for tok, err in MISSING:
            print("   %-40s %s" % (tok, err))
        sys.exit(2)
    print("已生成", out, "%.1f MB" % (os.path.getsize(out) / 1024 / 1024))


if __name__ == "__main__":
    main()
