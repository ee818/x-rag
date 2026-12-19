# -*- coding: utf-8 -*-
"""生成带真实页码的 Word 报告。

为什么要多跑几遍：
    目录里的页码只能在排版完成之后才知道，而目录本身又占页面，
    一改页码就可能引起翻页（鸡生蛋）。做法是迭代：
        先排一版 → 转 PDF 读标题所在页 → 把页码写进目录 → 再排一版 → 比对
    直到两版页码完全一致为止（通常 2~3 轮收敛）。

    python scripts/build_report.py
"""

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from render_check import to_pdf  # noqa: E402

DOCX = os.path.join(ROOT, "docs", "人工智能课程报告_第五次_面向低资源语言的大模型幻觉抑制.docx")
TOC_JSON = os.path.join(ROOT, "results", "toc.json")


def build(toc_json=None):
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "build_docx.py")]
    if toc_json:
        cmd += ["--toc-json", toc_json]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise RuntimeError("build_docx 失败")
    return r.stdout.strip()


def read_toc():
    import pymupdf
    pdf = to_pdf(DOCX)
    doc = pymupdf.open(pdf)
    toc = [[lvl, title, page] for lvl, title, page in doc.get_toc() if lvl <= 2]
    return toc, doc.page_count


def main():
    prev = None
    with_toc = False          # 第一遍不带目录条目，先量出各标题的真实页码
    for i in range(1, 5):
        out = build(TOC_JSON if with_toc else None)
        with_toc = True
        toc, pages = read_toc()
        print("第 %d 轮：%d 页，目录 %d 条" % (i, pages, len(toc)))
        if prev is not None and toc == prev:
            print("页码已稳定，收敛于第 %d 轮" % i)
            break
        prev = toc
        with open(TOC_JSON, "w", encoding="utf-8") as f:
            json.dump(toc, f, ensure_ascii=False, indent=1)
    else:
        print("警告：4 轮仍未完全收敛，目录页码可能有一页偏差")

    # 最后再从稳定版本的 PDF 上记一次真实页数，供 PPT 引用
    toc, pages = read_toc()
    meta_path = os.path.join(ROOT, "results", "pages.json")
    meta = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}
    meta[os.path.splitext(os.path.basename(DOCX))[0]] = pages
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print("最终：%s（%d 页）" % (os.path.basename(DOCX), pages))


if __name__ == "__main__":
    main()
