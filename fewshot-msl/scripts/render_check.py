# -*- coding: utf-8 -*-
"""把 docx/pptx 用 Office COM 转成 PDF，再渲染成 PNG，用来肉眼检查版面。

命令行没有浏览器可用时，这是唯一能确认「分页有没有断在标题上、
表格有没有被切到页脚、图片有没有压住正文」的办法。

    python scripts/render_check.py docs/交付/PPT演示文件_逐页讲稿.docx
    python scripts/render_check.py xx.pptx --pages 1 2 5
"""

import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(ROOT, "results", "_render")

PS = r'''
$ErrorActionPreference = "Stop"
$path = "{src}"
$pdf  = "{pdf}"
$app = $null
try {{
  if ($path -like "*.pptx") {{
    $app = New-Object -ComObject PowerPoint.Application
    $pres = $app.Presentations.Open($path, $true, $false, $false)
    $pres.SaveAs($pdf, 32)
    $pres.Close()
  }} else {{
    $app = New-Object -ComObject Word.Application
    $app.Visible = $false
    $app.DisplayAlerts = 0
    $doc = $app.Documents.Open($path, $false, $true)
    $doc.ExportAsFixedFormat($pdf, 17)
    $doc.Close($false)
  }}
}} finally {{
  if ($app) {{ $app.Quit() }}
}}
'''


def to_pdf(src):
    os.makedirs(TMP, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src))[0]
    pdf = os.path.join(TMP, stem + ".pdf")
    script = PS.format(src=os.path.abspath(src).replace("\\", "\\\\"),
                       pdf=os.path.abspath(pdf).replace("\\", "\\\\"))
    tmp_ps1 = os.path.join(TMP, "_conv.ps1")
    with open(tmp_ps1, "w", encoding="utf-8-sig") as f:
        f.write(script)
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                        "-File", tmp_ps1], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=300)
    if not os.path.exists(pdf):
        print(r.stdout[-1500:])
        print(r.stderr[-1500:])
        raise RuntimeError("转换失败：" + pdf)
    return pdf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--pages", nargs="*", type=int, default=None)
    ap.add_argument("--dpi", type=int, default=110)
    args = ap.parse_args()

    src = args.src if os.path.isabs(args.src) else os.path.join(ROOT, args.src)
    pdf = to_pdf(src)

    import fitz  # pymupdf
    doc = fitz.open(pdf)
    print("%s → %d 页" % (os.path.basename(pdf), doc.page_count))
    # 把页数记录下来，PPT 的「报告 35 页」这类数字就不用手改
    meta_path = os.path.join(ROOT, "results", "pages.json")
    meta = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}
    meta[os.path.splitext(os.path.basename(pdf))[0]] = doc.page_count
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    pages = args.pages or list(range(1, doc.page_count + 1))
    out = []
    for pno in pages:
        if pno < 1 or pno > doc.page_count:
            continue
        page = doc[pno - 1]
        pix = page.get_pixmap(dpi=args.dpi)
        png = os.path.join(TMP, "%s_p%02d.png" % (os.path.splitext(os.path.basename(pdf))[0], pno))
        pix.save(png)
        out.append(png)
    for p in out:
        print("  ", p)


if __name__ == "__main__":
    sys.exit(main())
