# -*- coding: utf-8 -*-
"""把源码打成 zip，用于提交到代码托管平台或直接交作业。

数据集（data/*.npy，1.3 GB）与 checkpoint、ONNX 引擎不进包：
前者用 scripts/fetch_data.py 重新下载，后者跑一遍 bench 就能重生成。

排除规则：缓存、渲染中间产物、交付物本身（避免 zip 里套 zip）。

    python scripts/make_source_zip.py
"""

import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "docs", "交付")
ZIP_NAME = "源码_fewshot-msl.zip"

SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", "_render", "交付",
             "raw", "edge", "ckpt", "raw_cifar100"}
SKIP_EXT = {".pyc", ".zip", ".pdf", ".log", ".npy", ".npz", ".onnx", ".pt", ".parquet"}
# 临时/中间文件：不想让它们进交付包，也不想删掉（重跑脚本还会生成）
SKIP_NAMES = {"toc.prev.json", "_fake_schema.json", "results.old_singleseed.json"}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, ZIP_NAME)
    if os.path.exists(out):
        os.remove(out)
    n, size = 0, 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for base, dirs, files in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for fn in files:
                if os.path.splitext(fn)[1].lower() in SKIP_EXT:
                    continue
                if fn in SKIP_NAMES:
                    continue
                full = os.path.join(base, fn)
                rel = os.path.relpath(full, ROOT)
                z.write(full, os.path.join("fewshot-msl", rel))
                n += 1
                size += os.path.getsize(full)
    print("打包完成：%s" % out)
    print("  %d 个文件，原始 %.1f MB，压缩后 %.1f MB"
          % (n, size / 1024 / 1024, os.path.getsize(out) / 1024 / 1024))


if __name__ == "__main__":
    main()
