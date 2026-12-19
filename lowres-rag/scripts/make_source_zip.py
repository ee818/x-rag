# -*- coding: utf-8 -*-
"""把源码打成 zip，用于提交或托管。

数据集、模型权重、嵌入缓存都不进包：data/models（1.4 GB）、data/kb.jsonl、
data/examples.jsonl、results/*.npy 都能用 fetch_data.py 与训练脚本重新生成。
只保留代码、结果 JSON（体积小、可核对）、报告源文件与图表。

    python scripts/make_source_zip.py
"""
from __future__ import annotations

import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "docs", "交付")
ZIP_NAME = "源码_lowres-rag.zip"

SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", "_render", "交付", "ckpt",
             "models", "cache", "raw"}
SKIP_EXT = {".pyc", ".zip", ".pdf", ".log", ".npy", ".npz", ".onnx", ".pt",
            ".safetensors", ".bin", ".parquet"}
SKIP_NAMES = {"llm_eval_rows.jsonl", "llm_eval_scored.jsonl", "rankings.jsonl",
              "rankings_ft.jsonl", "kb.jsonl", "examples.jsonl"}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, ZIP_NAME)
    if os.path.exists(out):
        os.remove(out)
    n = 0
    size = 0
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
                z.write(full, os.path.join("lowres-rag", rel))
                n += 1
                size += os.path.getsize(full)
    print("打包完成：%s" % out)
    print("  %d 个文件，原始 %.1f MB，压缩后 %.1f MB"
          % (n, size / 1024 / 1024, os.path.getsize(out) / 1024 / 1024))


if __name__ == "__main__":
    main()
