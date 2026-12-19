# -*- coding: utf-8 -*-
"""下载 mini-ImageNet 并转成 npy。断点续传，可重复执行。

    python scripts/fetch_data.py            # 下载 + 转换
    python scripts/fetch_data.py --skip-dl  # 只转换（分片已在本地）

数据源：HuggingFace 镜像上的 GATE-engine/mini_imagenet（TFDS 版，84×84，
train/val/test = 38400/9600/12000，即 64/16/20 类 × 600 张）。
"""

import argparse
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from fsl.data import RAW_DIR, SPLITS  # noqa: E402

MIRROR = "https://hf-mirror.com/datasets/GATE-engine/mini_imagenet/resolve/main/data/"


def fetch(name, retries=3):
    dst = os.path.join(RAW_DIR, name)
    url = MIRROR + name
    for attempt in range(retries):
        have = os.path.getsize(dst) if os.path.exists(dst) else 0
        req = urllib.request.Request(url, headers={"Range": "bytes=%d-" % have,
                                                   "User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(dst, "ab") as f:
                total = r.headers.get("Content-Length")
                got = 0
                t0 = time.time()
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                print("  %-52s +%.1f MB  %.2f MB/s"
                      % (name, got / 1048576, got / 1048576 / max(1e-6, time.time() - t0)),
                      flush=True)
            return dst
        except Exception as exc:
            print("  %s 第 %d 次失败：%s" % (name, attempt + 1, exc), flush=True)
            time.sleep(3)
    raise SystemExit("下载失败：%s" % name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-dl", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(RAW_DIR, exist_ok=True)
    names = [f for fs in SPLITS.values() for f in fs]
    if not args.skip_dl:
        todo = [n for n in names if not _complete(n)]
        print("待下载 %d 个分片（已完整 %d 个）" % (len(todo), len(names) - len(todo)))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(fetch, todo))
    from fsl.data import prepare
    prepare()
    print("完成")


def _complete(name):
    path = os.path.join(RAW_DIR, name)
    return os.path.exists(path) and os.path.getsize(path) > 300 * 1048576


if __name__ == "__main__":
    main()
