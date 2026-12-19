# -*- coding: utf-8 -*-
"""给演示程序截图，供报告插图使用。

流程：起一个临时的本地服务 → 无头 Edge 截整页 → PIL 裁掉底部空白。

    python scripts/shot_demo.py
    → docs/shots/demo_main.png
"""

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "docs", "交付", "系统DEMO_fewshot_pkg")
OUT = os.path.join(ROOT, "docs", "shots")
PORT = 8931

EDGE_PATHS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def find_edge():
    for p in EDGE_PATHS:
        if os.path.exists(p):
            return p
    for name in ("msedge", "chrome"):
        p = shutil.which(name)
        if p:
            return p
    raise SystemExit("找不到 Edge/Chrome 可执行文件")


def wait_port(port, timeout=40):
    t0 = time.time()
    while time.time() - t0 < timeout:
        with socket.socket() as s:
            s.settimeout(0.3)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.25)
    return False


def crop(path, pad=8):
    from PIL import Image, ImageChops
    im = Image.open(path).convert("RGB")
    bg = Image.new("RGB", im.size, im.getpixel((im.width - 2, im.height - 2)))
    diff = ImageChops.difference(im, bg)
    bbox = diff.getbbox()
    if bbox:
        w, h = im.size
        box = (max(0, bbox[0] - pad), max(0, bbox[1] - pad),
               min(w, bbox[2] + pad), min(h, bbox[3] + pad))
        im = im.crop(box)
    im.save(path)
    return im.size


def main():
    os.makedirs(OUT, exist_ok=True)
    if not os.path.isdir(PKG):
        raise SystemExit("没有找到 %s，先跑 scripts/make_demo_package.py" % PKG)

    proc = subprocess.Popen([sys.executable, "app.py", "--port", str(PORT), "--no-open"],
                            cwd=PKG, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        if not wait_port(PORT):
            out = proc.stdout.read().decode("utf-8", "replace")
            raise SystemExit("服务没起来：\n%s" % out[-1500:])
        with urllib.request.urlopen("http://127.0.0.1:%d/api/episode?seed=12345" % PORT,
                                    timeout=30) as r:
            r.read(64)
        edge = find_edge()
        raw = os.path.join(OUT, "demo_main_raw.png")
        profiles = tempfile.mkdtemp(prefix="edge_shot_")
        cmd = [edge, "--headless=new", "--disable-gpu", "--hide-scrollbars",
               "--no-first-run", "--no-default-browser-check",
               "--user-data-dir=%s" % profiles,
               "--virtual-time-budget=9000",
               "--window-size=1240,1500",
               "--screenshot=%s" % raw,
               "http://127.0.0.1:%d/" % PORT]
        subprocess.run(cmd, timeout=180, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        if not os.path.exists(raw):
            raise SystemExit("截图失败，没有生成文件")
        size = crop(raw)
        dst = os.path.join(OUT, "demo_main.png")
        os.replace(raw, dst)
        shutil.rmtree(profiles, ignore_errors=True)
        print("截图 %s  %dx%d" % (dst, size[0], size[1]))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
