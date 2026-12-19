# -*- coding: utf-8 -*-
"""打包系统 DEMO：把演示程序、模型、ONNX 引擎和一小份测试图装进一个独立目录。

为什么要单独打包：
    交上去的源码树里有 tests、scripts、docs，老师想「跑一下看看」得先读 README。
    这个包只放运行必需的东西，双击 启动演示.bat 就能开网页，不需要原始数据集。

    python scripts/make_demo_package.py
"""

import os
import shutil
import sys
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SRC = os.path.join(ROOT, "docs", "交付", "系统DEMO_fewshot")
PKG = os.path.join(ROOT, "docs", "交付", "系统DEMO_fewshot_pkg")
CKPT = os.path.join(ROOT, "results", "ckpt", "align_s0.pt")
EDGE = os.path.join(ROOT, "results", "edge")
ZIP = os.path.join(ROOT, "docs", "交付", "系统DEMO_fewshot.zip")
N_CLASS, PER_CLASS = 20, 30


def clean_dir(path):
    """不用 shutil.rmtree：沙箱里它会被转成回收站操作而失败。"""
    if not os.path.isdir(path):
        return
    for base, dirs, files in os.walk(path, topdown=False):
        for fn in files:
            p = os.path.join(base, fn)
            try:
                os.chmod(p, 0o666)
            except OSError:
                pass
            os.remove(p)
        for dn in dirs:
            os.rmdir(os.path.join(base, dn))


def make_data(out):
    from fsl.data import load_split
    x, y = load_split("test")
    idx = []
    for c in range(N_CLASS):
        w = np.where(y == c)[0]
        idx.append(w[:PER_CLASS])
    idx = np.concatenate(idx)
    np.savez_compressed(out, x=np.asarray(x[idx]), y=np.asarray(y[idx]))
    return len(idx)


def write_bat(path):
    txt = ("@echo off\r\n"
           "chcp 65001 >nul\r\n"
           "cd /d %~dp0\r\n"
           "echo 正在启动小样本识别演示，浏览器会自动打开……\r\n"
           "python app.py --port 8921\r\n"
           "if errorlevel 1 pause\r\n")
    with open(path, "w", encoding="gbk", newline="") as f:
        f.write(txt)


README = """# 小样本识别演示（系统 DEMO）

5-way 5-shot / 1-shot 的交互式演示：随机抽一个任务，显示支持集与查询集，
并对比「基线 / 均值校准 / 均值+方差校准 / 全量」四种推理配置的判断结果。
第四个面板给出 ONNX Runtime（CPU 单线程）上的实测延迟与体积。

## 怎么跑

Windows 双击 `启动演示.bat`（或在本目录执行 `python app.py`），
浏览器打开 http://127.0.0.1:8921/ 。

依赖：Python 3.9+、numpy、torch（CPU 版即可）、pillow、onnxruntime。
不需要 GPU，不需要重新训练，也不需要原始数据集。

## 目录

| 文件 | 说明 |
|---|---|
| `app.py` | 本地服务（标准库 http.server，不依赖 Flask） |
| `index.html` | 单页界面，原生 JS，无外部资源 |
| `model.pt` | 训练好的轻量 ResNet12 权重 + 全局特征统计量 |
| `model_fp32.onnx` | 导出的 ONNX 引擎（单文件） |
| `model_static.onnx` | 静态 int8 量化版（64 张校准图） |
| `demo_data.npz` | 20 类 × 30 张测试图（84×84），够抽任意多回合 |
| `fsl/` | 推理用到的两个模块：主干与校准/原型算法 |

## 说明

- 「原型位移」= 自适应更新后原型相对初始原型的平均移动距离，按特征范数归一。
- 端侧面板是本机实测值，换机器会变；但「静态量化约快 1.5 倍、动态量化反而更慢」
  这个结论与具体芯片无关，原因见课程报告 5.11 节。
- 演示里的准确率是「单个 episode」的准确率，波动很大（30 张图，差 1 张就是 3.3 pp）；
  报告里的数字是 200 个 episode 的平均值。
"""


def main():
    if not os.path.exists(CKPT):
        raise SystemExit("找不到 checkpoint：%s（先跑 python -m fsl.bench）" % CKPT)

    clean_dir(PKG)
    os.makedirs(os.path.join(PKG, "fsl"), exist_ok=True)

    shutil.copy2(os.path.join(SRC, "app.py"), os.path.join(PKG, "app.py"))
    shutil.copy2(os.path.join(SRC, "index.html"), os.path.join(PKG, "index.html"))
    for fn in ("methods.py", "models.py", "__init__.py"):
        shutil.copy2(os.path.join(ROOT, "fsl", fn), os.path.join(PKG, "fsl", fn))

    shutil.copy2(CKPT, os.path.join(PKG, "model.pt"))
    for src, dst in (("align_s0_fp32.onnx", "model_fp32.onnx"),
                     ("align_s0_static.onnx", "model_static.onnx")):
        p = os.path.join(EDGE, src)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(PKG, dst))
        else:
            print("  缺少 %s（端侧面板会降级）" % src)

    n = make_data(os.path.join(PKG, "demo_data.npz"))

    write_bat(os.path.join(PKG, "启动演示.bat"))
    with open(os.path.join(PKG, "演示说明.md"), "w", encoding="utf-8") as f:
        f.write(README)

    if os.path.exists(ZIP):
        os.remove(ZIP)
    total = 0
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for base, _, files in os.walk(PKG):
            for fn in files:
                p = os.path.join(base, fn)
                arc = os.path.join("系统DEMO_fewshot", os.path.relpath(p, PKG))
                z.write(p, arc)
                total += 1
    size = os.path.getsize(ZIP) / 1048576
    print("打包完成：%d 个文件，演示集 %d 张，zip %.2f MB" % (total, n, size))
    print("目录   %s" % PKG)
    print("压缩包 %s" % ZIP)


if __name__ == "__main__":
    main()
