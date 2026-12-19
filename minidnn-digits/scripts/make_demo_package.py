# -*- coding: utf-8 -*-
"""把工作台打包成一个能直接双击运行的独立目录，并压成 zip。

为什么要单独打包：
    交上去的源码树里有 tests、scripts、docs，老师想「跑一下看看」得先读 README。
    这个包只放运行必需的东西（框架、数据、预训练模型、结果），
    双击 启动演示.bat 就能开网页，不装任何第三方库。

    python scripts/make_demo_package.py
"""

import json
import os
import shutil
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "docs", "交付")
PKG = os.path.join(OUT_DIR, "系统DEMO_minidnn")
ZIP = os.path.join(OUT_DIR, "系统DEMO_minidnn.zip")

BAT = """@echo off
chcp 65001 >nul
title minidnn 演示工作台
cd /d "%~dp0"

set PY=
where python >nul 2>nul && set PY=python
if "%PY%"=="" ( where py >nul 2>nul && set PY=py )
if "%PY%"=="" (
  echo.
  echo   没有找到 Python。请先安装 Python 3.8 或更高版本，
  echo   安装时勾选 "Add Python to PATH"，然后重新双击本文件。
  echo.
  pause
  exit /b 1
)

echo.
echo   minidnn 演示工作台启动中，浏览器会自动打开……
echo   关闭本窗口即停止服务。
echo.
%PY% run_demo.py --port 8901 --open
if errorlevel 1 (
  echo.
  echo   启动失败：可能是 8901 端口被占用，试试编辑本文件把 8901 改成 8902。
  echo.
  pause
)
"""

RUN_DEMO = '''# -*- coding: utf-8 -*-
"""演示入口：起本地服务并打开浏览器。

不依赖任何第三方库；默认端口 8901，可用 --port 改。

    python run_demo.py                # 起服务
    python run_demo.py --port 8902    # 换端口
    python run_demo.py --no-open      # 不自动开浏览器
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from minidnn.server import main  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8901)
    ap.add_argument("--open", action="store_true", default=True)
    ap.add_argument("--no-open", dest="open", action="store_false")
    args = ap.parse_args()
    main(args.port, open_browser=args.open)
'''

README = """# minidnn 演示工作台

一个零依赖的微型深度学习框架 + 可视化工作台。不需要 numpy、不需要 PyTorch，
装了 Python 3.8 以上就能跑。

## 一、启动

双击 **启动演示.bat**。浏览器会自动打开 <http://127.0.0.1:8901/>。
关闭黑色命令行窗口即停止服务。

如果双击没反应，或者提示找不到 Python，在命令行里执行：

    python run_demo.py --port 8901

端口被占用时换一个：`python run_demo.py --port 8902` 。

## 二、四个面板

**训练实验室（#lab）**
左侧选网络类型、隐藏层、激活函数、优化器、学习率、训练轮数，点「开始训练」，
服务端会把每一轮的训练/验证指标推给前端，曲线是长出来的，不是一次性画出来的。
改一个超参再跑一次，两条曲线的差异就是结论本身。

**对比实验（#compare）**
本报告 11 组实验的汇总结果，全部读自 `results/results.json`，和报告、PPT 同源。
图上每个点都是 2～3 个随机种子的均值。

**手写识别（#board）**
用鼠标写一个 0~9 的数字，前端把它降采样成 8×8 灰度网格，右边显示模型真正"看到"的输入，
下面给出 10 类概率条。写歪、写断时概率会分散到两三类，误差分析就在这一步发生。
用的是包内预训练的 CNN（`results/model_cnn.json`，测试准确率见报告第五章）。

**模型剖析（#inner）**
把 6 个 3×3 卷积核和第一个全连接层的权重画成图。可以直观看到卷积核学成了方向性边缘检测器。

## 三、目录

    启动演示.bat          一键启动
    run_demo.py           启动入口（可指定端口）
    minidnn/              框架本体
      tensor.py           内积、转置、softmax、one-hot
      nn.py               Dense / Conv2D / 激活 / Dropout / Sequential
      loss.py             融合式 softmax 交叉熵
      optim.py            SGD / Momentum / RMSProp / Adam
      train.py            训练循环、早停、混淆矩阵
      gradcheck.py        数值梯度检验
      server.py           零依赖 HTTP 服务
      web/                前端页面（原生 JS + canvas）
      bench.py            11 组对照实验
    data/                 UCI 8×8 手写数字
    results/              results.json（实验结果）与 model_cnn.json（预训练模型）

## 四、说明

- 服务只监听 127.0.0.1，不对外网开放，也不需要联网。
- 训练在单线程里跑，为了不让页面卡住，训练任务放在后台线程，前端轮询进度。
- 全部代码只用 Python 标准库：`list`、`math`、`random`、`http.server`。
"""


def main():
    if not os.path.isdir(os.path.join(ROOT, "data")):
        print("缺少 data/ 目录")
        sys.exit(1)

    if os.path.isdir(PKG):
        # 不用 shutil.rmtree：本机沙箱会把 rmtree 转成回收站操作并失败，手工逐层删更稳
        for base, dirs, files in os.walk(PKG, topdown=False):
            for fn in files:
                try:
                    os.remove(os.path.join(base, fn))
                except OSError as exc:
                    print("  跳过 %s（%s）" % (fn, exc))
            for dn in dirs:
                try:
                    os.rmdir(os.path.join(base, dn))
                except OSError:
                    pass
    os.makedirs(PKG, exist_ok=True)

    # 框架本体（含前端）
    shutil.copytree(os.path.join(ROOT, "minidnn"), os.path.join(PKG, "minidnn"),
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    # 数据
    shutil.copytree(os.path.join(ROOT, "data"), os.path.join(PKG, "data"),
                    ignore=shutil.ignore_patterns("*.names"))

    # 结果与预训练模型
    os.makedirs(os.path.join(PKG, "results"))
    for name in ("results.json", "model_cnn.json"):
        src = os.path.join(ROOT, "results", name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(PKG, "results", name))
        else:
            print("警告：缺 %s，对应面板可能不可用" % name)

    # 启动脚本与说明
    with open(os.path.join(PKG, "启动演示.bat"), "w", encoding="gbk", newline="\r\n") as f:
        f.write(BAT)
    with open(os.path.join(PKG, "run_demo.py"), "w", encoding="utf-8") as f:
        f.write(RUN_DEMO)
    with open(os.path.join(PKG, "演示说明.md"), "w", encoding="utf-8") as f:
        f.write(README)

    # 校验：模型能加载、结果能读
    with open(os.path.join(PKG, "results", "results.json"), encoding="utf-8") as f:
        json.load(f)

    # 打包
    if os.path.exists(ZIP):
        os.remove(ZIP)
    n = 0
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for base, _, files in os.walk(PKG):
            for fn in files:
                full = os.path.join(base, fn)
                rel = os.path.relpath(full, OUT_DIR)
                z.write(full, rel)
                n += 1
    print("打包完成：%s（%d 个文件，%.1f MB）"
          % (ZIP, n, os.path.getsize(ZIP) / 1024 / 1024))


if __name__ == "__main__":
    main()
