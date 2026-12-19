# fewshot-msl · 小样本学习中的特征分布校准

mini-ImageNet 上的一次完整小样本实验：**轻量 ResNet12 主干 + 特征均值-方差校准（FMVC）+
原型自适应更新（APR）+ 训练侧分布对齐正则**，对照 ProtoNet 基线与一阶 MAML，
并把模型量化后做端侧延迟/体积/精度验证。

全部实验在**只有 CPU** 的笔记本上跑完，不下载任何预训练权重。

## 结论速览

| 项 | 结果 |
|---|---|
| 主协议 | 5-way 5-shot，200 个测试 episode，报告均值与 95% 置信区间 |
| 基线（ResNet12-lite + 原型分类） | 见 `results/results.json` 的 `derived.acc_base` |
| 三项改动的增益 | `derived.gain_mv_pp` / `gain_apr_pp` / `gain_align_pp`，**全部落在 ±`ci_mean_pp` 的噪声内** |
| 端侧 | 静态 int8：体积压到 1/3.9、延迟 0.63 倍（1.6× 加速）、精度变化在噪声内；**动态 int8 反而慢 10.6 倍** |

**本文的主要结论是一个负结果**：统计量校准在「支持集与查询集同分布采样」的协议下近乎
恒等变换——把均值对齐到基类统计量，准确率变化恰好 0.00 个百分点（`derived.diag_to_base_mean_pp`），
与「平移不改变最近原型判决」的推导一致。方法在跨域小样本里才可能生效。详见报告 5.3 节。

所有数字只有一份来源：`results/results.json`。报告、PPT、讲稿、README 都从它取数。

## 目录

```
fewshot-msl/
├── fsl/
│   ├── data.py      parquet → npy、episode 采样、数据增强
│   ├── models.py    ResNet12（tiny / lite / 标准）/ Conv4
│   ├── methods.py   原型分类、FMVC、APR、分布对齐正则
│   ├── train.py     episodic 训练 + FOMAML
│   ├── eval.py      编码/打分分离的评测、置信区间、漂移度量
│   ├── quant.py     ONNX 导出、动态/静态 int8、延迟测量
│   └── bench.py     全部实验的编排与结果落盘
├── scripts/         数据下载、派生量、图表、报告/PPT/讲稿、渲染校验、打包
├── tests/           35 条单元测试（不依赖大数据可直接跑）
├── docs/report/     报告正文源文件（HTML → docx）
├── docs/figures/    图表（由 make_figures.py 生成）
├── docs/交付/       DEMO 包、讲稿、源码 zip
└── results/         results.json、checkpoint、edge/
```

## 跑起来

```bash
# 0) 依赖：numpy torch pillow pyarrow onnx onnxruntime python-docx python-pptx matplotlib pymupdf
pip install -r requirements.txt

# 1) 数据（约 3.7 GB parquet → 1.3 GB npy）
python -m fsl.data

# 2) 单元测试
python -m unittest tests.test_suite -v

# 3) 全部实验（CPU 约 1 小时；--quick 可 2 分钟冒烟）
python -m fsl.bench

# 4) 校准诊断（可选，用来解释「增益为什么在噪声里」）
python scripts/diag_calib.py --episodes 150
python scripts/eval_tta.py               # 翻转 TTA 与校准的组合

# 5) 派生量 → 图表 → 报告 → 幻灯片 → 讲稿
python scripts/derive.py
python scripts/make_figures.py
python scripts/build_report.py
python scripts/make_ppt.py
python scripts/make_script.py

# 6) DEMO 与打包
python scripts/make_demo_package.py
python scripts/make_source_zip.py
```

## DEMO

`docs/交付/系统DEMO_fewshot_pkg/` 里是一个独立的交互演示：双击 `启动演示.bat`，
浏览器打开后可以随机抽一个 5-way 任务，对比四种推理配置的判断，
以及查看 ONNX 引擎在本机上的实测延迟。只依赖 numpy / torch / onnxruntime（图像编码用标准库）。

## 关于数据的一次返工

第一次下载时用的是镜像上标着 mini-ImageNet 的某个数据集，解压后是「100 类 × 500 张」，
这是 CIFAR-100 的形状，只是被放大到了 84×84。mini-ImageNet 是「100 类 × 600 张」。
现在 `fsl/data.py` 跑完会打印三项统计（类别数 / 总数 / 每类张数），对不上就是拿错了数据。
