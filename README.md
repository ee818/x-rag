# X-RAG：面向低资源语言的检索增强推理系统

课程：2026 秋《人工智能》期末课程论文
作者：詹欣炜（华南农业大学 数学与信息学院，学号 202425310724）
指导教师：王美华 副教授

本仓库是论文[《面向低资源语言的检索增强推理系统——对比式检索、图谱路径搜索与特征校准》](paper/)的
完整源代码与实验结果，由四次课程项目合并而成：
<https://github.com/ee818/x-rag>

| 子目录 | 模块 | 作用 |
|---|---|---|
| [`lowres-rag/`](lowres-rag/) | 检索增强生成 + 事实一致性校验 | 跨语言检索（BM25 / 双塔 / 对比微调 / 句级重排 / RRF 融合）、证据裁剪、Qwen2.5-0.5B 作答、四类判定校验器 |
| [`kg-multihop-reasoner/`](kg-multihop-reasoner/) | 知识图谱多跳路径搜索 | BFS / A* / MCTS 与学习型启发式（LR / DT / GA 权重演化）在 85 实体、329 边图谱上的对比，含 Web 工作台 |
| [`fewshot-msl/`](fewshot-msl/) | 小样本特征校准 | mini-ImageNet 5-way 5-shot：均值-方差校准（FMVC）、原型自适应（APR）、分布对齐正则、FOMAML 对照与 int8 量化 |
| [`minidnn-digits/`](minidnn-digits/) | 纯 Python 微型框架 | 卷积网络手写数字识别（NumPy 实现前向/反向、训练与评测） |
| [`paper/`](paper/) | 课程论文 | 论文终稿（docx / pdf） |

## 主要结果（摘自 `results/`）

- **跨语言检索**（1330 题，4 种非洲低资源语言）：BM25 零样本 R@1 = 37.89；句级对比微调把双塔从 18.72 拉到 29.85（相对 +59.5%），但仍未超过 BM25；英文提问从 62.03 掉到 51.50（−10.53），增益与遗忘都集中在第一轮（600 题消融子集）。
- **生成**（80 题 × 5 种证据配置，Qwen2.5-0.5B-Instruct）：无证据幻觉率 81.25%；有证据时幻觉率仍在 21–22.5%，证据质量改善未转化为生成改善。
- **校验**：四类判定把幻觉率压到 0，但错误转移为拒答与「有据但错」，报告必须连拒答率/分布一起给。
- **图谱路径搜索**（20 题总量，12 训练/8 测试；下表为 8 题测试集）：A*+GA 权重把平均展开节点数从 BFS 的 29.62 降到 12.88，A*+LR 为 13.38，MCTS 为 59.25（展开少 ≠ 时间少）。
- **小样本**：基线 41.82±1.32，完整方法 41.36±1.40，三项改动全部落在 95% CI 噪声内；静态 int8 量化 1.60× 提速、体积 1/3.9、精度 +0.12pp，动态量化反而慢 10.57×。

## 目录结构

```
x-rag/
├── lowres-rag/            # 检索 → 生成 → 校验
│   ├── xrag/              # bm25 / encoder / retriever / rerank / generate / verify / metrics
│   ├── scripts/           # run_retrieval / train_contrastive / run_llm_eval / derive / make_figures ...
│   ├── results/           # 检索、生成、消融的原始结果（json / jsonl）
│   └── docs/              # 报告与图表
├── kg-multihop-reasoner/  # 图谱多跳路径搜索
│   ├── kg_reasoner/       # kg / search / heuristics / ga / ml / mcts / agent / bench / web
│   ├── scripts/           # make_figures / make_ppt
│   ├── results/           # results.json（bench 结果、LR/DT AUC、GA 训练日志）
│   └── docs/              # 报告与截图
├── fewshot-msl/           # 小样本特征校准
│   ├── fsl/               # data / models / methods / quant / eval / bench / train
│   ├── scripts/           # fetch_data / derive / diag_calib / remeasure_cost ...
│   ├── results/           # results.json 等
│   └── docs/              # 报告与图表
├── minidnn-digits/        # 纯 Python 微型深度学习框架
│   ├── minidnn/           # 张量 / 层 / 优化器（NumPy）
│   ├── scripts/ tests/    # 训练与测试脚本
│   └── results/ docs/     # 实验结果与报告
└── paper/                 # 论文终稿
```

## 复现

环境：Python 3.10+（实测 3.13），CPU 即可完成全部实验（约 24 核 CPU 机器，笔记本可跑但慢）。

```bash
pip install torch numpy scipy scikit-learn matplotlib
```

数据与模型权重因体积原因不入库（lowres-rag 约 3.8 GB，fewshot-msl 约 5.4 GB），脚本会提示缺失项或可重新下载：

```bash
# 1) 跨语言检索：零样本七个系统 → 对比微调 → 微调后再评测 → 逐 epoch 消融
cd lowres-rag
python scripts/run_retrieval.py            # 生成 results/retrieval.json、rankings.jsonl
python scripts/train_contrastive.py        # 生成 data/ckpt/mminilm-ft
python scripts/run_retrieval.py --stage all --out results/retrieval_ft.json
# 2) 生成与校验（需要本地 Qwen2.5-0.5B-Instruct 与 MiniLM 权重）
python scripts/run_llm_eval.py             # 生成 results/llm_eval*.json(l)
python scripts/derive.py                   # 派生指标 → results/derived.json

# 3) 图谱路径搜索
cd ../kg-multihop-reasoner
python -m kg_reasoner.bench                # 生成 results/results.json

# 4) 小样本校准与量化
cd ../fewshot-msl
python scripts/fetch_data.py               # 下载 mini-ImageNet
python -m fsl.bench                        # 生成 results/results.json
python scripts/diag_calib.py               # 特征漂移诊断
```

> 说明：仓库里的 `results/` 保存了主实验的原始结果，论文中的主要表格与指标可在其中核对；前次探索性数字见 `docs/report/`，MiniDNN 结果见 `minidnn-digits/results/`。`docs/` 下保留了各阶段课程报告与图表；数据/权重目录已通过 `.gitignore` 排除。

## 演示

三套 Web 演示均在本地启动，不需要联网：

```bash
# 跨语言检索 / 生成 / 校验，浏览器打开 http://127.0.0.1:8765/
cd lowres-rag/docs/交付/系统DEMO_xrag && python app.py

# 知识图谱多跳路径搜索，浏览器打开 http://127.0.0.1:8899/
cd kg-multihop-reasoner && python -m kg_reasoner.server 8899

# 小样本识别与端侧量化，浏览器打开 http://127.0.0.1:8921/
# 需先将训练得到的 model.pt、model_fp32.onnx、model_static.onnx 放入该目录
cd fewshot-msl/docs/交付/系统DEMO_fewshot && python app.py
```

## 论文

`paper/202425310724_詹欣炜_面向低资源语言的检索增强推理系统.docx`（同名 `.pdf`）。
