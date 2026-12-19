# lowres-rag · 面向低资源语言的跨语言检索增强与幻觉抑制

四个低资源语言（斯瓦希里语 swa / 约鲁巴语 yor / 豪萨语 hau / 茨瓦纳语 twi）的检索增强问答实验：
同一知识库（3753 段）、同一批 1330 道测试题，比较**怎么找证据**（7 个检索系统）与
**怎么用证据**（5 种证据配置 × Qwen2.5-0.5B-Instruct），最后用规则化事实一致性校验器打分。

## 目录

| 路径 | 内容 |
|---|---|
| `xrag/bm25.py` `encoder.py` `retriever.py` `rerank.py` | BM25、双塔（MiniLM）、稠密索引、句级 MaxSim 重排、RRF 融合 |
| `xrag/generate.py` `verify.py` `metrics.py` `data.py` | 证据裁剪、生成、校验器、指标与数据加载 |
| `scripts/run_retrieval.py` | 检索主实验：zero / ft / hybrid / +maxsim |
| `scripts/train_contrastive.py` | 双语对比微调（句级对比 + 难负例） |
| `scripts/ablate_epochs.py` | 逐 epoch 消融（跨语言/英文/证据可答率） |
| `scripts/run_llm_eval.py` | 生成侧评测：5 种证据配置 → `results/llm_eval*.json(l)` |
| `scripts/derive.py` | 派生指标 → `results/derived.json`（论文数字来源） |
| `scripts/make_figures.py` `build_report.py` `build_docx.py` `make_demo.py` | 图表、报告、演示包 |
| `results/` | 全部原始实验产物（json / jsonl） |
| `docs/` | 第五次课程报告、图表 |

## 快速开始

需要 `pip install torch numpy scipy scikit-learn`，并把 `data/` 放好（数据与模型权重体积大，未入库）：
`data/kb.jsonl`（知识库）、`data/examples.jsonl`（1330 题）、`data/models/mminilm`、`data/models/qwen05`。

```bash
python scripts/run_retrieval.py            # 零样本检索 → results/retrieval.json
python scripts/train_contrastive.py        # 对比微调 → data/ckpt/mminilm-ft
python scripts/run_retrieval.py --stage all --out results/retrieval_ft.json
python scripts/run_llm_eval.py             # 生成评测 → results/llm_eval.json
python scripts/derive.py                   # 派生指标 → results/derived.json
```

## 关键数字

- 跨语言 BM25 R@1 37.89 / MRR 47.39 / NDCG 51.76；零样本双塔 18.72；对比微调后 29.85（+11.13，相对 +59.5%）；混合微调 38.20，仍只领先 BM25 0.31。
- 英文提问：BM25 60.60，微调后 51.50（−10.53）。
- 逐 epoch：跨语言 19.00→24.33→30.00→30.67 饱和；英文 62.00→44.50（第一轮断崖）→51.17 回不去。
- 生成（80 题）：无证据幻觉 81.25%；有证据幻觉仍在 21–22.5%；证据可答率 BM25 43.75 / 微调 41.25 / 零样本 28.75。
- 校验：幻觉率归零，但错误转移到「有据但错」与拒答；必须同时报告四类判定。

详细分析见 `../paper/` 与 `docs/`。
