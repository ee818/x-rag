# 从反向传播到卷积：一个零依赖微型深度学习框架的设计与实证

《人工智能》课程第四次课堂报告配套系统，对应教材 **第八章 人工神经网络与深度学习**。
在不引入 numpy / PyTorch 的前提下，用纯 Python 手写感知机、反向传播、卷积、优化器与正则化，
并在 UCI 手写数字集（8×8，3823 训练 / 1797 测试）上完成一组可复现的对比实验。

## 1. 亮点

| 维度 | 内容 |
|---|---|
| 依赖 | **仅 Python 标准库**，无 numpy / PyTorch，任意教学机可跑 |
| 网络 | MLP（0～3 隐藏层）与迷你 CNN（6 个 3×3 卷积核） |
| 反向传播 | 逐层显式实现，**数值梯度检验最大相对误差 5.4×10⁻⁷** |
| 优化器 | SGD / Momentum / RMSProp / Adam，同一接口可切换 |
| 正则化 | L2 权重衰减、倒置 Dropout、验证集早停 |
| 实验 | 11 组对照（深度、激活、优化器、初始化、学习率、正则化、CNN、增强、数据量…） |
| 演示 | 零依赖 Web 工作台：现场训练、手写识别、卷积核可视化、混淆矩阵 |

## 2. 快速开始

```bash
# 1) 跑全部实验，写出 results/results.json（约 37 分钟）
python -m minidnn.bench

# 2) 训练演示模型（工作台的手写识别要用）
python scripts/train_demo_model.py

# 3) 启动工作台
python -m minidnn.server 8899
#    浏览器打开 http://127.0.0.1:8899/

# 4) 单元测试（28 条）
python -m unittest discover -s tests

# 5) 重新生成报告图表（需 matplotlib，仅作图用）
python scripts/make_figures.py
```

## 3. 核心结果

<!-- RESULTS:BEGIN 由 scripts/make_readme.py 自动生成，勿手改 -->
| 对比 | 结果 |
|---|---|
| 梯度检验 | MLP 6.8e-08，CNN 5.4e-07（判据 1e-6） |
| 深度（3 种子） | 无隐藏层 94.99% → 1 层 64-32-10 95.57% → 2 层 64-32-16-10 95.16% → 3 层 64-64-32-16-10 95.21% |
| 激活函数（2 种子） | tanh 最高（96.19%）；sigmoid 首层梯度范数 0.228，ReLU 0.996 |
| 优化器（2 种子） | Momentum 最好（95.39%），SGD 最低（94.05%），极差 1.34 pp |
| 正则化 | 无正则训练/测试差 3.56 pp，Dropout 0.3 降到 0.17 pp |
| 卷积 | CNN 96.97% vs MLP 95.75%（+1.22 pp），参数量 7334 vs 2410 |
| 误差 | 测试 97.27%，宏 F1 0.973，错分 49 / 1797 |
<!-- RESULTS:END -->

（上表数字由 `results/results.json` 生成，报告与界面共用同一份数据。）

## 4. 目录结构

```
minidnn-digits/
├── minidnn/
│   ├── tensor.py      # 向量/矩阵基础运算
│   ├── nn.py          # Dense / Conv2D / Reshape / Flatten / 激活 / Dropout
│   ├── loss.py        # softmax 交叉熵（融合实现）
│   ├── optim.py       # SGD / Momentum / RMSProp / Adam
│   ├── init.py  (见 nn._init_matrix)  # zeros / small / xavier / he
│   ├── models.py      # MLP 与 CNN 组装
│   ├── train.py       # mini-batch 训练、早停、指标
│   ├── gradcheck.py   # 数值梯度检验
│   ├── persist.py     # 参数存取（JSON）
│   ├── bench.py       # 11 组实验 → results.json
│   ├── server.py      # http.server 接口
│   └── web/           # 工作台前端（无框架）
├── data/              # UCI optdigits（tra/tes/names）
├── results/           # results.json、model_cnn.json
├── tests/test_suite.py
├── scripts/           # 图表、PPT、Word 报告、讲稿、打包
│   ├── derive.py            # 从结果里算派生指标（差值、倍数），供正文引用
│   ├── check_tokens.py      # 编译前自检：正文占位符能否在 JSON 里取到
│   ├── make_figures.py      # 15 张图 → docs/figures
│   ├── make_ppt.py          # 19 页 PPT
│   ├── build_docx.py        # HTML 源 → Word 报告（含目录、页码、图表、代码块）
│   ├── make_script.py       # PPT 演示文件（逐页讲稿）
│   ├── make_readme.py       # 同步本文件的核心结果表
│   ├── make_demo_package.py # 打包可双击运行的演示目录
│   ├── render_check.py      # COM 转 PDF + 渲染 PNG，检查版面
│   └── train_demo_model.py  # 单独训练工作台用的演示模型
└── docs/              # 图表、截图、报告、交付物```

## 5. 关键设计说明

1. **不自动微分**：每层手写 forward/backward。卷积的反向是把上游梯度「散射」回输入图，
   与全连接的矩阵转置本质相同，但更能看清权值共享带来的梯度累加。
2. **梯度检验先行**：先证明反向传播写对了（相对误差 10⁻⁸～10⁻⁷ 量级），再谈精度，
   避免把「梯度写错」误判为「模型不行」。
3. **协议干净**：训练集切 10% 作验证集，早停与选型只看验证集，测试集只报告一次。
4. **数据留白**：8×8 分辨率下 4/9、7/1 等字形本身易混，误差分析给出真实错分样本，
   说明剩余错误里有多少是模型问题、多少是数据分辨率的天花板。

## 6. 已知局限

- 纯 Python 训练慢（MLP 约 1.2 s/轮，CNN 约 4.9 s/轮），无法扩展到 MNIST 28×28 全量；
- 仅实现单通道、单卷积层，未涉及 BatchNorm、残差连接与注意力；
- 8×8 分辨率限制了可达到的精度上限（人类也有明显分歧）。

## 7. 数据来源与许可

UCI Machine Learning Repository: Optical Recognition of Handwritten Digits
（Alpaydin & Kaynak, 1998）。课程作业用途，代码可自由参考。
