"""模型定义：多层感知机与迷你卷积网络。

结构刻意保持“教科书形状”：
    MLP:  [Dense] → 激活 → ... → [Dense 10]        （10 个 logits）
    CNN:  Conv2D(k,3×3) → 激活 → Flatten → Dense → 激活 → Dense 10
"""

import random

from .nn import (Conv2D, Dense, Dropout, Flatten, Reshape, Sequential,
                 build_activation)


def build_mlp(depths=(64, 32, 10), act="relu", init="he", dropout=0.0, seed=0):
    """按层宽列表拼一个 MLP。depths 首元素是输入维度，末元素是类别数。"""
    rng = random.Random(seed)
    layers = []
    for i in range(len(depths) - 1):
        layers.append(Dense(depths[i], depths[i + 1], init=init, rng=rng))
        if i < len(depths) - 2:                    # 最后一层不做激活，输出 logits
            layers.append(build_activation(act))
            if dropout > 0:
                layers.append(Dropout(dropout, rng=rng))
    return Sequential(layers)


def build_cnn(k=6, hidden=32, act="relu", init="he", dropout=0.0, seed=0):
    """8×8 输入 → k 个 6×6 特征图 → 全连接。"""
    rng = random.Random(seed)
    feat = k * 6 * 6
    layers = [
        Reshape(8, 8),
        Conv2D(k=k, size=3, init=init, rng=rng),
        Flatten(),                     # 先拉平，激活函数即可按元素处理
        build_activation(act),
        Dense(feat, hidden, init=init, rng=rng),
        build_activation(act),
    ]
    if dropout > 0:
        layers.append(Dropout(dropout, rng=rng))
    layers.append(Dense(hidden, 10, init=init, rng=rng))
    return Sequential(layers)


def describe(model):
    """返回每层名称与参数量，用于报告中的结构表。"""
    rows = []
    for layer in getattr(model, "layers", []):
        rows.append((type(layer).__name__, layer.n_params()))
    rows.append(("合计", model.n_params()))
    return rows
