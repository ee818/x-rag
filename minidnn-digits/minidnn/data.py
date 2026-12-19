"""数据加载与预处理：UCI Optical Recognition of Handwritten Digits。

数据来自 UCI 机器学习库（Alpaydin & Kaynak, 1998）：
    optdigits.tra  3823 条训练样本
    optdigits.tes  1797 条测试样本
每条样本是 8×8 灰度图（取值 0~16）展平成的 64 维向量，末列为标签 0~9。

选它的三个理由：
1. 体量小，纯 Python 也能在秒级完成一轮训练，便于课堂现场演示；
2. 是真实施工场景采到的笔迹，含倾斜、断裂、连笔，比合成数据更能暴露模型缺陷；
3. 8×8 足够小，可以把每一层权重、每一个卷积核直接画出来给学生看。
"""

import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")

N_CLASSES = 10
SIDE = 8
DIM = SIDE * SIDE


def _read(path):
    X, y = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != DIM + 1:
                continue
            X.append([int(v) / 16.0 for v in parts[:DIM]])   # 归一化到 [0,1]
            y.append(int(parts[DIM]))
    return X, y


def load_train():
    return _read(os.path.join(DATA_DIR, "optdigits.tra"))


def load_test():
    return _read(os.path.join(DATA_DIR, "optdigits.tes"))


def split_train_val(X, y, val_ratio=0.1, seed=7):
    """从训练集里切出验证集：模型选择只看验证集，测试集留到最后。"""
    idx = list(range(len(X)))
    random.Random(seed).shuffle(idx)
    n_val = int(len(X) * val_ratio)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    return ([X[i] for i in tr_idx], [y[i] for i in tr_idx],
            [X[i] for i in val_idx], [y[i] for i in val_idx])


def to_grid(vec):
    """64 维向量 → 8×8 二维列表，便于可视化和卷积。"""
    return [list(vec[r * SIDE:(r + 1) * SIDE]) for r in range(SIDE)]


def from_grid(grid):
    return [v for row in grid for v in row]


def shift(vec, dy, dx):
    """平移数据增强：把笔画整体挪 (dy,dx)，空出的位置补 0。"""
    g = to_grid(vec)
    out = [[0.0] * SIDE for _ in range(SIDE)]
    for y in range(SIDE):
        ny = y + dy
        if not 0 <= ny < SIDE:
            continue
        for x in range(SIDE):
            nx = x + dx
            if 0 <= nx < SIDE:
                out[ny][nx] = g[y][x]
    return from_grid(out)


def class_counts(y):
    c = [0] * N_CLASSES
    for v in y:
        c[v] += 1
    return c
