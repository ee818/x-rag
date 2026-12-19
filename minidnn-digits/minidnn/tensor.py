"""张量/向量基础运算：只用 list 与 math。

Python 的 `sum(map(operator.mul, a, b))` 在 C 层循环，比手写 for 快 3~5 倍，
这是纯 Python 能跑动神经网络的关键技巧。
"""

import math
from operator import mul

Vector = list
Matrix = list


def zeros(n):
    return [0.0] * n


def zeros2(r, c):
    return [[0.0] * c for _ in range(r)]


def dot(a, b):
    """向量内积。"""
    return sum(map(mul, a, b))


def matvec(W, x):
    """矩阵 × 向量：W 为 [out][in]，返回长度 out 的向量。"""
    return [sum(map(mul, row, x)) for row in W]


def transpose(W):
    """矩阵转置：把 [out][in] 变成 [in][out]，用于反向传播。"""
    if not W:
        return []
    return [list(col) for col in zip(*W)]


def softmax(z):
    """数值稳定的 softmax：先减去最大值，避免 exp 溢出。"""
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def argmax(v):
    best, idx = v[0], 0
    for i in range(1, len(v)):
        if v[i] > best:
            best, idx = v[i], i
    return idx


def one_hot(k, n):
    v = [0.0] * n
    v[k] = 1.0
    return v


def norm(v):
    return math.sqrt(sum(x * x for x in v))


def mean(v):
    return sum(v) / len(v) if v else 0.0


def clip(v, lo, hi):
    return [lo if x < lo else (hi if x > hi else x) for x in v]
