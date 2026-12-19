"""神经网络层：Dense / Conv2D / Flatten / 激活函数 / Dropout / Sequential。

每一层都实现三件事：
    forward(x)      前向计算并缓存反向传播需要的东西
    backward(dout)  给定上游梯度，返回对输入的梯度，同时累积参数梯度
    params()        暴露 (参数, 梯度) 句柄，交给优化器原地更新

不做自动微分是刻意的：第八章的重点是让读者看清 dW = dz · xᵀ 到底怎么落地。
"""

import math
import random

from .tensor import dot, matvec, softmax, transpose, zeros2


class Module:
    """所有层的基类。"""

    training = True

    def forward(self, x):
        raise NotImplementedError

    def backward(self, dout):
        raise NotImplementedError

    def params(self):
        return []

    def n_params(self):
        return sum(_size(p["p"]) for p in self.params())

    def train(self, mode=True):
        self.training = mode
        return self

    def eval(self):
        return self.train(False)


def _size(v):
    """递归统计参数个数，兼容向量、矩阵与三维卷积核。"""
    if isinstance(v, list) and v and isinstance(v[0], list):
        return sum(_size(sub) for sub in v)
    return len(v)


# --------------------------------------------------------------------------- #
# 全连接层
# --------------------------------------------------------------------------- #
class Dense(Module):
    """y = W x + b，W 形状 [out][in]。"""

    def __init__(self, n_in, n_out, init="he", rng=None):
        rng = rng or random.Random(0)
        self.n_in, self.n_out = n_in, n_out
        self.W = _init_matrix(init, n_in, n_out, rng)
        self.b = [0.0] * n_out
        self.dW = zeros2(n_out, n_in)
        self.db = [0.0] * n_out
        self._x = None

    def forward(self, x):
        self._x = x
        return [v + bi for v, bi in zip(matvec(self.W, x), self.b)]

    def backward(self, dout):
        # dW = dout ⊗ x，db = dout，dx = Wᵀ dout
        for j, g in enumerate(dout):
            if g == 0.0:
                continue
            row, drow, x = self.W[j], self.dW[j], self._x
            for i in range(len(x)):
                drow[i] += g * x[i]
            self.db[j] += g
        return [dot(col, dout) for col in zip(*self.W)]

    def params(self):
        return [{"p": self.W, "g": self.dW}, {"p": self.b, "g": self.db}]


def _init_matrix(kind, n_in, n_out, rng):
    """初始化策略：zeros / small / xavier / he。"""
    if kind == "zeros":
        return zeros2(n_out, n_in)
    if kind == "small":                       # 标准差 0.01 的均匀分布
        return [[rng.uniform(-0.01, 0.01) for _ in range(n_in)] for _ in range(n_out)]
    if kind == "xavier":                      # 兼顾前向与反向方差
        lim = math.sqrt(6.0 / (n_in + n_out))
        return [[rng.uniform(-lim, lim) for _ in range(n_in)] for _ in range(n_out)]
    # he：为 ReLU 设计，方差 2/n_in
    std = math.sqrt(2.0 / n_in)
    return [[rng.gauss(0.0, std) for _ in range(n_in)] for _ in range(n_out)]


# --------------------------------------------------------------------------- #
# 卷积层（单通道输入，多卷积核，3×3，步长 1，无填充）
# --------------------------------------------------------------------------- #
class Conv2D(Module):
    """out[f][y][x] = Σ_{dy,dx} W[f][dy][dx] · img[y+dy][x+dx] + b[f]

    输入 8×8、3×3 核 → 输出 6×6，特征图个数 = 卷积核个数 k。
    """

    def __init__(self, k=6, size=3, init="he", rng=None):
        rng = rng or random.Random(0)
        self.k, self.size = k, size
        std = math.sqrt(2.0 / (size * size))
        self.W = [[[rng.gauss(0.0, std) for _ in range(size)] for _ in range(size)]
                  for _ in range(k)]
        self.b = [0.0] * k
        self.dW = [[[0.0] * size for _ in range(size)] for _ in range(k)]
        self.db = [0.0] * k
        self._img = None

    def forward(self, img):
        self._img = img
        H = len(img) - self.size + 1
        W, b, s = self.W, self.b, self.size
        out = []
        for f in range(self.k):
            wf, row_out = W[f], []
            for y in range(H):
                acc_row = []
                for x in range(H):
                    acc = b[f]
                    for dy in range(s):
                        iy = img[y + dy]
                        wrow = wf[dy]
                        for dx in range(s):
                            acc += wrow[dx] * iy[x + dx]
                    acc_row.append(acc)
                row_out.append(acc_row)
            out.append(row_out)
        return out

    def backward(self, dout):
        H = len(self._img) - self.size + 1
        s, img = self.size, self._img
        dimg = zeros2(len(img), len(img[0]))
        for f in range(self.k):
            wf, dwf = self.W[f], self.dW[f]
            self.db[f] += sum(sum(r) for r in dout[f])
            for y in range(H):
                for x in range(H):
                    g = dout[f][y][x]
                    if g == 0.0:
                        continue
                    for dy in range(s):
                        for dx in range(s):
                            dwf[dy][dx] += g * img[y + dy][x + dx]
                            dimg[y + dy][x + dx] += g * wf[dy][dx]
        return dimg

    def params(self):
        return [{"p": self.W, "g": self.dW}, {"p": self.b, "g": self.db}]


class Reshape(Module):
    """把展平的 64 维向量还原成 8×8 图，反向时再拉平。

    这样数据层统一用一维向量，卷积层内部才关心二维结构。
    """

    def __init__(self, rows, cols):
        self.rows, self.cols = rows, cols

    def forward(self, x):
        r, c = self.rows, self.cols
        return [list(x[i * c:(i + 1) * c]) for i in range(r)]

    def backward(self, dout):
        return [v for row in dout for v in row]


class Flatten(Module):
    """把 [k][H][W] 拉平成 k·H·W 向量，反向时还原形状。"""

    def __init__(self):
        self._shape = None

    def forward(self, x):
        self._shape = (len(x), len(x[0]), len(x[0][0]))
        return [v for plane in x for row in plane for v in row]

    def backward(self, dout):
        k, H, W = self._shape
        out = []
        p = 0
        for _ in range(k):
            plane = []
            for _ in range(H):
                plane.append(dout[p:p + W])
                p += W
            out.append(plane)
        return out


# --------------------------------------------------------------------------- #
# 激活函数
# --------------------------------------------------------------------------- #
class ReLU(Module):
    def __init__(self):
        self._mask = None

    def forward(self, x):
        self._mask = [1.0 if v > 0 else 0.0 for v in x]
        return [v if v > 0 else 0.0 for v in x]

    def backward(self, dout):
        return [g * m for g, m in zip(dout, self._mask)]


class Sigmoid(Module):
    def __init__(self):
        self._y = None

    def forward(self, x):
        y = []
        for v in x:
            if v >= 0:
                e = math.exp(-v)
                y.append(1.0 / (1.0 + e))
            else:                                  # 避免 exp 溢出
                e = math.exp(v)
                y.append(e / (1.0 + e))
        self._y = y
        return y

    def backward(self, dout):
        return [g * y * (1.0 - y) for g, y in zip(dout, self._y)]


class Tanh(Module):
    def __init__(self):
        self._y = None

    def forward(self, x):
        self._y = [math.tanh(v) for v in x]
        return self._y

    def backward(self, dout):
        return [g * (1.0 - y * y) for g, y in zip(dout, self._y)]


def build_activation(name):
    name = (name or "relu").lower()
    if name == "relu":
        return ReLU()
    if name == "sigmoid":
        return Sigmoid()
    if name == "tanh":
        return Tanh()
    if name == "linear":
        return _Linear()
    raise ValueError("未知激活函数: %s" % name)


class _Linear(Module):
    def forward(self, x):
        return list(x)

    def backward(self, dout):
        return list(dout)


# --------------------------------------------------------------------------- #
# Dropout
# --------------------------------------------------------------------------- #
class Dropout(Module):
    """倒置 Dropout：训练时按概率丢弃并按 1/(1-p) 放大，测试时恒等。"""

    def __init__(self, p=0.2, rng=None):
        self.p = p
        self.rng = rng or random.Random(0)
        self._mask = None

    def forward(self, x):
        if not self.training or self.p <= 0:
            self._mask = None
            return x
        keep = 1.0 - self.p
        mask = [(0.0 if self.rng.random() < self.p else 1.0 / keep) for _ in x]
        self._mask = mask
        return [v * m for v, m in zip(x, mask)]

    def backward(self, dout):
        if self._mask is None:
            return dout
        return [g * m for g, m in zip(dout, self._mask)]


# --------------------------------------------------------------------------- #
# 序列容器
# --------------------------------------------------------------------------- #
class Sequential(Module):
    def __init__(self, layers):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dout):
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    def params(self):
        out = []
        for layer in self.layers:
            out.extend(layer.params())
        return out

    def n_params(self):
        return sum(layer.n_params() for layer in self.layers)

    def train(self, mode=True):
        for layer in self.layers:
            layer.train(mode)
        return self
