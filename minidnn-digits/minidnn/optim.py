"""优化器：SGD / Momentum / RMSProp / Adam。

参数可能是一维向量（偏置）、二维矩阵（全连接权重）或三维张量（卷积核），
所以所有更新都先递归到“叶子一维列表”，再逐元素施加公式。
这样同一套优化器可以无差别地作用在任何层上。
"""

import math


def leaves(v):
    """递归取出一维叶子列表；对一维向量直接返回自身。"""
    if isinstance(v, list) and v and isinstance(v[0], list):
        out = []
        for sub in v:
            out.extend(leaves(sub))
        return out
    return [v]


class Optimizer:
    name = "base"

    def __init__(self, lr=0.1, weight_decay=0.0):
        self.lr = lr
        self.weight_decay = weight_decay
        self.t = 0
        self._state = {}

    def step(self, model):
        self.t += 1
        for item in model.params():
            for p, g in zip(leaves(item["p"]), leaves(item["g"])):
                if self.weight_decay:
                    wd = self.weight_decay
                    for j in range(len(p)):
                        g[j] += wd * p[j]
                self._update(p, g, self._state.setdefault(id(p), {}))

    def _update(self, p, g, st):
        raise NotImplementedError


class SGD(Optimizer):
    name = "sgd"

    def _update(self, p, g, st):
        lr = self.lr
        for j in range(len(p)):
            p[j] -= lr * g[j]


class Momentum(Optimizer):
    """v ← μv − lr·g；p ← p + v。μ=0.9 时在“峡谷”方向上累积速度。"""

    name = "momentum"

    def __init__(self, lr=0.1, mu=0.9, weight_decay=0.0):
        super().__init__(lr, weight_decay)
        self.mu = mu

    def _update(self, p, g, st):
        v = st.setdefault("v", [0.0] * len(p))
        mu, lr = self.mu, self.lr
        for j in range(len(p)):
            v[j] = mu * v[j] - lr * g[j]
            p[j] += v[j]


class RMSProp(Optimizer):
    """按维度累积梯度平方，自适应缩放学习率。"""

    name = "rmsprop"

    def __init__(self, lr=0.01, rho=0.9, eps=1e-8, weight_decay=0.0):
        super().__init__(lr, weight_decay)
        self.rho, self.eps = rho, eps

    def _update(self, p, g, st):
        c = st.setdefault("c", [0.0] * len(p))
        rho, lr, eps = self.rho, self.lr, self.eps
        for j in range(len(p)):
            c[j] = rho * c[j] + (1.0 - rho) * g[j] * g[j]
            p[j] -= lr * g[j] / (math.sqrt(c[j]) + eps)


class Adam(Optimizer):
    """一阶动量 + 二阶动量 + 偏差修正。"""

    name = "adam"

    def __init__(self, lr=0.01, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0):
        super().__init__(lr, weight_decay)
        self.b1, self.b2, self.eps = b1, b2, eps

    def _update(self, p, g, st):
        if "m" not in st:
            st["m"] = [0.0] * len(p)
            st["v"] = [0.0] * len(p)
        m, v = st["m"], st["v"]
        b1, b2, lr, eps = self.b1, self.b2, self.lr, self.eps
        c1 = 1.0 - b1 ** self.t
        c2 = 1.0 - b2 ** self.t
        for j in range(len(p)):
            m[j] = b1 * m[j] + (1.0 - b1) * g[j]
            v[j] = b2 * v[j] + (1.0 - b2) * g[j] * g[j]
            p[j] -= lr * (m[j] / c1) / (math.sqrt(v[j] / c2) + eps)


def build_optimizer(name, lr, weight_decay=0.0):
    name = (name or "sgd").lower()
    if name == "sgd":
        return SGD(lr, weight_decay)
    if name == "momentum":
        return Momentum(lr, weight_decay=weight_decay)
    if name == "rmsprop":
        return RMSProp(lr, weight_decay=weight_decay)
    if name == "adam":
        return Adam(lr, weight_decay=weight_decay)
    raise ValueError("未知优化器: %s" % name)
