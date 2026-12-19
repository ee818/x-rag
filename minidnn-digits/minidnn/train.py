"""训练与评估：mini-batch SGD 循环、验证集早停、指标统计。

方法学约定（写进报告的两条）
1. 训练集切 10% 作验证集，早停与选型只看验证集，测试集只在最后报告一次；
2. 每个实验固定随机种子，只改一个变量，保证对比可归因。
"""

import copy
import math
import random
import time

from .loss import accuracy, softmax_cross_entropy
from .optim import leaves
from .tensor import argmax, softmax


class Trainer:
    def __init__(self, model, opt, batch_size=32, seed=0):
        self.model = model
        self.opt = opt
        self.batch_size = batch_size
        self.rng = random.Random(seed)

    # ------------------------------------------------------------------ #
    def fit(self, X, y, X_val=None, y_val=None, epochs=20,
            patience=None, augment=False, log_every=0, on_epoch=None):
        history = {"epoch": [], "train_loss": [], "train_acc": [],
                   "val_loss": [], "val_acc": [], "grad_norm": [],
                   "epoch_time": []}
        best = {"val_loss": float("inf"), "epoch": 0, "state": None}
        bad = 0
        n = len(X)
        for ep in range(1, epochs + 1):
            t0 = time.time()
            order = list(range(n))
            self.rng.shuffle(order)
            self.model.train(True)
            total_loss, correct = 0.0, 0
            batch_grad_norm = 0.0
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                # 每个 batch 先把参数梯度清零（框架里梯度是累加的）
                self._zero_grad()
                for i in idx:
                    x, t = X[i], y[i]
                    if augment:
                        x = _random_shift(x, self.rng)
                    logits = self.model.forward(x)
                    loss, dlogits = softmax_cross_entropy(logits, t)
                    total_loss += loss
                    correct += int(argmax(logits) == t)
                    self.model.backward(dlogits)
                inv = 1.0 / len(idx)
                self._scale_grad(inv)
                batch_grad_norm += _global_norm(self.model)
                self.opt.step(self.model)
            self.model.train(False)
            tr_loss = total_loss / n
            tr_acc = correct / n
            rec = {"epoch": ep, "train_loss": round(tr_loss, 4),
                   "train_acc": round(tr_acc, 4),
                   "grad_norm": round(batch_grad_norm / math.ceil(n / self.batch_size), 4),
                   "epoch_time": round(time.time() - t0, 3)}
            if X_val is not None:
                vl, va, _ = self.evaluate(X_val, y_val)
                rec["val_loss"], rec["val_acc"] = round(vl, 4), round(va, 4)
                if vl < best["val_loss"] - 1e-6:
                    best.update(val_loss=vl, epoch=ep, state=self._snapshot())
                    bad = 0
                else:
                    bad += 1
            for k, v in rec.items():
                history[k].append(v)
            if log_every and ep % log_every == 0:
                print("  epoch %2d  train_loss=%.3f acc=%.3f  val_acc=%.3f  %.2fs"
                      % (ep, tr_loss, tr_acc, rec.get("val_acc", 0), rec["epoch_time"]))
            if on_epoch:
                on_epoch(history)
            if patience and bad >= patience:
                history["stop_epoch"] = ep
                break
        if best["state"] is not None and patience:
            self._restore(best["state"])
            history["best_epoch"] = best["epoch"]
        return history

    # ------------------------------------------------------------------ #
    def evaluate(self, X, y):
        """返回 (平均交叉熵, 准确率, 每个样本的预测概率列表)。"""
        self.model.train(False)
        total, correct = 0.0, 0
        probs = []
        for i in range(len(X)):
            logits = self.model.forward(X[i])
            loss, _ = softmax_cross_entropy(logits, y[i])
            total += loss
            correct += int(argmax(logits) == y[i])
            probs.append(softmax(logits))
        return total / len(X), correct / len(X), probs

    def predict(self, x):
        self.model.train(False)
        logits = self.model.forward(x)
        p = softmax(logits)
        return argmax(p), p

    # ------------------------------------------------------------------ #
    def _zero_grad(self):
        for item in self.model.params():
            for leaf in leaves(item["g"]):
                for j in range(len(leaf)):
                    leaf[j] = 0.0

    def _scale_grad(self, k):
        for item in self.model.params():
            for leaf in leaves(item["g"]):
                for j in range(len(leaf)):
                    leaf[j] *= k

    def _snapshot(self):
        """深拷贝当前参数，供早停回滚到验证集最优的那一轮。"""
        return [copy.deepcopy(item["p"]) for item in self.model.params()]

    def _restore(self, state):
        for item, val in zip(self.model.params(), state):
            p = item["p"]
            if p and isinstance(p[0], list):
                for i in range(len(val)):
                    p[i] = copy.deepcopy(val[i])
            else:
                p[:] = val


# ---------------------------------------------------------------------- #
# 工具函数
# ---------------------------------------------------------------------- #
def _random_shift(vec, rng):
    from .data import shift
    dy = rng.choice([-1, 0, 0, 0, 1])
    dx = rng.choice([-1, 0, 0, 0, 1])
    if dy == 0 and dx == 0:
        return vec
    return shift(vec, dy, dx)


def _global_norm(model):
    s = 0.0
    for item in model.params():
        for leaf in leaves(item["g"]):
            s += sum(v * v for v in leaf)
    return math.sqrt(s)


def grad_norms_by_layer(model):
    """按层统计参数梯度范数，用于观察梯度消失。"""
    out = []
    for layer in getattr(model, "layers", []):
        name = type(layer).__name__
        s = 0.0
        for item in layer.params():
            for leaf in leaves(item["g"]):
                s += sum(v * v for v in leaf)
        out.append((name, round(math.sqrt(s), 6), layer.n_params()))
    return out


def confusion_matrix(y_true, y_pred, n=10):
    m = [[0] * n for _ in range(n)]
    for t, p in zip(y_true, y_pred):
        m[t][p] += 1
    return m


def macro_f1(cm, n=10):
    f1s = []
    for c in range(n):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(n)) - tp
        fn = sum(cm[c]) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / n
