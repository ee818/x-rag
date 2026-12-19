"""损失函数：softmax + 交叉熵的融合实现。

为什么要融合？
- 分开写 softmax 再 log，会出现 log(0) 与上溢；
- 融合后 loss = -log p_true，对 logits 的梯度恒为 p - onehot，
  形式极简、数值稳定，且正好解释第八章“交叉熵 + softmax 求导漂亮”这一点。
"""

import math


def softmax_cross_entropy(logits, target, eps=1e-12):
    """返回 (loss, dlogits)。

    logits: 长度 C 的实数向量；target: 正确类别下标。
    """
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    probs = [v / s for v in exps]
    loss = -math.log(max(probs[target], eps))
    grad = list(probs)
    grad[target] -= 1.0
    return loss, grad


def accuracy(logits, target):
    best, idx = logits[0], 0
    for i in range(1, len(logits)):
        if logits[i] > best:
            best, idx = logits[i], i
    return 1.0 if idx == target else 0.0
