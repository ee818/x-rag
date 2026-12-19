"""梯度检验：用中心差分核对解析梯度。

做法
----
对参数 w 的某个分量，取 (L(w+ε) − L(w−ε)) / (2ε) 作为数值梯度，
与反向传播算出的解析梯度比较，相对误差

    rel = |g_ana − g_num| / max(1e-8, |g_ana| + |g_num|)

经验判据：rel < 1e-6 说明反向传播实现正确；> 1e-3 基本可以断定写错了。
这是第八章“BP 到底推对没有”最硬的证据，比看 loss 曲线可靠得多。
"""

from .loss import softmax_cross_entropy


def _leaves(p, g):
    """递归收集参数/梯度中可变的叶子列表。"""
    out = []
    if isinstance(p, list) and p and isinstance(p[0], list):
        for i in range(len(p)):
            out.extend(_leaves(p[i], g[i]))
    else:
        out.append((p, g))
    return out


def _loss(model, x, t):
    return softmax_cross_entropy(model.forward(x), t)[0]


def check_model(model, x, t, eps=1e-4):
    """返回 (整体最大相对误差, 逐层结果列表)。"""
    model.train(False)                       # 关掉 Dropout，保证数值可复现
    logits = model.forward(x)
    _, dlogits = softmax_cross_entropy(logits, t)
    model.backward(dlogits)

    rows, worst = [], 0.0
    for layer in getattr(model, "layers", []):
        name = type(layer).__name__
        max_rel, n_checked, max_abs = 0.0, 0, 0.0
        for item in layer.params():
            for p_leaf, g_leaf in _leaves(item["p"], item["g"]):
                for j in range(len(p_leaf)):
                    old = p_leaf[j]
                    p_leaf[j] = old + eps
                    lp = _loss(model, x, t)
                    p_leaf[j] = old - eps
                    lm = _loss(model, x, t)
                    p_leaf[j] = old
                    num = (lp - lm) / (2 * eps)
                    ana = g_leaf[j]
                    rel = abs(ana - num) / max(1e-8, abs(ana) + abs(num))
                    max_rel = max(max_rel, rel)
                    max_abs = max(max_abs, abs(ana - num))
                    n_checked += 1
        if n_checked:
            rows.append({"layer": name, "checked": n_checked,
                         "max_rel_err": round(max_rel, 10),
                         "max_abs_err": round(max_abs, 10)})
            worst = max(worst, max_rel)
    return worst, rows


def summary(model, x, t, eps=1e-4):
    worst, rows = check_model(model, x, t, eps)
    return {"eps": eps, "max_rel_err": round(worst, 10), "layers": rows}
