# -*- coding: utf-8 -*-
"""机器学习模块：逻辑回归、ID3 决策树、评价指标与样本构造。

用途：学习"状态 → 是否位于正确推理路径"的判别函数，作为 A* 的启发式评分器。
样本按查询分组切分（训练查询 / 测试查询），避免同一路径上的状态同时出现在两侧
造成指标虚高。
"""

import math
import random


# ---------------------------------------------------------------- 指标
def confusion(y_true, y_pred):
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def prf(y_true, y_pred):
    c = confusion(y_true, y_pred)
    eps = 1e-9
    p = c["tp"] / (c["tp"] + c["fp"] + eps)
    r = c["tp"] / (c["tp"] + c["fn"] + eps)
    f1 = 2 * p * r / (p + r + eps)
    acc = (c["tp"] + c["tn"]) / max(1, len(y_true))
    return {"precision": round(p, 4), "recall": round(r, 4),
            "f1": round(f1, 4), "accuracy": round(acc, 4), "confusion": c}


def auc(y_true, scores):
    """秩和法计算 AUC（处理并列值）。"""
    pairs = sorted(zip(scores, y_true), key=lambda t: t[0])
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and abs(pairs[j + 1][0] - pairs[i][0]) < 1e-12:
            j += 1
        avg_rank = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j + 1
    return round((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg), 4)


# ---------------------------------------------------------------- 逻辑回归
class LogisticRegression:
    """带 L2 与类别加权的批量梯度下降逻辑回归。"""

    def __init__(self, lr=0.6, epochs=800, l2=1e-3):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.w = []
        self.b = 0.0
        self.loss_curve = []

    def fit(self, X, y):
        n, d = len(X), len(X[0])
        self.w = [0.0] * d
        self.b = 0.0
        n_pos = max(1, sum(y))
        n_neg = max(1, n - n_pos)
        # 类别加权：把两类样本的权重均值都拉到 1，避免梯度被样本量稀释
        w_pos = n / (2.0 * n_pos)
        w_neg = n / (2.0 * n_neg)
        sw = [w_pos if t == 1 else w_neg for t in y]
        self.loss_curve = []
        for _ in range(self.epochs):
            gw = [0.0] * d
            gb = 0.0
            loss = 0.0
            for xi, yi, wi in zip(X, y, sw):
                z = self.b + sum(w * v for w, v in zip(self.w, xi))
                p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
                err = (p - yi) * wi
                for k in range(d):
                    gw[k] += err * xi[k]
                gb += err
                eps = 1e-9
                loss -= wi * (yi * math.log(p + eps) + (1 - yi) * math.log(1 - p + eps))
            self.w = [w - self.lr * (g / n + self.l2 * w) for w, g in zip(self.w, gw)]
            self.b -= self.lr * gb / n
            self.loss_curve.append(round(loss / n, 4))
        return self

    def predict_proba(self, X):
        out = []
        for xi in X:
            z = self.b + sum(w * v for w, v in zip(self.w, xi))
            out.append(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z)))))
        return out

    def predict(self, X, thr=0.5):
        return [1 if p >= thr else 0 for p in self.predict_proba(X)]


# ---------------------------------------------------------------- 决策树
class _Node:
    __slots__ = ("feat", "thr", "left", "right", "value", "n")

    def __init__(self):
        self.feat = None
        self.thr = None
        self.left = None
        self.right = None
        self.value = 0.5
        self.n = 0


def _entropy(y):
    if not y:
        return 0.0
    p = sum(y) / len(y)
    if p <= 0 or p >= 1:
        return 0.0
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


class DecisionTree:
    """ID3（信息增益）二叉切分决策树，连续特征按中点阈值切分。"""

    def __init__(self, max_depth=4, min_leaf=5, n_thresholds=6):
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.n_thresholds = n_thresholds
        self.root = None
        self.importance = []

    def fit(self, X, y):
        self.importance = [0.0] * len(X[0])
        self.root = self._build(X, y, 0)
        total = sum(self.importance) or 1.0
        self.importance = [round(v / total, 4) for v in self.importance]
        return self

    def _build(self, X, y, depth):
        node = _Node()
        node.n = len(y)
        node.value = (sum(y) + 1.0) / (len(y) + 2.0)
        if depth >= self.max_depth or len(y) < 2 * self.min_leaf or len(set(y)) == 1:
            return node
        base = _entropy(y)
        best = (0.0, None, None, None, None)
        d = len(X[0])
        for f in range(d):
            vals = sorted({xi[f] for xi in X})
            if len(vals) < 2:
                continue
            if len(vals) > self.n_thresholds + 1:
                step = (len(vals) - 1) / float(self.n_thresholds)
                cands = [vals[int(round(i * step))] for i in range(1, self.n_thresholds + 1)]
            else:
                cands = vals[1:]
            for t in cands:
                li = [i for i, xi in enumerate(X) if xi[f] <= t]
                ri = [i for i, xi in enumerate(X) if xi[f] > t]
                if len(li) < self.min_leaf or len(ri) < self.min_leaf:
                    continue
                yl = [y[i] for i in li]
                yr = [y[i] for i in ri]
                w = (len(yl) * _entropy(yl) + len(yr) * _entropy(yr)) / len(y)
                gain = base - w
                if gain > best[0] + 1e-12:
                    best = (gain, f, t, li, ri)
        if best[1] is None:
            return node
        gain, f, t, li, ri = best
        self.importance[f] += gain * len(y)
        node.feat, node.thr = f, t
        node.left = self._build([X[i] for i in li], [y[i] for i in li], depth + 1)
        node.right = self._build([X[i] for i in ri], [y[i] for i in ri], depth + 1)
        return node

    def _leaf(self, x, node):
        while node.feat is not None:
            node = node.left if x[node.feat] <= node.thr else node.right
        return node

    def predict_proba(self, X):
        return [self._leaf(x, self.root).value for x in X]

    def predict(self, X, thr=0.5):
        return [1 if p >= thr else 0 for p in self.predict_proba(X)]

    def depth(self):
        def walk(n):
            if n is None or n.feat is None:
                return 0
            return 1 + max(walk(n.left), walk(n.right))
        return walk(self.root)

    def rules(self, names, max_rules=8):
        out = []

        def walk(n, conds):
            if len(out) >= max_rules:
                return
            if n.feat is None:
                out.append((" AND ".join(conds) if conds else "全部样本", round(n.value, 3), n.n))
                return
            walk(n.left, conds + ["%s≤%.2f" % (names[n.feat], n.thr)])
            walk(n.right, conds + ["%s>%.2f" % (names[n.feat], n.thr)])

        walk(self.root, [])
        return out


# ---------------------------------------------------------------- 样本构造
def gold_paths(kg, query, limit=200):
    """枚举满足查询约束的答案路径（用于打标签与评测）。

    说明：本函数只在"尚未到达答案"时继续延伸，因此收集到的是各个答案的
    最短路径；gold_answers 再按最短跳数过滤，得到"最优答案集"。
    """
    out = []

    def dfs(node, path, rel, depth):
        if len(out) >= limit:
            return
        if query.is_goal(kg, node, rel, depth):
            out.append(list(path))
            return                      # 到达答案即停止延伸，保证路径最短
        if depth >= query.max_hops:
            return
        for r, nxt in kg.out_edges(node):
            if any(nxt == p[0] for p in path):
                continue
            path.append((nxt, r))
            dfs(nxt, path, r, depth + 1)
            path.pop()

    dfs(query.head, [(query.head, None)], None, 0)
    return out


def shortest_paths(kg, query):
    paths = gold_paths(kg, query)
    if not paths:
        return []
    best = min(len(p) for p in paths)
    return [p for p in paths if len(p) == best]


def gold_answers(kg, query):
    """最优答案集：仅取最短跳数路径的终点集合。"""
    return {p[-1][0] for p in shortest_paths(kg, query)}


def collect_states(kg, query, max_states=200):
    """遍历查询的可达状态空间，返回去重后的状态列表。"""
    seen = set()
    states = []
    frontier = [(query.head, None, 0)]
    while frontier:
        node, rel, depth = frontier.pop(0)
        key = (node, depth)
        if key in seen:
            continue
        seen.add(key)
        states.append((node, rel, depth))
        if len(states) >= max_states or depth >= query.max_hops:
            continue
        for r, nxt in kg.out_edges(node):
            if (nxt, depth + 1) not in seen:
                frontier.append((nxt, r, depth + 1))
    return states


def build_dataset(kg, queries):
    """返回 records。元素为 (query, node, rel, depth, prev_rel, label)。

    正样本 = 位于任一最短答案路径上的状态；其余可达状态为负样本。
    """
    records = []
    for q in queries:
        pos = set()
        for p in shortest_paths(kg, q):
            for d, (node, rel) in enumerate(p):
                if d == 0:
                    continue
                pos.add((node, d))
        for node, rel, depth in collect_states(kg, q):
            if depth == 0:
                continue
            label = 1 if (node, depth) in pos else 0
            records.append((q, node, rel, depth, None, label))
    return records


def split_queries(queries, train_ratio=0.6, seed=20261124):
    qs = list(queries)
    rnd = random.Random(seed)
    rnd.shuffle(qs)
    k = max(1, int(len(qs) * train_ratio))
    return qs[:k], qs[k:]
