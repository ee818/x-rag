# -*- coding: utf-8 -*-
"""启发式函数：特征抽取 + 线性评分模型。

设计要点
--------
A* 的 f = g + h，本系统把"启发值"定义为**当前状态通往目标答案的失败概率**：
    s(x) = sigmoid(w·x)   （x 为状态特征，w 由机器学习或遗传算法得到）
    h(x) = 1 - s(x) ∈ [0,1]
因为每跳代价为 1、非目标状态的真实剩余代价 ≥ 1，所以 h ≤ 1 满足可采纳性，
A*(w=1) 仍能保证跳出最少跳数的路径；w>1 的加权 A* 用最优性换扩展量。
"""

import math

FEATURE_NAMES = [
    "类型匹配",      # 当前实体类型是否等于目标类型
    "末跳关系匹配",  # 入边关系是否属于查询允许的末跳关系
    "类型先验",      # 训练集中该类型出现在正确路径上的比例
    "关系先验",      # 训练集中该入边关系出现在正确路径上的比例
    "节点度归一",    # 出度归一化，衡量信息量
    "已用跳数比",    # depth / max_hops
]

DEFAULT_WEIGHTS = [2.6, 1.8, 1.2, 1.0, -0.6, -0.9]


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


class FeatureExtractor:
    """先验统计 + 特征拼装。fit 只看训练查询，避免测试集泄漏。"""

    def __init__(self):
        self.type_prior = {}
        self.rel_prior = {}
        self.max_deg = 1
        self.global_prior = 0.5

    def fit(self, kg, records):
        """records: [(query, node, rel, depth, prev_rel, label)]"""
        pos_t, all_t = {}, {}
        pos_r, all_r = {}, {}
        pos, total = 0, 0
        for query, node, rel, depth, prev_rel, label in records:
            et = kg.etype(node)
            all_t[et] = all_t.get(et, 0) + 1
            all_r[rel] = all_r.get(rel, 0) + 1
            total += 1
            pos += label
            if label:
                pos_t[et] = pos_t.get(et, 0) + 1
                pos_r[rel] = pos_r.get(rel, 0) + 1
        for et, c in all_t.items():
            self.type_prior[et] = round(pos_t.get(et, 0) / c, 4)
        for r, c in all_r.items():
            self.rel_prior[r] = round(pos_r.get(r, 0) / c, 4)
        self.max_deg = max(1, kg.max_degree)
        self.global_prior = pos / max(1, total)
        return self

    def features(self, kg, query, node, rel, depth, prev_rel=None):
        type_match = 1.0 if kg.etype(node) == query.target_type else 0.0
        if query.allow_last:
            rel_match = 1.0 if rel in query.allow_last else 0.0
        else:
            rel_match = 1.0 if rel is not None else 0.0
        tp = self.type_prior.get(kg.etype(node), self.global_prior)
        rp = self.rel_prior.get(rel, self.global_prior) if rel else self.global_prior
        deg = math.log1p(kg.degree(node)) / math.log1p(self.max_deg * 2)
        hop = min(1.0, depth / float(query.max_hops))
        return [type_match, rel_match, tp, rp, deg, hop]

    def to_dict(self):
        return {
            "type_prior": self.type_prior,
            "rel_prior": self.rel_prior,
            "global_prior": round(self.global_prior, 4),
        }


class LinearHeuristic:
    """线性启发式：s = sigmoid(w·x)。

    mode="prob"：h = 1 - s ∈[0,1]，可采纳，保证 A* 最优但剪枝弱；
    mode="dist"：h = (1 - s)·剩余允许跳数，把"失败概率"折算成"预计还要走几跳"，
                 剪枝强但不再满足可采纳性（用于加权 A* / 与最优性做权衡）。
    """

    kind = "linear"

    def __init__(self, weights=None, extractor=None, name="学习型启发式", mode="dist"):
        self.weights = list(weights or DEFAULT_WEIGHTS)
        self.extractor = extractor or FeatureExtractor()
        self.name = name
        self.mode = mode
        self.calls = 0

    def score(self, kg, query, node, rel, depth, prev=None):
        x = self.extractor.features(kg, query, node, rel, depth, prev)
        z = sum(w * v for w, v in zip(self.weights, x))
        fail = 1.0 - sigmoid(z)          # 失败概率
        self.calls += 1
        if self.mode == "prob":
            return max(0.0, min(1.0, fail))
        room = max(0, query.max_hops - depth)
        return max(0.0, min(float(room), fail * room))

    def to_dict(self):
        return {
            "kind": self.kind,
            "name": self.name,
            "mode": self.mode,
            "weights": [round(w, 4) for w in self.weights],
            "features": FEATURE_NAMES,
        }


class TypeHeuristic:
    """手工启发：类型匹配即视为接近目标。用作可解释基线。"""

    kind = "type"
    name = "类型匹配启发（手工）"

    def score(self, kg, query, node, rel, depth, prev=None):
        if kg.etype(node) == query.target_type and (not query.allow_last or rel in query.allow_last):
            return 0.0
        return 1.0

    def to_dict(self):
        return {"kind": self.kind, "name": self.name, "weights": []}


class ZeroHeuristic:
    kind = "zero"
    name = "无信息启发（退化为 UCS）"

    def score(self, kg, query, node, rel, depth, prev=None):
        return 0.0

    def to_dict(self):
        return {"kind": self.kind, "name": self.name, "weights": []}
