# -*- coding: utf-8 -*-
"""蒙特卡洛树搜索（MCTS / UCT）用于多跳推理路径探索。

与 A* 的差别：A* 一次性地按 f 值向最有希望的方向收敛；MCTS 通过大量
"选择—扩展—模拟—回传"迭代在探索与利用之间折中，天然支持返回多条候选路径，
适合大模型智能体在候选路径上做二次重排与证据校验。
"""

import math
import random
import time

from . import search as S


class _Node:
    __slots__ = ("path", "depth", "parent", "in_rel", "children", "untried", "N", "Q", "is_goal")

    def __init__(self, path, depth, parent, in_rel):
        self.path = path
        self.depth = depth
        self.parent = parent
        self.in_rel = in_rel
        self.children = {}
        self.untried = []
        self.N = 0
        self.Q = 0.0
        self.is_goal = False


class MCTS:
    def __init__(self, kg, query, heuristic=None, iterations=240, c=1.2, seed=7,
                 rollout_depth_bonus=0.15):
        self.kg = kg
        self.q = query
        self.h = heuristic
        self.iterations = iterations
        self.c = c
        self.rnd = random.Random(seed)
        self.bonus = rollout_depth_bonus
        self.nodes = 0
        self.goals = []          # [(reward, path)]

    # ---------------- 工具
    def _expand_edges(self, node):
        if node.depth >= self.q.max_hops:
            return []
        out = []
        for rel, nxt in self.kg.out_edges(node.path[-1][0]):
            if any(nxt == p[0] for p in node.path):
                continue
            out.append((rel, nxt))
        return out

    def _uct(self, child, parent_visits):
        if child.N == 0:
            return float("inf")
        exploit = child.Q / child.N
        explore = self.c * math.sqrt(math.log(parent_visits + 1) / child.N)
        return exploit + explore

    def _select(self, node):
        while node.untried == [] and node.children:
            best = None
            best_v = -1e18
            for ch in node.children.values():
                v = self._uct(ch, node.N)
                if v > best_v:
                    best_v, best = v, ch
            node = best
            if node.is_goal:
                break
        return node

    def _rollout(self, node):
        """启发式偏置的随机游走，返回 (reward, 是否到达目标, 终点)。"""
        path = list(node.path)
        cur = path[-1][0]
        depth = node.depth
        rel = node.in_rel
        while depth < self.q.max_hops:
            seen = {pp[0] for pp in path}
            edges = [(r, n) for r, n in self.kg.out_edges(cur) if n not in seen]
            if not edges:
                break
            # 按启发值做加权随机（值越小越可能被选中）
            scores = []
            for r, n in edges:
                hv = (self.h.score(self.kg, self.q, n, r, depth + 1, cur)
                      if self.h else 1.0)
                scores.append(max(1e-6, 1.0 / (1.0 + hv)))
            total = sum(scores)
            pick = self.rnd.random() * total
            acc = 0.0
            chosen = edges[-1]
            for (r, n), s in zip(edges, scores):
                acc += s
                if acc >= pick:
                    chosen = (r, n)
                    break
            rel, nxt = chosen
            path.append((nxt, rel))
            cur, depth = nxt, depth + 1
            if self.q.is_goal(self.kg, cur, rel, depth):
                return 1.0 - 0.05 * depth, True, path
        return 0.0, False, path

    def _backprop(self, node, reward):
        while node is not None:
            node.N += 1
            node.Q += reward
            node = node.parent

    # ---------------- 主循环
    def run(self):
        t0 = time.perf_counter()
        root = _Node([(self.q.head, None)], 0, None, None)
        root.untried = self._expand_edges(root)
        self.nodes = 1
        for _ in range(self.iterations):
            node = self._select(root)
            if node.is_goal:
                # 已到答案：直接回传正奖励，不必再做随机模拟
                reward = 1.0 - 0.05 * node.depth
                self.goals.append((reward, [p for p in node.path]))
                self._backprop(node, reward)
                continue
            if node.untried and node.depth < self.q.max_hops:
                rel, nxt = node.untried.pop(self.rnd.randrange(len(node.untried)))
                child = _Node(node.path + [(nxt, rel)], node.depth + 1, node, rel)
                child.is_goal = self.q.is_goal(self.kg, nxt, rel, node.depth + 1)
                child.untried = [] if child.is_goal else self._expand_edges(child)
                node.children[nxt] = child
                self.nodes += 1
                node = child
                if child.is_goal:
                    reward = 1.0 - 0.05 * child.depth
                    self.goals.append((reward, list(child.path)))
                    self._backprop(child, reward)
                    continue
            reward, ok, path = self._rollout(node)
            if ok:
                self.goals.append((reward, path))
            self._backprop(node, reward)
        # 从找到的目标节点里挑价值最高、跳数最短的一条
        best = None
        best_key = None
        for reward, path in self.goals:
            key = (round(reward, 3), -len(path))
            if best_key is None or key > best_key:
                best_key, best = key, path
        elapsed = (time.perf_counter() - t0) * 1000
        if best is None:
            return S._mk_result("mcts", self.q, self.kg, False, [], self.nodes, elapsed,
                                {"iterations": self.iterations, "c": self.c,
                                 "goal_hits": len(self.goals)})
        res = S._mk_result("mcts", self.q, self.kg, True, best, self.nodes, elapsed,
                           {"iterations": self.iterations, "c": self.c,
                            "goal_hits": len(self.goals)})
        res["algo_name"] = "蒙特卡洛树搜索 MCTS"
        return res


def run(kg, query, heuristic=None, iterations=240, c=1.2, seed=7):
    return MCTS(kg, query, heuristic=heuristic, iterations=iterations, c=c, seed=seed).run()
