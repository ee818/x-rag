# -*- coding: utf-8 -*-
"""遗传算法：优化 A* 启发式评分器的权重向量。

基因型  G = (w1..w6)          —— 对应 6 个状态特征的重要性
表现型  h(x) = 1 - sigmoid(w·x)
适应度  F(G) = 60·成功率 − 1.8·平均扩展节点数 − 4·平均跳数 − 稀疏正则
进化算子：锦标赛选择 + 均匀交叉 + 高斯变异 + 精英保留（实数编码）。
"""

import math
import random
import time

from . import search as S
from .heuristics import LinearHeuristic


class GAConfig:
    def __init__(self, pop_size=24, generations=24, crossover=0.85, mutation=0.25,
                 sigma=0.35, tournament=3, elite=2, gene_low=-4.0, gene_high=4.0,
                 seed=20261124):
        self.pop_size = pop_size
        self.generations = generations
        self.crossover = crossover
        self.mutation = mutation
        self.sigma = sigma
        self.tournament = tournament
        self.elite = elite
        self.gene_low = gene_low
        self.gene_high = gene_high
        self.seed = seed


class GeneticOptimizer:
    def __init__(self, kg, queries, extractor, cfg=None):
        self.kg = kg
        self.queries = list(queries)
        self.extractor = extractor
        self.cfg = cfg or GAConfig()
        self.rnd = random.Random(self.cfg.seed)
        self.cache = {}
        self.history = []
        self.eval_count = 0

    # ---------------- 评估
    def _eval(self, genome):
        key = tuple(round(g, 3) for g in genome)
        if key in self.cache:
            return self.cache[key]
        h = LinearHeuristic(weights=genome, extractor=self.extractor)
        succ, expanded, hops = 0, 0, 0
        for q in self.queries:
            res = S.astar(self.kg, q, heuristic=h)
            if res["success"]:
                succ += 1
                expanded += res["expanded"]
                hops += res["hops"]
            else:
                expanded += 50        # 失败惩罚
                hops += q.max_hops
        n = len(self.queries)
        rate = succ / n
        avg_exp = expanded / n
        avg_hop = hops / n
        # 适应度包含稀疏正则项，避免进化出难以解释的极端权重
        reg = 0.5 * sum(abs(g) for g in genome) / len(genome)
        fit = 60.0 * rate - 1.8 * avg_exp - 4.0 * avg_hop - reg
        detail = {"fitness": round(fit, 4), "success_rate": round(rate, 4),
                  "avg_expanded": round(avg_exp, 2), "avg_hops": round(avg_hop, 2)}
        self.cache[key] = detail
        self.eval_count += 1
        return detail

    # ---------------- 算子
    def _tournament(self, pop):
        best = None
        for _ in range(self.cfg.tournament):
            ind = self.rnd.choice(pop)
            if best is None or ind[1]["fitness"] > best[1]["fitness"]:
                best = ind
        return best[0]

    def _crossover(self, a, b):
        if self.rnd.random() > self.cfg.crossover:
            return list(a), list(b)
        c1, c2 = [], []
        for ga, gb in zip(a, b):
            alpha = self.rnd.uniform(-0.15, 1.15)      # BLX-α
            v1 = ga + alpha * (gb - ga)
            v2 = gb + (1 - alpha) * (ga - gb)
            c1.append(v1)
            c2.append(v2)
        return c1, c2

    def _mutate(self, g):
        return [min(self.cfg.gene_high, max(self.cfg.gene_low,
                x + self.rnd.gauss(0, self.cfg.sigma) if self.rnd.random() < self.cfg.mutation else x))
                for x in g]

    # ---------------- 主循环
    def run(self):
        t0 = time.perf_counter()
        lo, hi = self.cfg.gene_low, self.cfg.gene_high
        pop = []
        for _ in range(self.cfg.pop_size):
            g = [self.rnd.uniform(lo, hi) for _ in range(6)]
            pop.append((g, self._eval(g)))
        for gen in range(self.cfg.generations):
            pop.sort(key=lambda t: -t[1]["fitness"])
            best_g, best_d = pop[0]
            fits = [d["fitness"] for _, d in pop]
            self.history.append({
                "gen": gen,
                "best": round(best_d["fitness"], 4),
                "mean": round(sum(fits) / len(fits), 4),
                "worst": round(min(fits), 4),
                "best_success": best_d["success_rate"],
                "best_expanded": best_d["avg_expanded"],
                "best_hops": best_d["avg_hops"],
                "best_genome": [round(x, 4) for x in best_g],
            })
            new_pop = pop[: self.cfg.elite]
            while len(new_pop) < self.cfg.pop_size:
                p1 = self._tournament(pop)
                p2 = self._tournament(pop)
                c1, c2 = self._crossover(p1, p2)
                for c in (c1, c2):
                    c = self._mutate([min(hi, max(lo, v)) for v in c])
                    if len(new_pop) < self.cfg.pop_size:
                        new_pop.append((c, self._eval(c)))
            pop = new_pop
        pop.sort(key=lambda t: -t[1]["fitness"])
        best_g, best_d = pop[0]
        self.history.append({
            "gen": self.cfg.generations,
            "best": round(best_d["fitness"], 4),
            "mean": round(sum(d["fitness"] for _, d in pop) / len(pop), 4),
            "worst": round(min(d["fitness"] for _, d in pop), 4),
            "best_success": best_d["success_rate"],
            "best_expanded": best_d["avg_expanded"],
            "best_hops": best_d["avg_hops"],
            "best_genome": [round(x, 4) for x in best_g],
        })
        self.elapsed_ms = (time.perf_counter() - t0) * 1000
        return {
            "weights": [round(x, 4) for x in best_g],
            "fitness": best_d["fitness"],
            "detail": best_d,
            "history": self.history,
            "evaluations": self.eval_count,
            "time_ms": round(self.elapsed_ms, 1),
            "cfg": {
                "pop_size": self.cfg.pop_size,
                "generations": self.cfg.generations,
                "crossover": self.cfg.crossover,
                "mutation": self.cfg.mutation,
                "elite": self.cfg.elite,
            },
        }
