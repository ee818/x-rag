# -*- coding: utf-8 -*-
"""自动化测试：图谱完整性、搜索最优性、启发式可采纳性、遗传算法、机器学习与智能体。

运行：python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kg_reasoner.kg import build_kg, build_queries, Query, ENTITIES, TRIPLES
from kg_reasoner import search as S
from kg_reasoner import mcts as M
from kg_reasoner import ml
from kg_reasoner.heuristics import (FeatureExtractor, LinearHeuristic, TypeHeuristic,
                                    FEATURE_NAMES)
from kg_reasoner.ga import GeneticOptimizer, GAConfig
from kg_reasoner.agent import Agent

KG = build_kg()
QUERIES = build_queries()
TRAIN, TEST = ml.split_queries(QUERIES, 0.6, seed=20261124)
REC = ml.build_dataset(KG, TRAIN)
EXT = FeatureExtractor().fit(KG, REC)
LR = ml.LogisticRegression(lr=0.8, epochs=500, l2=2e-3).fit(
    [EXT.features(KG, q, n, r, d, p) for q, n, r, d, p, _ in REC],
    [y for *_, y in REC])
H_DIST = LinearHeuristic(weights=LR.w, extractor=EXT, mode="dist")
H_ADM = LinearHeuristic(weights=LR.w, extractor=EXT, mode="prob")


class TestGraph(unittest.TestCase):
    def test_entity_and_triple_integrity(self):
        self.assertGreaterEqual(len(ENTITIES), 80)
        for h, r, t in TRIPLES:
            self.assertIn(h, ENTITIES)
            self.assertIn(t, ENTITIES)
        self.assertEqual(len(TRIPLES), len(set(TRIPLES)), "存在重复三元组")

    def test_inverse_edges(self):
        triples = set(KG.triples)
        self.assertIn(("part_battery", "partOf", "dev_terminal"), triples)
        self.assertIn(("cause_dust", "causes", "sym_hot"), triples)
        # 噪声关系不生成逆向边
        self.assertNotIn(("doc_sop", "hasDocInv", "sym_hot"), triples)
        self.assertEqual(KG.derived_triples.__len__() + KG.base_triples.__len__(),
                         len(KG.triples))

    def test_noise_entities_are_dead_ends(self):
        for eid, (name, etype, _) in ENTITIES.items():
            if etype in ("文档", "工单", "厂商"):
                self.assertEqual(KG.out_edges(eid), [], "%s 不应有出边" % name)


class TestQueries(unittest.TestCase):
    def test_every_query_has_answer(self):
        for q in QUERIES:
            gold = ml.gold_answers(KG, q)
            self.assertTrue(gold, "%s 没有答案" % q.qid)
            res = S.bfs(KG, q)
            self.assertTrue(res["success"], "%s BFS 未找到路径" % q.qid)
            self.assertLessEqual(res["hops"], q.max_hops)
            self.assertIn(res["nodes"][-1], gold)

    def test_paths_are_legitimate_edges(self):
        triples = set(KG.triples)
        for q in QUERIES:
            res = S.bfs(KG, q)
            nodes, rels = res["nodes"], res["rels"]
            self.assertEqual(len(nodes) - 1, len(rels))
            for i, rel in enumerate(rels):
                self.assertIn((nodes[i], rel, nodes[i + 1]), triples)
            self.assertEqual(len(set(nodes)), len(nodes), "路径出现环")


class TestSearch(unittest.TestCase):
    def test_optimality_of_complete_algorithms(self):
        for q in QUERIES:
            best = S.optimal_hops(KG, q)
            for algo in ("bfs", "ucs"):
                r = S.run(KG, q, algo=algo)
                self.assertEqual(r["hops"], best, "%s/%s 非最优" % (algo, q.qid))
            r = S.astar(KG, q, heuristic=H_ADM)
            self.assertEqual(r["hops"], best, "可采纳 A* 应保证最优：%s" % q.qid)

    def test_astar_expands_less_than_bfs(self):
        tot_bfs = tot_astar = 0
        for q in QUERIES:
            tot_bfs += S.bfs(KG, q)["expanded"]
            tot_astar += S.astar(KG, q, heuristic=H_DIST)["expanded"]
        self.assertLess(tot_astar, tot_bfs * 0.75,
                        "距离型启发式应显著减少扩展节点（A*=%d, BFS=%d）" % (tot_astar, tot_bfs))

    def test_dfs_not_always_optimal(self):
        rates = [S.dfs(KG, q)["hops"] == S.optimal_hops(KG, q) for q in QUERIES]
        self.assertLess(sum(rates), len(rates), "DFS 不应总是最优")

    def test_mcts_finds_answer(self):
        q = QUERIES[0]
        r = M.run(KG, q, heuristic=H_DIST, iterations=300, c=1.0)
        self.assertTrue(r["success"])
        self.assertLessEqual(r["hops"], q.max_hops)
        self.assertIn(r["nodes"][-1], ml.gold_answers(KG, q))

    def test_heuristic_admissible(self):
        """可采纳启发值不得超过真实剩余代价。"""
        for q in QUERIES[:8]:
            for node in [p[-1][0] for p in ml.shortest_paths(KG, q)][:3]:
                # 用 BFS 计算从 node 出发到答案的真实最少剩余跳数
                sub = Query("sub", "", node, q.target_type, q.allow_last, q.max_hops)
                real = S.bfs(KG, sub)["hops"]
                if real is None:
                    continue
                h = H_ADM.score(KG, q, node, None, 1)
                self.assertLessEqual(round(h, 6), real + 1e-9)


class TestML(unittest.TestCase):
    def test_dataset_balance(self):
        pos = sum(1 for *_, y in REC if y == 1)
        self.assertGreater(pos, 10)
        self.assertLess(pos / len(REC), 0.3)

    def test_models_learn(self):
        Xte = [EXT.features(KG, q, n, r, d, p) for q, n, r, d, p, _ in ml.build_dataset(KG, TEST)]
        yte = [y for *_, y in ml.build_dataset(KG, TEST)]
        self.assertEqual(len(Xte), len(yte))
        dt = ml.DecisionTree(max_depth=4, min_leaf=6).fit(
            [EXT.features(KG, q, n, r, d, p) for q, n, r, d, p, _ in REC],
            [y for *_, y in REC])
        acc = sum(1 for a, b in zip(yte, dt.predict(Xte)) if a == b) / len(yte)
        self.assertGreater(acc, 0.85, "决策树测试集准确率过低：%.3f" % acc)
        self.assertGreater(ml.auc(yte, LR.predict_proba(Xte)), 0.85, "逻辑回归 AUC 过低")

    def test_probability_range(self):
        for p in LR.predict_proba([EXT.features(KG, QUERIES[0], "sym_hot", "causedBy", 1)]):
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)

    def test_metrics(self):
        m = ml.prf([1, 0, 1, 1], [1, 0, 0, 1])
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"], 2 / 3, places=4)
        self.assertEqual(ml.auc([1, 0], [0.9, 0.1]), 1.0)


class TestGA(unittest.TestCase):
    def test_ga_improves_fitness(self):
        cfg = GAConfig(pop_size=10, generations=6, seed=7)
        opt = GeneticOptimizer(KG, TRAIN, EXT, cfg)
        res = opt.run()
        hist = res["history"]
        self.assertGreaterEqual(len(hist), 7)
        self.assertGreaterEqual(hist[-1]["best"], hist[0]["best"])
        base = opt._eval([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])["fitness"]
        self.assertGreater(res["fitness"], base, "GA 结果应优于零权重基线")
        # 权重变异应保持在边界内
        for w in res["weights"]:
            self.assertLessEqual(abs(w), 4.0 + 1e-9)


class TestAgent(unittest.TestCase):
    def setUp(self):
        self.agent = Agent(KG, heuristic=H_DIST, strategy="astar")

    def test_parse_entity_and_intent(self):
        p = self.agent.parse("智能巡检终端出现设备高温，可能是什么原因？")
        self.assertEqual(p["head"], "dev_terminal")
        self.assertEqual(p["target_type"], "原因")
        self.assertEqual(p["pivot"], "sym_hot")

    def test_answer_with_pivot_passes_through_symptom(self):
        r = self.agent.answer("智能巡检终端出现设备高温，可能是什么原因？", "astar")
        self.assertTrue(r["ok"])
        self.assertIn("sym_hot", r["result"]["nodes"], "路径应经过问句点明的症状")
        self.assertTrue(r["verify"]["ok"])
        self.assertTrue(r["hit"])

    def test_reflection_on_small_budget(self):
        r = self.agent.answer("机房A 的服务器出现过热告警，应该由谁处理？", "dfs", max_hops=3)
        self.assertTrue(r["ok"], "放宽预算后应找到答案")
        self.assertGreaterEqual(len(r["reflections"]), 1)
        self.assertEqual(r["result"]["hops"], 5)

    def test_graceful_failure(self):
        r = self.agent.answer("风扇维护手册需要哪些备件？", "astar")
        self.assertFalse(r["ok"])
        self.assertIn("未找到", r["explanation"])
        self.assertFalse(r["hit"])

    def test_strategies_agree_on_answer(self):
        text = "电池鼓包需要准备哪些备件？"
        answers = set()
        for st in ("astar", "bfs", "mcts"):
            r = self.agent.answer(text, st)
            self.assertTrue(r["ok"], st)
            answers.add(r["result"]["answer_id"])
        self.assertEqual(len(answers), 1, "不同策略应给出一致答案：%s" % answers)


if __name__ == "__main__":
    unittest.main(verbosity=2)
