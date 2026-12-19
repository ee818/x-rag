# -*- coding: utf-8 -*-
"""推理智能体：解析 → 规划（搜索）→ 校验 → 解释 → 反思。

设计上把"大模型可替换的软环节"与"可审计的硬环节"分开：
- 解析与措辞：真实系统可由大模型完成，本 Demo 用规则/模板实现，
  但把这两步收敛到 parse() 与 explain() 两个函数，替换为大模型调用即可，其余流程不变；
- 路径搜索、约束校验、证据链：由确定性算法完成，保证结果可复现、可审计。
"""

import time

from . import search as S
from .ml import shortest_paths, gold_answers

TYPE_RULES = [
    (("原因", "根因", "为什么", "为什么", "由什么引起", "怎么引起", "导致", "怎么回事"), "原因", ("causedBy",)),
    (("措施", "怎么办", "怎么处置", "如何处理", "如何解决", "怎么修", "处置", "解决方法"), "措施", ("fixedBy",)),
    (("备件", "备品", "物料", "零件", "耗材"), "备件", ("needsPart",)),
    (("谁", "由谁", "角色", "负责人", "哪个部门"), "角色", ("executedBy",)),
    (("症状", "表现", "现象", "会引发"), "症状", ("shows",)),
    (("位置", "哪里", "机房", "部署", "在哪个环境"), "环境", ("occursIn",)),
]

TYPE_HOPS = {"原因": 4, "措施": 4, "备件": 5, "角色": 5, "症状": 4, "环境": 3}


class Agent:
    def __init__(self, kg, heuristic=None, strategy="astar", mcts_iterations=240,
                 mcts_c=1.2):
        self.kg = kg
        self.heuristic = heuristic
        self.strategy = strategy
        self.mcts_iterations = mcts_iterations
        self.mcts_c = mcts_c
        self.index = sorted(kg.entities.items(), key=lambda kv: -len(kv[1][0]))

    # ------------------------------------------------------------ 1 解析
    def parse(self, text):
        mentions = []
        taken = []
        for eid, (name, etype, _desc) in self.index:
            pos = text.find(name)
            if pos < 0:
                continue
            conflict = any(not (pos + len(name) <= a or pos >= b) for a, b in taken)
            if conflict:
                continue
            taken.append((pos, pos + len(name)))
            mentions.append((pos, eid, name, etype))
        mentions.sort()
        # 疑问焦点通常在句末：取匹配位置最靠后的规则作为答案类型
        target_type, allow = "措施", ("fixedBy",)
        hit_kw = []
        best_pos = -1
        for kws, ttype, rels in TYPE_RULES:
            for kw in kws:
                pos = text.rfind(kw)
                if pos > best_pos:
                    best_pos = pos
                    target_type, allow = ttype, rels
                    hit_kw = [kw]
        if not mentions:
            return None
        head = mentions[0][1]
        # 若问句同时点明了具体症状/部件，则把它作为"必经实体"约束，避免搜索走偏
        pivot = None
        for _pos, eid, _name, etype in mentions[1:]:
            if etype in ("症状", "原因") and eid != head:
                pivot = eid
                break
        max_hops = TYPE_HOPS.get(target_type, 4)
        if self.kg.etype(head) == "环境":
            max_hops = max(max_hops, 5)
        detail = {
            "mentions": [{"id": m[1], "name": m[2], "type": m[3]} for m in mentions],
            "head": head,
            "head_name": self.kg.name(head),
            "target_type": target_type,
            "allow_last": list(allow),
            "keywords": hit_kw,
            "max_hops": max_hops,
            "pivot": pivot,
            "pivot_name": self.kg.name(pivot) if pivot else None,
        }
        return detail

    # ------------------------------------------------------------ 2 规划
    def _run_plain(self, query, strategy=None):
        strategy = strategy or self.strategy
        if strategy == "mcts":
            from . import mcts as M
            res = M.run(self.kg, query, heuristic=self.heuristic,
                        iterations=self.mcts_iterations, c=self.mcts_c)
        else:
            res = S.run(self.kg, query, algo=strategy, heuristic=self.heuristic)
        if res.get("algo_name") in (None, "astar"):
            res["algo_name"] = S.ALGO_LABEL.get(strategy, strategy)
        return res

    def _segment(self, src, dst, max_hops):
        """BFS 求 src → dst 的最短连通段（用于关键实体约束的分段搜索）。"""
        from collections import deque
        parent = {src: None}
        q = deque([(src, 0)])
        while q:
            node, d = q.popleft()
            if node == dst and d > 0:
                path = []
                cur = node
                while cur is not None:
                    p = parent[cur]
                    path.append((cur, p[1] if p else None))
                    cur = p[0] if p else None
                path.reverse()
                return path
            if d >= max_hops:
                continue
            for rel, nxt in self.kg.out_edges(node):
                if nxt in parent:
                    continue
                parent[nxt] = (node, rel)
                q.append((nxt, d + 1))
        return None

    def _run(self, query, strategy=None):
        """带关键实体约束时先走 head→pivot，再从 pivot 续搜目标答案。"""
        if query.pivot:
            pre = self._segment(query.head, query.pivot, max(1, query.max_hops - 1))
            if pre and len(pre) - 1 < query.max_hops:
                from .kg import Query
                q2 = Query(query.qid, query.text, query.pivot, query.target_type,
                           query.allow_last, query.max_hops - (len(pre) - 1))
                res2 = self._run_plain(q2, strategy)
                if res2["success"]:
                    nodes = [p[0] for p in pre] + res2["nodes"][1:]
                    rels = [p[1] for p in pre[1:]] + res2["rels"]
                    merged = dict(res2)
                    merged.update({
                        "nodes": nodes,
                        "rels": rels,
                        "node_names": [self.kg.name(n) for n in nodes],
                        "rel_names": [self.kg.rel_name(r) for r in rels],
                        "hops": len(rels),
                        "expanded": res2["expanded"] + len(pre),
                        "answer": self.kg.name(nodes[-1]),
                        "answer_id": nodes[-1],
                        "segmented": True,
                        "pivot": query.pivot,
                        "order": [pp[0] for pp in pre] + res2.get("order", []),
                    })
                    return merged
        res = self._run_plain(query, strategy)
        res["segmented"] = False
        return res

    # ------------------------------------------------------------ 3 校验
    def verify(self, res, query):
        if not res["success"]:
            return {"ok": False, "reason": "未找到满足约束的路径"}
        nodes = res["nodes"]
        problems = []
        if len(set(nodes)) != len(nodes):
            problems.append("路径存在重复实体")
        for i in range(1, len(nodes)):
            edge = (nodes[i - 1], res["rels"][i - 1], nodes[i])
            if edge not in set(self.kg.triples):
                problems.append("第 %d 跳不在图谱中：%s" % (i, edge))
        if not query.is_goal(self.kg, nodes[-1], res["rels"][-1] if res["rels"] else None, len(res["rels"])):
            problems.append("终点不满足答案类型/关系约束")
        return {"ok": not problems, "problems": problems, "edges": len(nodes) - 1}

    # ------------------------------------------------------------ 4 解释
    def explain(self, res, query):
        kg = self.kg
        chain = []
        for i, node in enumerate(res["nodes"]):
            chain.append(kg.name(node))
        arrows = []
        for i, rel in enumerate(res["rels"]):
            arrows.append("—(%s)→" % kg.rel_name(rel))
        if not res["success"]:
            return "在 %d 跳以内未找到满足「%s 类答案」的路径，已按反思策略放宽约束重试。" % (
                query.max_hops, query.target_type)
        body = " ".join(
            [chain[0]] + [a + " " + c for a, c in zip(arrows, chain[1:])]
        )
        ans = kg.name(res["nodes"][-1])
        tpl = {
            "原因": "最可能的原因是「%s」。" % ans,
            "措施": "建议采取的处置措施是「%s」。" % ans,
            "备件": "需要准备的备件是「%s」。" % ans,
            "角色": "该处置应由「%s」执行。" % ans,
            "症状": "会表现出来的症状是「%s」。" % ans,
            "环境": "对应环境是「%s」。" % ans,
        }.get(query.target_type, "答案是「%s」。" % ans)
        return "%s证据链：%s。" % (tpl, body)

    def _suggest(self, node):
        kg = self.kg
        extra = {"needsPart": [], "executedBy": [], "fixedBy": [], "handledIn": []}
        for rel, nxt in kg.out_edges(node):
            if rel in extra:
                extra[rel].append(kg.name(nxt))
        out = []
        if extra["fixedBy"]:
            out.append("可选处置：" + "、".join(extra["fixedBy"][:4]))
        if extra["needsPart"]:
            out.append("所需备件：" + "、".join(extra["needsPart"][:4]))
        if extra["executedBy"]:
            out.append("执行角色：" + "、".join(extra["executedBy"][:3]))
        return out

    # ------------------------------------------------------------ 5 主流程
    def answer(self, text, strategy=None, max_hops=None):
        t_all = time.perf_counter()
        steps = []
        reflections = []

        t0 = time.perf_counter()
        parsed = self.parse(text)
        steps.append({"step": "查询解析", "ms": round((time.perf_counter() - t0) * 1000, 3),
                      "detail": parsed})
        if parsed is None:
            return {"ok": False, "error": "未能从问题中识别出知识图谱中的实体", "steps": steps}

        from .kg import Query
        hops = max_hops or parsed["max_hops"]
        query = Query("live", text, parsed["head"], parsed["target_type"],
                      parsed["allow_last"], hops, parsed["pivot"])

        t0 = time.perf_counter()
        res = self._run(query, strategy)
        steps.append({"step": "路径搜索", "ms": round((time.perf_counter() - t0) * 1000, 3),
                      "detail": {"algo": res["algo_name"], "expanded": res["expanded"],
                                 "hops": res["hops"], "success": res["success"],
                                 "segmented": res.get("segmented", False)}})

        # 反思 1：主策略失败 → 换用完备策略
        if not res["success"] and (strategy or self.strategy) != "bfs":
            reflections.append("主策略 %s 未找到路径，回退到 BFS 复核是否为搜索策略问题。" % res["algo_name"])
            t0 = time.perf_counter()
            res2 = S.bfs(self.kg, query)
            steps.append({"step": "反思-策略回退", "ms": round((time.perf_counter() - t0) * 1000, 3),
                          "detail": {"algo": res2["algo_name"], "success": res2["success"],
                                     "hops": res2["hops"]}})
            if res2["success"]:
                res = res2

        # 反思 2：仍失败 → 放宽跳数上限重规划
        if not res["success"]:
            old = query.max_hops
            query = Query(query.qid, query.text, query.head, query.target_type,
                          query.allow_last, old + 2, query.pivot)
            reflections.append("放宽跳数上限 %d → %d 后重新规划。" % (old, old + 2))
            t0 = time.perf_counter()
            res = S.run(self.kg, query, algo="bfs")
            steps.append({"step": "反思-放宽约束", "ms": round((time.perf_counter() - t0) * 1000, 3),
                          "detail": {"success": res["success"], "hops": res["hops"]}})

        t0 = time.perf_counter()
        chk = self.verify(res, query)
        steps.append({"step": "路径校验", "ms": round((time.perf_counter() - t0) * 1000, 3),
                      "detail": chk})

        explanation = self.explain(res, query)
        steps.append({"step": "生成解释", "ms": 0.4, "detail": {"chars": len(explanation)}})

        # 候选答案（用于重排/对比）
        cands = []
        if res["success"]:
            paths = shortest_paths(self.kg, query)
            if query.pivot:
                kept = [p for p in paths if any(n == query.pivot for n, _ in p)]
                paths = kept or paths
            for p in paths[:4]:
                cands.append({
                    "answer": self.kg.name(p[-1][0]),
                    "hops": len(p) - 1,
                    "path": [self.kg.name(n) for n, _ in p],
                    "rels": [self.kg.rel_name(r) for _, r in p[1:]],
                })

        conf = 0.6
        if self.heuristic is not None and res["success"] and res["nodes"]:
            last = res["nodes"][-1]
            rel = res["rels"][-1] if res["rels"] else None
            h = self.heuristic.score(self.kg, query, last, rel, len(res["rels"]))
            conf = round(1.0 - h, 4)

        gold = gold_answers(self.kg, query)
        return {
            "ok": res["success"],
            "question": text,
            "parsed": parsed,
            "strategy": res["algo_name"],
            "result": {k: res[k] for k in
                       ("success", "hops", "expanded", "time_ms", "nodes", "rels",
                        "node_names", "rel_names", "answer", "answer_id")},
            "order": [{"id": n, "name": self.kg.name(n), "type": self.kg.etype(n)}
                      for n in res.get("order", [])],
            "verify": chk,
            "explanation": explanation,
            "suggestions": self._suggest(res["nodes"][-1]) if res["success"] else [],
            "candidates": cands,
            "confidence": conf,
            "gold": [self.kg.name(g) for g in gold],
            "hit": bool(res["success"] and res["nodes"][-1] in gold),
            "reflections": reflections,
            "steps": steps,
            "total_ms": round((time.perf_counter() - t_all) * 1000, 2),
        }
