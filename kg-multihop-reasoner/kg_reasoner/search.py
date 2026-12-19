# -*- coding: utf-8 -*-
"""搜索策略模块：BFS / DFS / UCS / 贪心最佳优先 / A* / 加权 A*。

状态空间定义
------------
状态 s = (当前实体, 深度, 入边关系)
后继 = 当前实体沿出边可达的实体（一跳代价为 1）
目标测试 = 末跳关系与实体类型同时满足查询约束
"""

import heapq
import time
from collections import deque

ALGO_LABEL = {
    "bfs": "广度优先 BFS",
    "dfs": "深度优先 DFS",
    "ucs": "一致代价 UCS",
    "greedy": "贪心最佳优先",
    "astar": "A*（学习型启发）",
    "wastar": "加权 A*",
}

# 记录扩展顺序，供前端画"搜索树"与报告分析


class SearchResult(dict):
    pass


def _mk_result(algo, query, kg, ok, path, expanded, elapsed_ms, extra=None):
    nodes = [p[0] for p in path]
    rels = [p[1] for p in path[1:]]
    res = SearchResult(
        algo=algo,
        algo_name=ALGO_LABEL.get(algo, algo),
        qid=query.qid,
        success=bool(ok),
        hops=len(rels) if ok else None,
        expanded=expanded,
        time_ms=round(elapsed_ms, 3),
        nodes=nodes,
        rels=rels,
        node_names=[kg.name(n) for n in nodes],
        rel_names=[kg.rel_name(r) for r in rels],
        answer=kg.name(nodes[-1]) if ok and nodes else None,
        answer_id=nodes[-1] if ok and nodes else None,
    )
    if extra:
        res.update(extra)
    return res


def bfs(kg, query, max_expansions=200000, **kw):
    """广度优先：保证最少跳数，扩展量大。"""
    t0 = time.perf_counter()
    start = query.head
    frontier = deque([(start, 0, None)])
    parent = {start: None}
    expanded = 0
    order = []
    while frontier:
        node, depth, in_rel = frontier.popleft()
        expanded += 1
        order.append(node)
        if expanded > max_expansions:
            break
        if query.is_goal(kg, node, in_rel, depth):
            return _mk_result("bfs", query, kg, True, _rebuild(parent, node),
                              expanded, (time.perf_counter() - t0) * 1000, {"order": order})
        if depth >= query.max_hops:
            continue
        for rel, nxt in kg.out_edges(node):
            if nxt in parent:
                continue
            parent[nxt] = (node, rel)
            frontier.append((nxt, depth + 1, rel))
    return _mk_result("bfs", query, kg, False, [], expanded, (time.perf_counter() - t0) * 1000, {"order": order})


def dfs(kg, query, max_expansions=200000, **kw):
    """深度优先（带回溯与环检测），不保证最优。"""
    t0 = time.perf_counter()
    start = query.head
    stack = [(start, 0, None)]
    parent = {start: None}
    expanded = 0
    order = []
    visited = set()
    while stack:
        node, depth, in_rel = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        expanded += 1
        order.append(node)
        if expanded > max_expansions:
            break
        if query.is_goal(kg, node, in_rel, depth):
            return _mk_result("dfs", query, kg, True, _rebuild(parent, node),
                              expanded, (time.perf_counter() - t0) * 1000, {"order": order})
        if depth >= query.max_hops:
            continue
        for rel, nxt in kg.out_edges(node):
            if nxt in visited:
                continue
            parent.setdefault(nxt, (node, rel))
            stack.append((nxt, depth + 1, rel))
    return _mk_result("dfs", query, kg, False, [], expanded, (time.perf_counter() - t0) * 1000, {"order": order})


def ucs(kg, query, max_expansions=200000, **kw):
    """一致代价搜索：等价于 h≡0 的 A*。"""
    return astar(kg, query, heuristic=None, weight=0.0, max_expansions=max_expansions,
                 algo_name="ucs", **kw)


def greedy(kg, query, heuristic=None, max_expansions=200000, **kw):
    """贪心最佳优先：只看启发值，快但可能不最优。"""
    t0 = time.perf_counter()
    start = query.head
    counter = 0
    pq = [(0.0, counter, start, 0, None)]
    parent = {start: None}
    best = {start: 0}
    expanded = 0
    order = []
    while pq:
        _, _, node, depth, in_rel = heapq.heappop(pq)
        if depth > best.get(node, 10 ** 9):
            continue
        expanded += 1
        order.append(node)
        if expanded > max_expansions:
            break
        if query.is_goal(kg, node, in_rel, depth):
            return _mk_result("greedy", query, kg, True, _rebuild(parent, node),
                              expanded, (time.perf_counter() - t0) * 1000, {"order": order})
        if depth >= query.max_hops:
            continue
        for rel, nxt in kg.out_edges(node):
            if nxt in parent and nxt != start:
                continue
            h = _h(heuristic, kg, query, nxt, rel, depth + 1, node)
            parent.setdefault(nxt, (node, rel))
            best[nxt] = depth + 1
            counter += 1
            heapq.heappush(pq, (-h, counter, nxt, depth + 1, rel))
    return _mk_result("greedy", query, kg, False, [], expanded, (time.perf_counter() - t0) * 1000, {"order": order})


def astar(kg, query, heuristic=None, weight=1.0, max_expansions=200000,
          algo_name="astar", **kw):
    """A*：f = g + w·h。w=1 且 h 可采纳时最优；w>1 为加权 A*。"""
    t0 = time.perf_counter()
    start = query.head
    counter = 0
    pq = [(0.0, counter, start, 0, None)]
    parent = {start: None}
    best_g = {start: 0}
    closed = set()
    expanded = 0
    order = []
    while pq:
        f, _, node, g, in_rel = heapq.heappop(pq)
        if node in closed:
            continue
        closed.add(node)
        expanded += 1
        order.append(node)
        if expanded > max_expansions:
            break
        if query.is_goal(kg, node, in_rel, g):
            return _mk_result(algo_name, query, kg, True, _rebuild(parent, node),
                              expanded, (time.perf_counter() - t0) * 1000,
                              {"order": order, "weight": weight})
        if g >= query.max_hops:
            continue
        for rel, nxt in kg.out_edges(node):
            ng = g + 1
            if nxt in closed or ng >= best_g.get(nxt, 10 ** 9):
                continue
            best_g[nxt] = ng
            parent[nxt] = (node, rel)
            h = _h(heuristic, kg, query, nxt, rel, ng, node)
            counter += 1
            heapq.heappush(pq, (ng + weight * h, counter, nxt, ng, rel))
    return _mk_result(algo_name, query, kg, False, [], expanded,
                      (time.perf_counter() - t0) * 1000, {"order": order, "weight": weight})


def _h(heuristic, kg, query, node, rel, depth, prev):
    if heuristic is None:
        return 0.0
    return heuristic.score(kg, query, node, rel, depth, prev)


def _rebuild(parent, node):
    path = []
    cur = node
    while cur is not None:
        p = parent.get(cur)
        if p is None:
            path.append((cur, None))
            break
        path.append((cur, p[1]))
        cur = p[0]
    path.reverse()
    # 第一项的关系置 None（起点无入边）
    if path:
        path[0] = (path[0][0], None)
    return path


ENGINE = {
    "bfs": bfs,
    "dfs": dfs,
    "ucs": ucs,
    "greedy": greedy,
    "astar": astar,
}


def run(kg, query, algo="astar", heuristic=None, weight=1.0, max_expansions=200000):
    if algo == "wastar":
        return astar(kg, query, heuristic=heuristic, weight=weight,
                     max_expansions=max_expansions, algo_name="wastar")
    fn = ENGINE[algo]
    if algo in ("greedy", "astar"):
        return fn(kg, query, heuristic=heuristic, max_expansions=max_expansions)
    return fn(kg, query, max_expansions=max_expansions)


def optimal_hops(kg, query):
    """BFS 求理论最少跳数，用于判定各算法是否最优。"""
    res = bfs(kg, query)
    return res["hops"] if res["success"] else None
