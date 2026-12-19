# -*- coding: utf-8 -*-
"""批量实验：模型训练、算法对比、遗传算法优化、MCTS 参数网格，统一输出 results.json。"""

import json
import os
import random
import time

from .kg import build_kg, build_queries
from . import search as S
from . import mcts as M
from . import ml
from .heuristics import FeatureExtractor, LinearHeuristic, TypeHeuristic, ZeroHeuristic, FEATURE_NAMES
from .ga import GeneticOptimizer, GAConfig
from .agent import Agent


def _xy(kg, records, ext):
    X, y = [], []
    for q, node, rel, depth, prev, label in records:
        X.append(ext.features(kg, q, node, rel, depth, prev))
        y.append(label)
    return X, y


def train_models(kg, train_qs, test_qs):
    rec_tr = ml.build_dataset(kg, train_qs)
    rec_te = ml.build_dataset(kg, test_qs)
    ext = FeatureExtractor().fit(kg, rec_tr)
    Xtr, ytr = _xy(kg, rec_tr, ext)
    Xte, yte = _xy(kg, rec_te, ext)

    t0 = time.perf_counter()
    lr = ml.LogisticRegression(lr=0.8, epochs=700, l2=2e-3).fit(Xtr, ytr)
    lr_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    dt = ml.DecisionTree(max_depth=4, min_leaf=6).fit(Xtr, ytr)
    dt_ms = (time.perf_counter() - t0) * 1000

    models = {}
    for name, mdl, ms in (("逻辑回归", lr, lr_ms), ("决策树 ID3", dt, dt_ms)):
        p_te = mdl.predict_proba(Xte)
        pred_te = mdl.predict(Xte)
        p_tr = mdl.predict_proba(Xtr)
        pred_tr = mdl.predict(Xtr)
        m = ml.prf(yte, pred_te)
        m["auc"] = ml.auc(yte, p_te)
        m["train_acc"] = round(sum(1 for a, b in zip(ytr, mdl.predict(Xtr)) if a == b) / len(ytr), 4)
        m["auc_train"] = ml.auc(ytr, p_tr)
        m["time_ms"] = round(ms, 1)
        models[name] = m

    return {
        "extractor": ext,
        "lr": lr,
        "dt": dt,
        "metrics": models,
        "dataset": {
            "train_queries": len(train_qs),
            "test_queries": len(test_qs),
            "train_samples": len(ytr),
            "test_samples": len(yte),
            "train_pos": sum(ytr),
            "test_pos": sum(yte),
            "train_pos_rate": round(sum(ytr) / max(1, len(ytr)), 4),
            "test_pos_rate": round(sum(yte) / max(1, len(yte)), 4),
            "features": FEATURE_NAMES,
        },
        "lr_weights": [round(w, 4) for w in lr.w],
        "lr_bias": round(lr.b, 4),
        "lr_loss": lr.loss_curve[::max(1, len(lr.loss_curve) // 40)],
        "dt_importance": dt.importance,
        "dt_depth": dt.depth(),
        "dt_rules": dt.rules(FEATURE_NAMES, max_rules=10),
    }


def eval_algo(kg, qs, algo, heuristic=None, gold_map=None, weight=1.0, **kw):
    rows = []
    for q in qs:
        if algo == "mcts":
            res = M.run(kg, q, heuristic=heuristic, **kw)
        else:
            res = S.run(kg, q, algo=algo, heuristic=heuristic, weight=weight)
        gold = gold_map[q.qid]
        rows.append({
            "qid": q.qid,
            "success": res["success"],
            "hops": res["hops"],
            "expanded": res["expanded"],
            "time_ms": res["time_ms"],
            "hit": bool(res["success"] and res["nodes"][-1] in gold),
            "path": res["node_names"],
            "opts": S.optimal_hops(kg, q),
        })
    n = len(rows)
    ok = [r for r in rows if r["success"]]
    return {
        "rows": rows,
        "summary": {
            "success_rate": round(len(ok) / n, 4),
            "hit_rate": round(sum(1 for r in rows if r["hit"]) / n, 4),
            "avg_expanded": round(sum(r["expanded"] for r in rows) / n, 2),
            "avg_hops": round(sum((r["hops"] or 0) for r in rows) / n, 2),
            "avg_time_ms": round(sum(r["time_ms"] for r in rows) / n, 3),
            "optimal_rate": round(sum(1 for r in rows if r["success"] and r["hops"] == r["opts"]) / n, 4),
        },
    }


def run_all(out_path=None, verbose=True):
    t_start = time.time()
    kg = build_kg()
    queries = build_queries()
    gold_map = {q.qid: ml.gold_answers(kg, q) for q in queries}
    train_qs, test_qs = ml.split_queries(queries, 0.6, seed=20261124)

    if verbose:
        print("[1/5] 训练启发式模型 ...")
    models = train_models(kg, train_qs, test_qs)
    ext = models["extractor"]
    h_lr = LinearHeuristic(weights=models["lr_weights"], extractor=ext, name="逻辑回归启发", mode="dist")
    h_adm = LinearHeuristic(weights=models["lr_weights"], extractor=ext, name="逻辑回归启发(可采纳)", mode="prob")
    h_type = TypeHeuristic()
    h_zero = ZeroHeuristic()

    if verbose:
        print("[2/5] 搜索算法对比 ...")
    bench = {}
    bench["bfs"] = eval_algo(kg, queries, "bfs", gold_map=gold_map)
    bench["dfs"] = eval_algo(kg, queries, "dfs", gold_map=gold_map)
    bench["ucs"] = eval_algo(kg, queries, "ucs", gold_map=gold_map)
    bench["greedy"] = eval_algo(kg, queries, "greedy", heuristic=h_lr, gold_map=gold_map)
    bench["astar_type"] = eval_algo(kg, queries, "astar", heuristic=h_type, gold_map=gold_map)
    bench["astar_adm"] = eval_algo(kg, queries, "astar", heuristic=h_adm, gold_map=gold_map)
    bench["astar_lr"] = eval_algo(kg, queries, "astar", heuristic=h_lr, gold_map=gold_map)
    bench["astar_uniform"] = eval_algo(kg, queries, "astar", heuristic=h_zero, gold_map=gold_map)
    bench["wastar15"] = eval_algo(kg, queries, "wastar", heuristic=h_lr, gold_map=gold_map, weight=1.6)
    from .heuristics import DEFAULT_WEIGHTS
    h_default = LinearHeuristic(weights=DEFAULT_WEIGHTS, extractor=ext, name="默认权重启发")
    bench["astar_default"] = eval_algo(kg, queries, "astar", heuristic=h_default, gold_map=gold_map)

    if verbose:
        print("[3/5] 遗传算法优化启发式权重 ...")
    cfg = GAConfig(pop_size=24, generations=24, seed=20261124)
    ga = GeneticOptimizer(kg, train_qs, ext, cfg)
    ga_res = ga.run()
    h_ga = LinearHeuristic(weights=ga_res["weights"], extractor=ext, name="GA 优化启发", mode="dist")
    bench["astar_ga"] = eval_algo(kg, queries, "astar", heuristic=h_ga, gold_map=gold_map)
    bench["wastar_ga"] = eval_algo(kg, queries, "wastar", heuristic=h_ga, gold_map=gold_map, weight=1.6)

    if verbose:
        print("[4/5] MCTS 探索系数与迭代预算 ...")
    grid = []
    for c in (0.2, 0.6, 1.0, 1.414, 2.0):
        r = eval_algo(kg, queries, "mcts", heuristic=h_lr, gold_map=gold_map,
                      iterations=300, c=c, seed=11)
        grid.append({"c": c, **r["summary"]})
    best_c = sorted(grid, key=lambda d: (-d["hit_rate"], d["avg_expanded"]))[0]["c"]
    bench["mcts"] = eval_algo(kg, queries, "mcts", heuristic=h_lr, gold_map=gold_map,
                              iterations=300, c=best_c, seed=11)
    bench["mcts_ga_h"] = eval_algo(kg, queries, "mcts", heuristic=h_ga, gold_map=gold_map,
                                   iterations=300, c=best_c, seed=11)
    iter_sweep = []
    for it in (50, 100, 200, 400, 800):
        r = eval_algo(kg, queries, "mcts", heuristic=h_lr, gold_map=gold_map,
                      iterations=it, c=best_c, seed=11)
        iter_sweep.append({"iterations": it, **r["summary"]})

    # 仅留出集（8 条测试查询）上的对照，避免启发式训练集内的乐观偏差
    bench_test = {
        "bfs": eval_algo(kg, test_qs, "bfs", gold_map=gold_map),
        "astar_adm": eval_algo(kg, test_qs, "astar", heuristic=h_adm, gold_map=gold_map),
        "astar_lr": eval_algo(kg, test_qs, "astar", heuristic=h_lr, gold_map=gold_map),
        "astar_ga": eval_algo(kg, test_qs, "astar", heuristic=h_ga, gold_map=gold_map),
        "mcts": eval_algo(kg, test_qs, "mcts", heuristic=h_lr, gold_map=gold_map,
                          iterations=200, c=best_c, seed=11),
    }

    if verbose:
        print("[5/5] 生成智能体演示轨迹 ...")
    agent = Agent(kg, heuristic=h_lr, strategy="astar")
    agent_ga = Agent(kg, heuristic=h_ga, strategy="astar")
    traces = []
    demo_qs = ["Q01", "Q04", "Q13", "Q02"]
    for qid in demo_qs:
        q = next(x for x in queries if x.qid == qid)
        traces.append({
            "qid": qid,
            "question": q.text,
            "astar": agent.answer(q.text, "astar"),
            "mcts": agent.answer(q.text, "mcts"),
            "bfs": agent.answer(q.text, "bfs"),
        })
    # 反思演示：跳数预算不足时，智能体先复核策略、再放宽约束
    dfs_agent = Agent(kg, heuristic=h_lr, strategy="dfs")
    reflect_demo = dfs_agent.answer("机房A 的服务器出现过热告警，应该由谁处理？", "dfs", max_hops=3)
    reflect_demo["trigger_qid"] = "live-budget3"
    # 无解问题：应当优雅失败并说明原因，而不是编造路径
    no_answer = Agent(kg, heuristic=h_lr, strategy="astar").answer("风扇维护手册需要哪些备件？", "astar")
    no_answer["trigger_qid"] = "live-nopath"

    result = {
        "meta": {
            "title": "大模型推理路径搜索：基于 A*/MCTS 与遗传算法优化的知识图谱多跳推理智能体",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_s": round(time.time() - t_start, 2),
            "python": "3.x（仅标准库）",
            "split_seed": 20261124,
        },
        "kg": kg.stats(),
        "queries": [dict(q.to_dict(kg), gold=[[kg.name(g)] for g in sorted(gold_map[q.qid])],
                         gold_names=[kg.name(g) for g in sorted(gold_map[q.qid])],
                         optimal_hops=S.optimal_hops(kg, q))
                    for q in queries],
        "split": {"train": [q.qid for q in train_qs], "test": [q.qid for q in test_qs]},
        "models": {k: v for k, v in models.items() if k not in ("extractor", "lr", "dt")},
        "ga": {k: ga_res[k] for k in ("weights", "fitness", "detail", "history",
                                      "evaluations", "time_ms", "cfg")},
        "bench": bench,
        "bench_test": {k: v["summary"] for k, v in bench_test.items()},
        "mcts_grid": grid,
        "mcts_iter_sweep": iter_sweep,
        "mcts_best_c": best_c,
        "traces": traces,
        "reflect_demo": reflect_demo,
        "no_answer_demo": no_answer,
        "baseline_weights": [round(w, 4) for w in LinearHeuristic().weights],
    }

    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
        if verbose:
            print("已写出", out_path)
    return result


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    run_all(os.path.join(here, "results", "results.json"))
