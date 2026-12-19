# -*- coding: utf-8 -*-
"""本地 Web 服务：为推理演示、算法对比、参数进化、模型评估提供 API 与静态页面。

仅使用 Python 标准库，启动后浏览器访问 http://127.0.0.1:8765
"""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote

from .kg import build_kg, build_queries, RELATIONS
from . import ml
from . import bench as B
from .heuristics import FeatureExtractor, LinearHeuristic
from .agent import Agent

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
RESULTS = os.path.join(os.path.dirname(HERE), "results", "results.json")

STATE = {"ready": False}
LOCK = threading.Lock()


def bootstrap():
    """首次请求时加载模型与实验缓存（约 4 秒）。"""
    if STATE["ready"]:
        return
    with LOCK:
        if STATE["ready"]:
            return
        kg = build_kg()
        queries = build_queries()
        if os.path.exists(RESULTS):
            with open(RESULTS, encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = B.run_all(RESULTS)
        train, test = ml.split_queries(queries, 0.6, seed=20261124)
        models = B.train_models(kg, train, test)
        ext = models["extractor"]
        h_lr = LinearHeuristic(weights=models["lr_weights"], extractor=ext,
                               name="逻辑回归启发", mode="dist")
        h_ga = LinearHeuristic(weights=data["ga"]["weights"], extractor=ext,
                              name="GA 优化启发", mode="dist")
        STATE.update({
            "ready": True,
            "kg": kg,
            "queries": queries,
            "data": data,
            "models": models,
            "h_lr": h_lr,
            "h_ga": h_ga,
            "agent": Agent(kg, heuristic=h_lr, strategy="astar"),
        })


def jdump(obj):
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    server_version = "KGReasoner/1.0"

    def log_message(self, fmt, *args):        # 静默访问日志
        pass

    # ---------------- 响应工具
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code=200):
        self._send(code, jdump(obj))

    def _file(self, path):
        if not os.path.exists(path) or not os.path.isfile(path):
            self._json({"error": "not found"}, 404)
            return
        ext = os.path.splitext(path)[1].lower()
        ctype = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                 ".js": "application/javascript; charset=utf-8",
                 ".svg": "image/svg+xml", ".png": "image/png",
                 ".json": "application/json; charset=utf-8"}.get(ext, "text/plain; charset=utf-8")
        with open(path, "rb") as f:
            self._send(200, f.read(), ctype)

    # ---------------- 路由
    def do_GET(self):
        u = urlparse(self.path)
        qs = {k: v[0] for k, v in parse_qs(u.query).items()}
        p = u.path
        try:
            if p in ("/", "/index.html"):
                self._file(os.path.join(WEB, "index.html"))
            elif p.startswith("/static/"):
                self._file(os.path.join(WEB, os.path.basename(p)))
            elif p == "/api/meta":
                self._api_meta()
            elif p == "/api/reason":
                self._api_reason(qs)
            elif p == "/api/bench":
                self._api_bench()
            elif p == "/api/ga":
                self._api_ga()
            elif p == "/api/models":
                self._api_models()
            elif p == "/api/kg":
                self._api_kg()
            else:
                self._json({"error": "未知接口"}, 404)
        except Exception as exc:              # 保证前端拿到结构化错误
            import traceback
            traceback.print_exc()
            self._json({"error": "%s: %s" % (type(exc).__name__, exc)}, 500)

    # ---------------- 接口实现
    def _api_meta(self):
        bootstrap()
        d = STATE["data"]
        self._json({
            "title": d["meta"]["title"],
            "kg": d["kg"],
            "queries": d["queries"],
            "split": d["split"],
            "generated_at": d["meta"]["generated_at"],
            "ga_fitness": d["ga"]["fitness"],
            "mcts_best_c": d["mcts_best_c"],
        })

    def _api_reason(self, qs):
        bootstrap()
        text = (qs.get("q") or "").strip()
        strategy = qs.get("strategy") or "astar"
        hops = qs.get("hops")
        if not text:
            self._json({"error": "缺少查询文本"}, 400)
            return
        agent = STATE["agent"]
        if strategy == "astar_ga":
            agent = Agent(STATE["kg"], heuristic=STATE["h_ga"], strategy="astar")
            strategy = "astar"
        if strategy == "mcts":
            agent = Agent(STATE["kg"], heuristic=STATE["h_lr"], strategy="mcts",
                          mcts_iterations=300, mcts_c=STATE["data"]["mcts_best_c"])
        res = agent.answer(text, strategy, int(hops) if hops else None)
        res["strategy_requested"] = qs.get("strategy") or "astar"
        self._json(res)

    def _api_bench(self):
        bootstrap()
        d = STATE["data"]
        self._json({"bench": {k: v["summary"] for k, v in d["bench"].items()},
                    "rows": {k: v["rows"] for k, v in d["bench"].items()},
                    "grid": d["mcts_grid"], "best_c": d["mcts_best_c"],
                    "sweep": d.get("mcts_iter_sweep", []),
                    "kg": d["kg"]})

    def _api_ga(self):
        bootstrap()
        d = STATE["data"]
        self._json({"history": d["ga"]["history"], "weights": d["ga"]["weights"],
                    "fitness": d["ga"]["fitness"], "detail": d["ga"]["detail"],
                    "baseline": d["baseline_weights"], "cfg": d["ga"]["cfg"]})

    def _api_models(self):
        bootstrap()
        m = STATE["models"]
        self._json({"metrics": m["metrics"], "dataset": m["dataset"],
                    "lr_weights": m["lr_weights"], "lr_bias": m["lr_bias"],
                    "lr_loss": m["lr_loss"], "dt_importance": m["dt_importance"],
                    "dt_depth": m["dt_depth"], "dt_rules": m["dt_rules"]})

    def _api_kg(self):
        bootstrap()
        kg = STATE["kg"]
        nodes = [{"id": k, "name": v[0], "type": v[1]} for k, v in kg.entities.items()]
        links = [{"s": h, "r": r, "t": t} for h, r, t in kg.base_triples]
        self._json({"nodes": nodes, "links": links,
                    "relations": {k: v[0] for k, v in RELATIONS.items()}})


def serve(port=8765, open_browser=True):
    bootstrap()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = "http://127.0.0.1:%d/" % port
    print("知识图谱多跳推理智能体 Demo 已启动：", url)
    print("按 Ctrl+C 停止服务")
    if open_browser:
        try:
            import webbrowser
            threading.Timer(0.6, lambda: webbrowser.open(url)).start()
        except Exception:
            pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    import sys
    serve(int(sys.argv[1]) if len(sys.argv) > 1 else 8765)
