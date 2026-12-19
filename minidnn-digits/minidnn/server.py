"""零依赖 Web 服务：把训练、对比、手写识别、模型剖析四个面板暴露成 HTTP 接口。

只用标准库 http.server，不装 Flask。这样课堂演示时把目录拷到任何一台
装了 Python 的机器上，`python -m minidnn.server 8899` 就能跑。

接口
----
GET  /                      工作台页面
GET  /api/results           全部实验数据（与报告共用 results.json）
GET  /api/model             卷积核与首层权重（供可视化）
POST /api/predict           {"pixels": [64 个 0~16 的数]} → 各类概率
POST /api/train             {"model":"mlp","epochs":8,...} → 启动后台训练
GET  /api/train/status      训练进度（曲线逐轮追加）
"""

import json
import os
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .data import load_test, load_train, split_train_val
from .models import build_cnn, build_mlp
from .optim import build_optimizer
from .tensor import argmax, softmax
from .train import Trainer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "minidnn", "web")
RESULTS = os.path.join(ROOT, "results", "results.json")
MODEL = os.path.join(ROOT, "results", "model_cnn.json")

STATE = {"job": None, "progress": {"running": False, "epoch": 0, "curve": {}, "acc": None},
         "model": None}
LOCK = threading.Lock()

MIME = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".js": "application/javascript; charset=utf-8", ".json": "application/json; charset=utf-8",
        ".png": "image/png", ".svg": "image/svg+xml", ".ico": "image/x-icon"}


# --------------------------------------------------------------------------- #
# 训练任务
# --------------------------------------------------------------------------- #
def start_training(cfg):
    with LOCK:
        if STATE["progress"].get("running"):
            return {"ok": False, "error": "已有训练任务在跑"}
        STATE["progress"] = {"running": True, "epoch": 0, "curve": {}, "acc": None,
                             "config": cfg, "log": []}
    t = threading.Thread(target=_train_job, args=(cfg,), daemon=True)
    t.start()
    return {"ok": True}


def _train_job(cfg):
    try:
        Xtr, ytr = load_train()
        Xte, yte = load_test()
        Xt, yt, Xv, yv = split_train_val(Xtr, ytr)
        n = int(cfg.get("n", 1500))
        Xt, yt = Xt[:n], yt[:n]

        kind = cfg.get("model", "mlp")
        act = cfg.get("act", "relu")
        drop = float(cfg.get("dropout", 0.0))
        if kind == "cnn":
            model = build_cnn(k=int(cfg.get("kernels", 6)), hidden=32, act=act, dropout=drop)
        else:
            model = build_mlp((64, int(cfg.get("hidden", 32)), 10), act, "he", dropout=drop)
        opt = build_optimizer(cfg.get("optimizer", "adam"), float(cfg.get("lr", 0.01)))
        tr = Trainer(model, opt, batch_size=int(cfg.get("batch", 32)), seed=0)

        def on_epoch(h):
            STATE["progress"].update(epoch=h["epoch"][-1], curve={
                "epoch": list(h["epoch"]),
                "train_loss": list(h["train_loss"]),
                "train_acc": list(h["train_acc"]),
                "val_acc": list(history_get(h, "val_acc")),
            })

        hist = tr.fit(Xt, yt, Xv, yv, epochs=int(cfg.get("epochs", 8)), on_epoch=on_epoch)
        _, acc, _ = tr.evaluate(Xte, yte)
        STATE["progress"].update(running=False, acc=round(acc, 4), curve={
            "epoch": hist["epoch"], "train_loss": hist["train_loss"],
            "train_acc": hist["train_acc"], "val_acc": history_get(hist, "val_acc")})
    except Exception as exc:                                  # 演示环境不崩
        traceback.print_exc()
        STATE["progress"].update(running=False, error=str(exc))


def history_get(h, k):
    return h.get(k, [0] * len(h["epoch"]))


# --------------------------------------------------------------------------- #
# 模型与预测
# --------------------------------------------------------------------------- #
def get_model():
    if STATE["model"] is not None:
        return STATE["model"]
    from .persist import load
    if os.path.exists(MODEL):
        m, _ = load(MODEL)
        STATE["model"] = m
        return m
    return None


def predict(pixels):
    model = get_model()
    if model is None:
        return {"ok": False, "error": "缺少 results/model_cnn.json，请先运行 scripts/train_demo_model.py"}
    if len(pixels) != 64:
        return {"ok": False, "error": "pixels 需要 64 个数（8×8）"}
    vec = [max(0.0, min(16.0, float(v))) / 16.0 for v in pixels]
    model.train(False)                        # 关掉 Dropout 再推理
    probs = softmax(model.forward(vec))
    pred = argmax(probs)
    return {"ok": True, "pred": pred, "probs": [round(p, 4) for p in probs],
            "pixels": pixels}


def model_view():
    model = get_model()
    if model is None:
        return {"ok": False}
    conv = [l for l in model.layers if type(l).__name__ == "Conv2D"][0]
    dense = [l for l in model.layers if type(l).__name__ == "Dense"][0]
    kernels = [[[round(v, 4) for v in row] for row in f] for f in conv.W]
    first = [[round(v, 4) for v in row] for row in dense.W[:16]]
    return {"ok": True, "kernels": kernels, "first_layer": first,
            "params": model.n_params()}


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    server_version = "minidnn/1.0"

    def log_message(self, fmt, *args):
        pass                                   # 保持终端干净

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False))

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/results":
            if not os.path.exists(RESULTS):
                return self._json({"ok": False, "error": "缺少 results/results.json"})
            with open(RESULTS, "r", encoding="utf-8") as f:
                return self._send(200, f.read())
        if path == "/api/train/status":
            return self._json(STATE["progress"])
        if path == "/api/model":
            return self._json(model_view())
        if path in ("/", "/index.html"):
            path = "/index.html"
        rel = path.lstrip("/")
        full = os.path.normpath(os.path.join(WEB, rel))
        if not full.startswith(WEB) or not os.path.exists(full) or os.path.isdir(full):
            return self._send(404, "not found", "text/plain; charset=utf-8")
        ext = os.path.splitext(full)[1]
        with open(full, "rb") as f:
            self._send(200, f.read(), MIME.get(ext, "application/octet-stream"))

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n) if n else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except Exception:
            return self._json({"ok": False, "error": "请求体不是合法 JSON"}, 400)
        if self.path.startswith("/api/predict"):
            return self._json(predict(payload.get("pixels", [0] * 64)))
        if self.path.startswith("/api/train"):
            return self._json(start_training(payload))
        return self._json({"ok": False, "error": "未知接口"}, 404)


def main(port=8899, open_browser=False):
    if not os.path.exists(RESULTS):
        print("提示：还没跑实验，先执行 python -m minidnn.bench")
    get_model()                                   # 预热模型
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print("=" * 56)
    print(" minidnn 演示工作台  →  http://127.0.0.1:%d/" % port)
    print(" Ctrl+C 结束")
    print("=" * 56)
    if open_browser:
        try:
            import webbrowser
            webbrowser.open("http://127.0.0.1:%d/" % port)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8899, open_browser=True)
