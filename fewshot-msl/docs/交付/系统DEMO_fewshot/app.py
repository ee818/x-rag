# -*- coding: utf-8 -*-
"""小样本识别演示（零第三方依赖，只用标准库 + torch/onnxruntime）。

    python app.py            # 默认 http://127.0.0.1:8921
    python app.py --port 9000

三个面板：
  1. 任务面板：随机抽一个 5-way 5-shot episode，显示支持集与查询集
  2. 方法对比：同一 episode 下 4 种推理配置的判断，标出谁对谁错
  3. 端侧：ONNX 引擎（fp32 / 静态 int8）的实测延迟与体积
"""

import argparse
import base64
import json
import os
import struct
import sys
import time
import urllib.parse
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from fsl.methods import calibrate, proto_logits, prototypes, refine_protos  # noqa: E402
from fsl.models import build_backbone  # noqa: E402

DATA = np.load(os.path.join(HERE, "demo_data.npz"))
X, Y = DATA["x"], DATA["y"]                      # (N,84,84,3) uint8, (N,)
N_CLASS = int(Y.max()) + 1

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

STATE = {}


def load_models():
    st = torch.load(os.path.join(HERE, "model.pt"), map_location="cpu", weights_only=False)
    net = build_backbone(st["name"])
    net.load_state_dict(st["backbone"])
    net.eval()
    net = net.to(memory_format=torch.channels_last)
    STATE["net"] = net
    STATE["mu_g"] = st.get("mu_g")
    STATE["var_g"] = st.get("var_g")
    try:
        import onnxruntime as ort
        STATE["sessions"] = {}
        for key, fn in (("fp32", "model_fp32.onnx"), ("static", "model_static.onnx")):
            p = os.path.join(HERE, fn)
            if os.path.exists(p):
                so = ort.SessionOptions()
                so.intra_op_num_threads = 1
                so.inter_op_num_threads = 1
                STATE["sessions"][key] = ort.InferenceSession(
                    p, so, providers=["CPUExecutionProvider"])
    except Exception as e:               # 没有 onnxruntime 也能用面板 1/2
        print("onnxruntime 不可用：%s" % e)


def to_tensor(arr):
    t = torch.from_numpy(np.asarray(arr)).permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.from_numpy(MEAN).view(1, 3, 1, 1)
    std = torch.from_numpy(STD).view(1, 3, 1, 1)
    return ((t - mean) / std).contiguous(memory_format=torch.channels_last)


def b64(arr):
    """84×84 的 uint8 图 → 放大 2 倍 → PNG → base64。

    刻意不用 PIL：这个演示的卖点是「拷到任何有 Python 的机器上就能跑」，
    多一个第三方依赖就少一分能跑起来的概率。PNG 的容器格式足够简单，
    zlib + struct 三十行就能写完。
    """
    a = np.ascontiguousarray(np.asarray(arr))
    a = np.repeat(np.repeat(a, 2, axis=0), 2, axis=1)      # 最近邻 2×，84 → 168
    h, w = a.shape[:2]
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    raw = b"".join(b"\x00" + a[i].tobytes() for i in range(h))

    def chunk(tag, data):
        body = tag + data
        return (struct.pack(">I", len(data)) + body
                + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)     # 8bit, truecolor
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


def sample_episode(seed, k_shot=5, q_query=6):
    rng = np.random.RandomState(seed)
    cls = rng.choice(N_CLASS, 5, replace=False)
    sup, qry, sy, qy = [], [], [], []
    for i, c in enumerate(cls):
        idx = np.where(Y == c)[0]
        pick = rng.choice(idx, k_shot + q_query, replace=False)
        sup.append(X[pick[:k_shot]])
        qry.append(X[pick[k_shot:]])
        sy += [i] * k_shot
        qy += [i] * q_query
    return (np.concatenate(sup), np.array(sy), np.concatenate(qry), np.array(qy),
            [int(c) for c in cls])


METHODS = {
    "base": {"name": "基线 ProtoNet", "calib": "none", "apr": 0},
    "mean": {"name": "+FMVC 均值", "calib": "mean", "apr": 0},
    "mv": {"name": "+FMVC 均值+方差", "calib": "mv", "apr": 0},
    "full": {"name": "全量（校准+自适应）", "calib": "mv", "apr": 2},
}


@torch.no_grad()
def run_method(key, seed):
    ep = sample_episode(seed)
    sup, sy, qry, qy, classes = ep
    net = STATE["net"]
    zs = net(to_tensor(sup))
    zq = net(to_tensor(qry))
    cfg = METHODS[key]
    zq2 = calibrate(zs, zq, STATE["mu_g"], STATE["var_g"], 5.0, cfg["calib"])
    p = prototypes(zs, torch.as_tensor(sy), 5)
    p0 = p.clone()
    if cfg["apr"]:
        p = refine_protos(zs, torch.as_tensor(sy), zq2, p, cfg["apr"], 0.6, 10.0, 0.0)
    logits = proto_logits(zq2, p, 10.0)
    prob = F.softmax(logits, dim=1)
    pred = logits.argmax(1).numpy()
    return {"pred": pred.tolist(),
            "conf": [round(float(v), 3) for v in prob.max(1).values],
            "acc": float((pred == qy).mean()),
            "proto_shift": float((p - p0).norm(dim=1).mean()),
            "classes": classes,
            "query_labels": qy.tolist()}


def episode_payload(seed, k_shot=5, q_query=6):
    sup, sy, qry, qy, classes = sample_episode(seed, k_shot, q_query)
    return {"seed": seed,
            "support": [[b64(sup[i * k_shot + j]) for j in range(k_shot)] for i in range(5)],
            "query": [b64(q) for q in qry],
            "query_labels": qy.tolist(),
            "support_labels": sy.tolist(),
            "classes": classes,
            "kshot": k_shot}


def edge_payload(n=20):
    out = {}
    x = torch.randn(1, 3, 84, 84)
    for key, sess in (STATE.get("sessions") or {}).items():
        iname = sess.get_inputs()[0].name
        arr = x.numpy().astype(np.float32)
        for _ in range(4):
            sess.run(None, {iname: arr})
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            sess.run(None, {iname: arr})
            ts.append((time.perf_counter() - t0) * 1000)
        out[key] = {"mean_ms": round(float(np.mean(ts)), 2),
                    "p95_ms": round(float(np.percentile(ts, 95)), 2)}
    for key, fn in (("fp32", "model_fp32.onnx"), ("static", "model_static.onnx")):
        p = os.path.join(HERE, fn)
        if os.path.exists(p) and key in out:
            out[key]["size_mb"] = round(os.path.getsize(p) / 1048576, 2)
    if "fp32" in out and "static" in out:
        out["speedup"] = round(out["fp32"]["mean_ms"] / out["static"]["mean_ms"], 2)
    out["params"] = int(sum(p.numel() for p in STATE["net"].parameters()))
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                with open(os.path.join(HERE, "index.html"), encoding="utf-8") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if u.path == "/api/episode":
                seed = int(qs.get("seed", ["1"])[0])
                k = int(qs.get("k", ["5"])[0])
                return self._send(200, episode_payload(seed, k))
            if u.path == "/api/predict":
                seed = int(qs.get("seed", ["1"])[0])
                return self._send(200, {k: run_method(k, seed) for k in METHODS})
            if u.path == "/api/edge":
                return self._send(200, edge_payload())
            if u.path == "/api/methods":
                return self._send(200, {k: v["name"] for k, v in METHODS.items()})
            return self._send(404, {"error": "not found"})
        except Exception as e:
            import traceback
            traceback.print_exc()
            return self._send(500, {"error": "%s: %s" % (type(e).__name__, e)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8921)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))
    load_models()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = "http://127.0.0.1:%d/" % args.port
    print("小样本识别演示已启动：%s" % url)
    print("按 Ctrl+C 结束")
    if not args.no_open:
        try:
            import webbrowser
            webbrowser.open(url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
        srv.server_close()


if __name__ == "__main__":
    main()
