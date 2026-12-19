"""模型存取：把参数树写成 JSON，便于演示端直接加载，不必每次重新训练。"""

import json
import os

from .models import build_cnn, build_mlp


def dump(model, path):
    layers = []
    for layer in model.layers:
        item = {"type": type(layer).__name__}
        params = layer.params()
        if params:
            item["p"] = params[0]["p"]
            if len(params) > 1:
                item["b"] = params[1]["p"]
        if item["type"] == "Dense":
            item["shape"] = [len(params[0]["p"]), len(params[0]["p"][0])]
        if item["type"] == "Conv2D":
            item["shape"] = [len(params[0]["p"]), len(params[0]["p"][0]), len(params[0]["p"][0][0])]
        layers.append(item)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"kind": "cnn", "layers": layers}, f)
    return path


def load(path, kind="cnn"):
    """把 JSON 参数灌回同结构模型，返回 (model, meta)。"""
    with open(path, "r", encoding="utf-8") as f:
        blob = json.load(f)
    layers = blob["layers"]
    conv = [l for l in layers if l["type"] == "Conv2D"][0]
    k = len(conv["p"])
    dense_shapes = [l["shape"] for l in layers if l["type"] == "Dense"]
    hidden = dense_shapes[0][0]
    model = build_cnn(k=k, hidden=hidden)
    # 按顺序把参数写回
    it = iter([l for l in layers if l["type"] in ("Conv2D", "Dense")])
    for layer in model.layers:
        if type(layer).__name__ in ("Conv2D", "Dense"):
            src = next(it)
            layer.W = src["p"]
            layer.b = src.get("b") or [0.0] * len(layer.b)
    model.train(False)
    return model, {"k": k, "hidden": hidden}
