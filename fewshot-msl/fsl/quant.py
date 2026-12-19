# -*- coding: utf-8 -*-
"""端侧部署验证：ONNX 导出 → 动态 / 静态 int8 量化 → 体积、延迟、精度三方对比。

「端侧」在这里用 CPU 单线程单张推理近似：不追求某个具体芯片的数字，
而是回答「同一模型换成量化引擎后，体积与延迟能省多少、精度掉多少」。

注意一个容易踩的坑：PyTorch 2.9 以后 torch.onnx.export 默认走 dynamo 导出，
权重会写成外部 .data 文件，于是 .onnx 本体只有几十 KB；量化脚本读进去的是
一个没有权重的空壳，结果「压缩比 0.03、速度慢 14 倍」。这里显式指定
dynamo=False，导成单文件。
"""

import json
import os
import time

import numpy as np
import onnxruntime as ort
import torch

from .data import EpisodeData, load_split
from .methods import calibrate, proto_logits, prototypes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "edge")
SIZE = 84


def export_onnx(model, path, size=SIZE):
    model.eval()
    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(model, dummy, path, input_names=["input"], output_names=["feat"],
                      opset_version=17, do_constant_folding=True, dynamo=False,
                      dynamic_axes={"input": {0: "n"}, "feat": {0: "n"}})
    return path


def file_mb(path):
    """单文件导出时就是它自己；万一有外部权重，一并算进去。"""
    total = os.path.getsize(path)
    if os.path.exists(path + ".data"):
        total += os.path.getsize(path + ".data")
    return round(total / 1048576, 2)


class _Calib:
    """静态量化用的校准集：从测试集取若干张，按训练时的方式归一化。"""

    def __init__(self, n=64, seed=0):
        x, _ = load_split("test")
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(x), min(n, len(x)), replace=False)
        arr = np.asarray(x[idx]).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        self.arr = np.transpose(arr, (0, 3, 1, 2)).astype(np.float32)
        self.i = 0

    def get_next(self):
        if self.i >= len(self.arr):
            return None
        v = self.arr[self.i:self.i + 1]
        self.i += 1
        return {"input": v}


def quantize_dynamic_q(src, dst):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(src, dst, weight_type=QuantType.QInt8)
    return dst


def quantize_static_q(src, dst, n_calib=64):
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,
                                          QuantType, quantize_static)
    ds = _Calib(n_calib)

    class Reader(CalibrationDataReader):
        def get_next(self):
            return ds.get_next()

    quantize_static(src, dst, Reader(), quant_format=QuantFormat.QOperator,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=True, reduce_range=False)
    return dst


def make_session(path, threads=1):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def latency(sess, runs=50, warmup=8, size=SIZE):
    x = np.random.randn(1, 3, size, size).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"input": x})
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return {"mean_ms": round(float(ts.mean()), 2),
            "p50_ms": round(float(np.percentile(ts, 50)), 2),
            "p95_ms": round(float(np.percentile(ts, 95)), 2)}


def episode_accuracy(sess, episodes=100, n_way=5, k_shot=5, q_query=10, seed=4321,
                     calib="mv", n0=5.0):
    """用 ONNX 引擎算特征，再走与主实验一致的推理流程，衡量量化后的精度损失。"""
    ep = EpisodeData("test", n_way, k_shot, q_query, seed=seed, augment=False)
    iname = sess.get_inputs()[0].name
    accs = []
    for _ in range(episodes):
        s, sy, q, qy = ep.sample()
        zs = torch.from_numpy(sess.run(None, {iname: s.numpy().astype(np.float32)})[0])
        zq = torch.from_numpy(sess.run(None, {iname: q.numpy().astype(np.float32)})[0])
        # 端侧不保存全局统计量，收缩先验退化为纯 episode 统计
        zq = calibrate(zs, zq, None, None, n0, calib)
        p = prototypes(zs, sy, n_way)
        accs.append((proto_logits(zq, p).argmax(1) == qy).float().mean().item())
    a = np.array(accs)
    return {"acc": float(a.mean()), "std": float(a.std())}


def run(ckpt_path, tag="align_s0", episodes=100):
    os.makedirs(OUT, exist_ok=True)
    from .models import build_backbone
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_backbone(st["name"])
    model.load_state_dict(st["backbone"])
    model.eval()

    fp32 = export_onnx(model, os.path.join(OUT, "%s_fp32.onnx" % tag))
    dyn = quantize_dynamic_q(fp32, os.path.join(OUT, "%s_dyn.onnx" % tag))
    sta = quantize_static_q(fp32, os.path.join(OUT, "%s_static.onnx" % tag))

    res = {"params": int(sum(p.numel() for p in model.parameters())),
           "size_fp32_mb": file_mb(fp32),
           "size_dyn_mb": file_mb(dyn),
           "size_static_mb": file_mb(sta)}
    for name, path in (("fp32", fp32), ("dyn", dyn), ("static", sta)):
        sess = make_session(path)
        res[name] = {"latency": latency(sess),
                     "few_shot": episode_accuracy(sess, episodes=episodes)}
    res["speedup_dyn"] = round(res["fp32"]["latency"]["mean_ms"]
                               / res["dyn"]["latency"]["mean_ms"], 2)
    res["speedup_static"] = round(res["fp32"]["latency"]["mean_ms"]
                                  / res["static"]["latency"]["mean_ms"], 2)
    res["compression_dyn"] = round(res["size_fp32_mb"] / res["size_dyn_mb"], 2)
    res["compression_static"] = round(res["size_fp32_mb"] / res["size_static_mb"], 2)
    res["drop_dyn_pp"] = round((res["fp32"]["few_shot"]["acc"]
                                - res["dyn"]["few_shot"]["acc"]) * 100, 2)
    res["drop_static_pp"] = round((res["fp32"]["few_shot"]["acc"]
                                   - res["static"]["few_shot"]["acc"]) * 100, 2)
    with open(os.path.join(OUT, "edge.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    return res


if __name__ == "__main__":
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "ckpt",
                                                          "align_s0.pt")
    print(json.dumps(run(p), ensure_ascii=False, indent=1))
