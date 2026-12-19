# -*- coding: utf-8 -*-
"""诊断：校准到底该怎么「对」。

第一次实验里四种配置的准确率几乎相同（41.8 / 41.9 / 42.0 / 41.9），
这不是实现 bug，而是设计问题：原来的 calibrate 把「查询集」搬到「支持集」的
统计量上，可两者本来就同分布采样，25 个支持样本估出来的均值方差本身就是噪声，
把查询集搬过去等于用噪声换噪声，理论收益为 0。

真正存在的偏移是「基类 → 新类」：模型在 64 个基类上学到的特征分布，
与 20 个新类上的分布不重合（5.8 节量到的那个）。所以正确的做法是把每个
episode 的特征对齐回**基类坐标系**，而不是对齐到彼此。

本脚本在同一 checkpoint、同一批 episode 上比较几种对齐方式：

    none          不对齐（基线）
    to_support    查询 → 支持集统计量（原实现）
    whitening     支持+查询合并统计量做逐维白化（对称，只改度量）
    to_base       支持+查询 → 全局基类统计量（κ 收缩）
    to_base_mean  只对齐均值到基类
    to_base_hard  不收缩，硬对齐到基类统计量

    python scripts/diag_calib.py [--ckpt results/ckpt/plain_s0.pt] [--episodes 200]
"""

import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fsl.data import load_split  # noqa: E402
from fsl.eval import embed_episodes  # noqa: E402
from fsl.methods import proto_logits, prototypes  # noqa: E402
from fsl.models import build_backbone  # noqa: E402

EPS = 1e-6


# ----------------------------------------------------------------- 对齐变体
def _stats(z):
    return z.mean(0), z.var(0, unbiased=False)


def align(zs, zq, mu_g=None, var_g=None, n0=5.0, mode="none"):
    """返回 (zs', zq')：两种特征用同一个变换，除非另作说明。"""
    if mode == "none":
        return zs, zq

    if mode == "to_support":
        # 原实现：只动查询集，把它搬到支持集的统计量上
        n_s = zs.shape[0]
        kappa = n0 / (n0 + n_s)
        mu_s, var_s = _stats(zs)
        mu_c = (1 - kappa) * mu_s + kappa * mu_g if mu_g is not None else mu_s
        var_c = (1 - kappa) * var_s + kappa * var_g if var_g is not None else var_s
        mu_q, var_q = _stats(zq)
        zq2 = (zq - mu_q) / (var_q + EPS).sqrt() * (var_c + EPS).sqrt() + mu_c
        return zs, zq2

    # 以下几种都作用于「支持+查询」，属于同一个仿射变换，
    # 因此类别之间的相对位置不被破坏，改的是坐标系与度量
    z = torch.cat([zs, zq], 0)
    mu_e, var_e = _stats(z)
    n_e = z.shape[0]
    kappa = n0 / (n0 + n_e)

    if mode == "whitening":
        sd = (var_e + EPS).sqrt()
        z2 = (z - mu_e) / sd
    elif mode == "to_base":
        if mu_g is None or var_g is None:
            return zs, zq
        sd_e = (var_e + EPS).sqrt()
        sd_g = (var_g + EPS).sqrt()
        mu_c = (1 - kappa) * mu_e + kappa * mu_g          # 收缩估计
        sd_c = (1 - kappa) * sd_e + kappa * sd_g
        z2 = (z - mu_e) / sd_e * sd_c + mu_c
    elif mode == "to_base_mean":
        if mu_g is None:
            return zs, zq
        mu_c = (1 - kappa) * mu_e + kappa * mu_g
        z2 = z - mu_e + mu_c
    elif mode == "to_base_hard":
        if mu_g is None or var_g is None:
            return zs, zq
        z2 = (z - mu_e) / (var_e + EPS).sqrt() * (var_g + EPS).sqrt() + mu_g
    else:
        raise ValueError(mode)
    return z2[:zs.shape[0]], z2[zs.shape[0]:]


# ----------------------------------------------------------------- 打分
def cov_whitener(cov, eps=1e-3):
    """Σ^{-1/2}：把全局协方差白化成单位阵，得到马氏度量下的坐标。"""
    cov = 0.5 * (cov + cov.t())
    lam, vec = torch.linalg.eigh(cov)
    lam = lam.clamp_min(eps)
    return vec @ torch.diag(lam.rsqrt()) @ vec.t()


@torch.no_grad()
def score(feats, mode, mu_g=None, var_g=None, n0=5.0, scale=10.0, n_way=5,
          alpha=0.1, W=None):
    """mode 除了 align() 支持的那些，还支持三种「动度量」的变体。"""
    accs = []
    for zs, sy, zq, qy in feats:
        if mode == "l2":
            a = torch.nn.functional.normalize(zs, dim=1)
            b = torch.nn.functional.normalize(zq, dim=1)
            p = prototypes(a, sy, n_way)
            logits = proto_logits(b, p, scale)
        elif mode == "cosine":
            a = torch.nn.functional.normalize(zs, dim=1)
            b = torch.nn.functional.normalize(zq, dim=1)
            p = torch.nn.functional.normalize(prototypes(a, sy, n_way), dim=1)
            logits = scale * (b @ p.t())
        elif mode == "cov_base":
            if W is None:
                raise ValueError("cov_base 需要先算 W")
            mu_e = torch.cat([zs, zq], 0).mean(0)
            a = (zs - mu_e) @ W
            b = (zq - mu_e) @ W
            p = prototypes(a, sy, n_way)
            logits = proto_logits(b, p, scale)
        else:
            # proto_shrink 只在原型上动手，特征本身不对齐
            a, b = align(zs, zq, mu_g, var_g, n0,
                         "none" if mode.startswith("proto_shrink") else mode)
            p = prototypes(a, sy, n_way)
            if mode.startswith("proto_shrink"):
                # 原型向 episode 均值收缩：少信支持集的采样噪声
                mu_e = torch.cat([a, b], 0).mean(0)
                p = (1 - alpha) * p + alpha * mu_e
            logits = proto_logits(b, p, scale)
        accs.append((logits.argmax(1) == qy).float().mean().item())
    t = torch.tensor(accs)
    ci = 1.96 * t.std(unbiased=True).item() / (len(t) ** 0.5)
    return float(t.mean()), float(ci)


def base_cov(net, split="val", n=2000, seed=0):
    """从基类图像现估全局协方差（checkpoint 里只存了均值与逐维方差）。"""
    import numpy as np
    x, _ = load_split(split)
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(x), min(n, len(x)), replace=False)
    t = torch.from_numpy(np.asarray(x[idx])).permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    t = ((t - mean) / std).contiguous(memory_format=torch.channels_last)
    feats = []
    with torch.no_grad():
        for i in range(0, len(t), 256):
            feats.append(net(t[i:i + 256]))
    z = torch.cat(feats, 0)
    return torch.cov(z.t())


@torch.no_grad()
def embed_tta(net, split="test", n_way=5, k_shot=5, q_query=10, episodes=150, seed=4242):
    """带水平翻转的 TTA：每个样本前向两次取平均。"""
    from fsl.data import EpisodeData
    ep = EpisodeData(split, n_way, k_shot, q_query, seed=seed, augment=False)
    out = []
    for _ in range(episodes):
        s_, sy, q_, qy = ep.sample()
        s_ = s_.contiguous(memory_format=torch.channels_last)
        q_ = q_.contiguous(memory_format=torch.channels_last)
        zs = (net(s_) + net(torch.flip(s_, dims=[3]))) / 2
        zq = (net(q_) + net(torch.flip(q_, dims=[3]))) / 2
        out.append((zs, sy, zq, qy))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "results", "ckpt", "plain_s0.pt"))
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--split", default="test")
    ap.add_argument("--refresh", action="store_true", help="忽略特征缓存重新编码")
    args = ap.parse_args()

    if not os.path.exists(args.ckpt):
        raise SystemExit("找不到 checkpoint：%s" % args.ckpt)
    st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net = build_backbone(st["name"])
    net.load_state_dict(st["backbone"])
    net.eval()
    net = net.to(memory_format=torch.channels_last)
    torch.set_num_threads(4)          # 16 线程在 84×84 小图上反而抢内存
    mu_g, var_g = st.get("mu_g"), st.get("var_g")

    print("checkpoint %s（%s）" % (os.path.relpath(args.ckpt, ROOT), st["name"]))
    print("全局统计量：%s" % ("有" if mu_g is not None else "无"))
    # 特征缓存：同一个 checkpoint + 同一批 episode 只编码一次，
    # 之后无论重跑多少次都秒开（这一轮被 SIGTERM 杀过两次，白等了十几分钟）
    cache = os.path.join(ROOT, "results", "_feats_%s_%d_%d.pt"
                         % (st["name"], args.episodes, 4242))
    if os.path.exists(cache) and not args.refresh:
        feats = torch.load(cache, map_location="cpu", weights_only=False)
        print("从缓存载入 %d 个回合：%s" % (len(feats), os.path.basename(cache)))
    else:
        feats = embed_episodes(net, args.split, 5, 5, 10, args.episodes, seed=4242)
        torch.save(feats, cache)
        print("已编码 %d 个 5-way 5-shot 回合（已缓存）\n" % len(feats))

    # 全局协方差：checkpoint 没存，就用基类特征现估一份（只用一次前向，很快）
    W = None
    if st.get("cov_g") is not None:
        W = cov_whitener(st["cov_g"])
    else:
        print("checkpoint 未存协方差，从验证集基类图像现估…")
        W = cov_whitener(base_cov(net))
    modes = ["none", "to_support", "whitening", "to_base", "to_base_mean",
             "to_base_hard", "cosine"] + (["cov_base"] if W is not None else [])
    print("%-14s %8s %8s %10s" % ("variant", "acc", "±95%CI", "vs none"))
    base = None
    rows = {}
    out = os.path.join(ROOT, "results", "diag_calib.json")

    def dump():
        # 每测完一档就落盘：这个脚本已经被 SIGTERM 杀过两次，
        # 之前是全部跑完才写，结果一次白跑十几分钟
        old = {}
        if os.path.exists(out):                 # 别把 eval_tta.py 写进来的 tta 冲掉
            with open(out, encoding="utf-8") as f:
                old = (json.load(f).get("variants") or {})
        merged = dict(old)
        merged.update(rows)
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"ckpt": os.path.relpath(args.ckpt, ROOT), "episodes": len(feats),
                       "seed": 4242, "variants": merged}, f, ensure_ascii=False, indent=1)

    for m in modes:
        acc, ci = score(feats, m, mu_g, var_g, 5.0, W=W)
        if m == "none":
            base = acc
        rows[m] = {"acc": round(acc, 4), "ci95": round(ci, 4),
                   "delta_pp": round((acc - base) * 100, 2) if base else 0.0}
        dump()
        print("%-14s %7.2f%% %7.2f %+9.2f pp"
              % (m, acc * 100, ci * 100, rows[m]["delta_pp"]))

    # 原型收缩：α 越大越不信支持集
    print("\n原型收缩（向 episode 均值，α）：")
    for alpha in (0.0, 0.1, 0.2, 0.35):
        acc, ci = score(feats, "proto_shrink", mu_g, var_g, 5.0, alpha=alpha)
        rows["proto_shrink_%g" % alpha] = {"acc": round(acc, 4), "ci95": round(ci, 4),
                                           "delta_pp": round((acc - base) * 100, 2)}
        dump()
        print("  α=%-5g %7.2f%% ±%.2f  %+.2f pp" % (alpha, acc * 100, ci * 100,
                                                    (acc - base) * 100))

    # n0 敏感性：to_base 在几个收缩强度下表现如何
    print("\n收缩强度敏感性（to_base）：")
    for n0 in (1.0, 5.0, 20.0, 100.0):
        acc, ci = score(feats, "to_base", mu_g, var_g, n0)
        rows["to_base_n0_%g" % n0] = {"acc": round(acc, 4), "ci95": round(ci, 4),
                                      "delta_pp": round((acc - base) * 100, 2)}
        dump()
        print("  n0=%-6g %7.2f%% ±%.2f  %+.2f pp" % (n0, acc * 100, ci * 100,
                                                     (acc - base) * 100))

    dump()
    print("\n写出 %s" % os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
