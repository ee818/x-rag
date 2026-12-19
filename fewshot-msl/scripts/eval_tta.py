# -*- coding: utf-8 -*-
"""在**同一个** checkpoint 上比较「翻转 TTA」及其与校准的组合。

背景：统计量校准在本文协议下几乎恒等（见 5.3 节的诊断），但推理期还有一件
便宜的事没试——对每个样本做水平翻转，两次前向取平均。它降低的是特征的
采样噪声与增强不一致，而不是分布偏移，因此和校准是两回事。

    python scripts/eval_tta.py [--episodes 200]
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fsl.data import EpisodeData  # noqa: E402
from fsl.eval import score_episodes  # noqa: E402
from fsl.models import build_backbone  # noqa: E402

RES = os.path.join(ROOT, "results", "results.json")
CKPT = os.path.join(ROOT, "results", "ckpt", "plain_s0.pt")

ROWS = [
    ("基线（无 TTA）", dict(calib="none", apr=0), False),
    ("+翻转 TTA", dict(calib="none", apr=0), True),
    ("+TTA +FMVC 均值+方差", dict(calib="mv", apr=0), True),
    ("+TTA +FMVC +APR", dict(calib="mv", apr=2), True),
]


@torch.no_grad()
def embed(net, episodes=200, n_way=5, k_shot=5, q_query=10, seed=777, tta=False):
    ep = EpisodeData("test", n_way, k_shot, q_query, seed=seed, augment=False)
    out = []
    for _ in range(episodes):
        s, sy, q, qy = ep.sample()
        s = s.contiguous(memory_format=torch.channels_last)
        q = q.contiguous(memory_format=torch.channels_last)
        if tta:
            zs = (net(s) + net(torch.flip(s, dims=[3]))) / 2
            zq = (net(q) + net(torch.flip(q, dims=[3]))) / 2
        else:
            zs, zq = net(s), net(q)
        out.append((zs, sy, zq, qy))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    torch.set_num_threads(4)          # 小图上多线程反而容易把内存顶爆
    st = torch.load(CKPT, map_location="cpu", weights_only=False)
    net = build_backbone(st["name"])
    net.load_state_dict(st["backbone"])
    net.eval()
    net = net.to(memory_format=torch.channels_last)

    print("同一 checkpoint、同一批 %d 个回合（seed=%d），只改推理方式："
          % (args.episodes, args.seed))
    feats = {False: embed(net, args.episodes, seed=args.seed, tta=False),
             True: embed(net, args.episodes, seed=args.seed, tta=True)}

    rows, base = [], None
    for tag, cfg, tta in ROWS:
        r = score_episodes(feats[tta], cfg, st.get("mu_g"), st.get("var_g"))
        if base is None:
            base = r["acc"]
        rows.append({"tag": tag, "acc_mean": r["acc"], "acc_std": r["std"],
                     "ci95": r["ci95"], "n": r["n"], "tta": tta,
                     "gain_pp": round((r["acc"] - base) * 100, 2)})
        print("  %-22s %.2f%% ± %.2f  (CI ±%.2f, %+.2f pp)"
              % (tag, r["acc"] * 100, r["std"] * 100, r["ci95"] * 100,
                 rows[-1]["gain_pp"]))

    with open(RES, encoding="utf-8") as f:
        R = json.load(f)
    R["experiments"]["infer_tta"] = rows
    with open(RES, "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1)
    # 同步一份到诊断文件，供图 5-2 与正文取数（同一批 episode，可直接比较）
    dp = os.path.join(ROOT, "results", "diag_calib.json")
    if os.path.exists(dp):
        with open(dp, encoding="utf-8") as f:
            DG = json.load(f)
        base_row = next(r for r in rows if not r["tta"] and r["tag"].startswith("基线"))
        tta_row = next(r for r in rows if r["tta"])
        DG.setdefault("variants", {})["none"] = {"acc": base_row["acc_mean"],
                                                 "ci95": base_row["ci95"],
                                                 "delta_pp": 0.0}
        DG["variants"]["tta"] = {"acc": tta_row["acc_mean"], "ci95": tta_row["ci95"],
                                 "delta_pp": tta_row["gain_pp"]}
        DG["episodes"] = args.episodes
        with open(dp, "w", encoding="utf-8") as f:
            json.dump(DG, f, ensure_ascii=False, indent=1)
        print("已同步 TTA 到 diag_calib.json")
    print("已写入 experiments.infer_tta")


if __name__ == "__main__":
    main()
