# -*- coding: utf-8 -*-
"""全部实验：主对比、推理侧消融、shot 扫描、骨干规模、端侧量化。

用法：
    python -m fsl.bench                    # 全量（CPU 约 50 分钟）
    python -m fsl.bench --quick            # 冒烟
    python -m fsl.bench --only e1 e6       # 只跑指定实验

结果写 results/results.json；图表、报告、PPT、讲稿都只从这份文件取数。
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import class_split_summary, prepare
from .eval import cfg_of, drift_report, evaluate, evaluate_multi
from .methods import proto_logits, prototypes
from .models import build_backbone, count_params
from .train import eval_maml, get_device, train_maml, train_proto

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
CKPT = os.path.join(RES, "ckpt")
os.makedirs(CKPT, exist_ok=True)

N_WAY, K_SHOT, Q_QUERY = 5, 5, 10
EVAL_EPISODES = 200          # 200 回合的 95% CI 约 ±1.1 pp
SWEEP_EPISODES = 150         # 扫描类实验降一档，换取更多配置点
ALL = ["e1", "e5", "e6", "e7", "e8", "e10", "e11", "e12"]


def log(msg):
    print(msg, flush=True)


def save(state, name):
    path = os.path.join(CKPT, name + ".pt")
    torch.save(state, path)
    return path


def load_backbone(path, device):
    st = torch.load(path, map_location=device, weights_only=False)
    m = build_backbone(st["name"]).to(device)
    m.load_state_dict(st["backbone"])
    if device.type == "cpu":
        m = m.to(memory_format=torch.channels_last)
    m.eval()
    return m, st


def probe_costs(dev, rounds=2):
    """量各骨干单步训练耗时（只跑几步，不训练），用来说明「换更大骨干要多花多少」。"""
    from .data import EpisodeData
    ep = EpisodeData("train", N_WAY, K_SHOT, Q_QUERY, seed=1234, augment=True)
    out = {}
    for bb in ("resnet12_tiny", "resnet12_lite", "resnet12"):
        m = build_backbone(bb).to(dev)
        if dev.type == "cpu":
            m = m.to(memory_format=torch.channels_last)
        opt = torch.optim.Adam(m.parameters(), 1e-3)
        ts = []
        t0 = time.time()
        for i in range(rounds + 1):
            s, sy, q, qy = ep.sample()
            s = s.to(dev).contiguous(memory_format=torch.channels_last)
            q = q.to(dev).contiguous(memory_format=torch.channels_last)
            zs, zq = m(s), m(q)
            loss = F.cross_entropy(proto_logits(zq, prototypes(zs, sy, N_WAY)), qy.to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if i:
                ts.append(time.time() - t0)
            t0 = time.time()
        out[bb] = {"params": count_params(m), "sec_per_step": round(float(np.mean(ts)), 3)}
        log("    成本探针 %-14s %8d 参数  %.3f s/步"
            % (bb, out[bb]["params"], out[bb]["sec_per_step"]))
        del m
    return out


def train_main(seeds, epochs, episodes, align, tag, backbone="resnet12_lite"):
    recs, paths = [], []
    for sd in seeds:
        t0 = time.time()
        log("  [训练 %s seed=%d] %s  epochs=%d × %d 回合  align=%.2f"
            % (tag, sd, backbone, epochs, episodes, align))
        model, state, curve = train_proto(backbone=backbone, epochs=epochs,
                                          episodes=episodes, align=align, seed=sd, log=log)
        paths.append(save(state, "%s_s%d" % (tag, sd)))
        recs.append({"seed": sd, "curve": curve, "params": state["meta"]["params"],
                     "seconds": round(time.time() - t0, 1),
                     "ckpt": os.path.basename(paths[-1])})
        del model
    return recs, paths


def run_cfgs(paths, cfgs, split="test", episodes=EVAL_EPISODES, seed=777,
             return_drift=True):
    """在若干 checkpoint 上跑同一组配置，返回按 tag 汇总的记录。"""
    device = get_device()
    acc = {}
    for path in paths:
        model, st = load_backbone(path, device)
        res = evaluate_multi(model, split, [c for _, c in cfgs], N_WAY, K_SHOT, Q_QUERY,
                             episodes, seed=seed, device=device,
                             mu_g=st["mu_g"], var_g=st["var_g"],
                             return_drift=return_drift)
        for (name, _), r in zip(cfgs, res):
            acc.setdefault(name, []).append(r)
            log("    %-24s %.2f%% ± %.2f  (CI ±%.2f, 均值偏移 %.3f)"
                % (name, r["acc"] * 100, r["std"] * 100, r["ci95"] * 100,
                   r.get("drift_shift", 0)))
        del model

    out = []
    for name, rs in acc.items():
        a = [x["acc"] for x in rs]
        out.append({"tag": name,
                    "acc_mean": float(np.mean(a)),
                    "acc_std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
                    "ci95": float(np.mean([x["ci95"] for x in rs])),
                    "episode_std": float(np.mean([x["std"] for x in rs])),
                    "n_episodes": rs[0]["n"],
                    "n_checkpoints": len(rs),
                    "drift_shift": float(np.mean([x["drift_shift"] for x in rs])),
                    "drift_ratio": float(np.mean([x["drift_ratio"] for x in rs]))})
    out.sort(key=lambda r: -r["acc_mean"])
    return out


def write_json(R):
    out = os.path.join(RES, "results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1)
    return out


CFG_BASE = ("ProtoNet（基线）", cfg_of())
CFG_MEAN = ("+FMVC 均值", cfg_of(calib="mean"))
CFG_MV = ("+FMVC 均值+方差", cfg_of(calib="mv"))
CFG_APR = ("+原型自适应更新", cfg_of(apr=2))
CFG_FULL = ("全量（本文）", cfg_of(calib="mv", apr=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=55)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES)
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.episodes, args.seeds, args.eval_episodes = 1, 2, 1, 12

    dev = get_device()
    log("设备 %s，torch %s，线程 %d" % (dev, torch.__version__, torch.get_num_threads()))
    prepare()
    log("数据 %s" % class_split_summary())

    t0 = time.time()
    R = {"meta": {"dataset": "mini-ImageNet 84×84（100 类，64/16/20 划分）",
                  "source": "HuggingFace 镜像 GATE-engine/mini_imagenet（parquet）",
                  "device": str(dev), "torch": torch.__version__,
                  "n_way": N_WAY, "k_shot": K_SHOT, "q_query": Q_QUERY,
                  "eval_episodes": args.eval_episodes,
                  "sweep_episodes": min(SWEEP_EPISODES, args.eval_episodes),
                  "epochs": args.epochs, "episodes_per_epoch": args.episodes,
                  "n_train_episodes": args.epochs * args.episodes,
                  "n_seeds": args.seeds,
                  "backbone_lite": "ResNet12 24/56/112/224",
                  "backbone_tiny": "ResNet12 16/40/80/160",
                  "backbone_full": "ResNet12 64/160/320/640",
                  "backbone_lite_params": count_params(build_backbone("resnet12_lite")),
                  "backbone_tiny_params": count_params(build_backbone("resnet12_tiny")),
                  "backbone_full_params": count_params(build_backbone("resnet12")),
                  "feat_dim": build_backbone("resnet12_lite").out_dim},
         "experiments": {}}
    E = R["experiments"]
    only = set(args.only or ALL)
    seeds = list(range(args.seeds))
    sw = min(SWEEP_EPISODES, args.eval_episodes)

    plain_paths, align_paths = [], []
    if only & {"e1", "e8", "e11", "e12"}:
        recs, plain_paths = train_main(seeds, args.epochs, args.episodes, 0.0, "plain")
        E["train_plain"] = recs
        write_json(R)
    if only & {"e5", "e6", "e8", "e11", "e12"}:
        recs, align_paths = train_main(seeds, args.epochs, args.episodes, 0.1, "align")
        E["train_align"] = recs
        write_json(R)

    if "e1" in only and plain_paths:
        log("  [E1–E4] 推理侧消融（同一 checkpoint，特征只算一遍）")
        E["inference_ablation"] = run_cfgs(plain_paths,
                                           [CFG_BASE, CFG_MEAN, CFG_MV, CFG_APR],
                                           episodes=args.eval_episodes)
        write_json(R)

    if only & {"e5", "e6"} and align_paths:
        log("  [E5–E6] 训练侧分布对齐正则 + 全量方案")
        rows = run_cfgs(align_paths, [("+分布对齐正则", cfg_of()), CFG_FULL],
                        episodes=args.eval_episodes)
        E["align_only"] = [r for r in rows if r["tag"] == "+分布对齐正则"]
        E["full"] = [r for r in rows if r["tag"] == "全量（本文）"]
        write_json(R)

    if "e7" in only:
        log("  [E7] FOMAML（Conv4 主干，同回合数预算）")
        recs = []
        for sd in seeds[:1]:
            net, state, curve = train_maml(epochs=args.epochs,
                                           episodes=max(20, args.episodes // 2),
                                           seed=sd, log=log)
            save(state, "maml_s%d" % sd)
            r = eval_maml(net, "test", N_WAY, K_SHOT, Q_QUERY, args.eval_episodes,
                          0.1, 5, seed=888, device=dev)
            recs.append({"tag": "FOMAML", "acc_mean": r["acc"], "acc_std": r["std"],
                         "ci95": r["ci95"], "episode_std": r["std"],
                         "n_episodes": r["n"], "curve": curve,
                         "params": state["meta"]["params"],
                         "n_train_episodes": args.epochs * max(20, args.episodes // 2)})
            log("    FOMAML %.2f%% ± %.2f" % (r["acc"] * 100, r["std"] * 100))
        E["maml"] = recs
        write_json(R)

    if "e8" in only and plain_paths and align_paths:
        log("  [E8] shot 扫描 1/5/10")
        rows = []
        for shot in (1, 5, 10):
            for name, paths, cfg in (("基线", plain_paths[:1], cfg_of()),
                                     ("本文", align_paths[:1], cfg_of(calib="mv", apr=2))):
                model, st = load_backbone(paths[0], dev)
                r = evaluate(model, "test", N_WAY, shot, Q_QUERY, sw, seed=999,
                             device=dev, cfg=cfg, mu_g=st["mu_g"], var_g=st["var_g"])
                rows.append({"k_shot": shot, "method": name, "acc_mean": r["acc"],
                             "acc_std": r["std"], "ci95": r["ci95"], "n": r["n"]})
                log("    %2d-shot %-4s %.2f%% ± %.2f" % (shot, name, r["acc"] * 100,
                                                         r["std"] * 100))
                del model
        E["shots"] = rows
        write_json(R)

    if "e10" in only:
        log("  [E10] 骨干规模：tiny 0.91M(16/40/80/160) vs lite 1.79M(24/56/112/224)")
        ep10, eps10 = max(2, args.epochs // 2), max(20, args.episodes // 2)
        E["backbone"] = {"rows": [], "cost": probe_costs(dev),
                         "epochs_used": ep10, "episodes_used": eps10}
        for bb, name in (("resnet12_tiny", "tiny"), ("resnet12_lite", "lite")):
            model, state, _ = train_proto(backbone=bb, epochs=ep10, episodes=eps10,
                                          seed=0, align=0.1, log=log)
            save(state, "%s_s0" % bb)
            res = evaluate_multi(model, "test", [cfg_of(), cfg_of(calib="mv", apr=2)],
                                 N_WAY, K_SHOT, Q_QUERY, sw, seed=555, device=dev,
                                 mu_g=state["mu_g"], var_g=state["var_g"],
                                 return_drift=False)
            for tag, r in zip(("基线", "本文"), res):
                E["backbone"]["rows"].append({"backbone": name,
                                              "params": state["meta"]["params"],
                                              "tag": tag, "acc_mean": r["acc"],
                                              "acc_std": r["std"], "ci95": r["ci95"]})
                log("    %-5s %-4s %.2f%%" % (name, tag, r["acc"] * 100))
            del model
        write_json(R)

    if "e12" in only and align_paths:
        log("  [E12] 校准强度 n₀ 与自适应迭代轮数")
        model, st = load_backbone(align_paths[0], dev)
        rows = []
        n0_vals = (1.0, 5.0, 20.0)
        n0_cfgs = [cfg_of(calib="mv", n0=v, apr=2) for v in n0_vals]
        for v, r in zip(n0_vals,
                        evaluate_multi(model, "test", n0_cfgs, N_WAY, K_SHOT, Q_QUERY,
                                       sw, seed=321, device=dev,
                                       mu_g=st["mu_g"], var_g=st["var_g"],
                                       return_drift=False)):
            rows.append({"kind": "n0", "value": v, "acc_mean": r["acc"],
                         "acc_std": r["std"], "ci95": r["ci95"]})
            log("    n0=%-5.1f %.2f%%" % (v, r["acc"] * 100))
        apr_vals = (0, 1, 2, 4)
        apr_cfgs = [cfg_of(calib="mv", apr=v) for v in apr_vals]
        for v, r in zip(apr_vals,
                        evaluate_multi(model, "test", apr_cfgs, N_WAY, K_SHOT, Q_QUERY,
                                       sw, seed=322, device=dev,
                                       mu_g=st["mu_g"], var_g=st["var_g"],
                                       return_drift=False)):
            rows.append({"kind": "apr", "value": v, "acc_mean": r["acc"],
                         "acc_std": r["std"], "ci95": r["ci95"]})
            log("    APR 迭代 %d  %.2f%%" % (v, r["acc"] * 100))
        E["hyper"] = rows
        del model
        write_json(R)

    if plain_paths:
        log("  [drift] 基类 vs 新类的特征分布")
        model, _ = load_backbone(plain_paths[0], dev)
        E["drift"] = drift_report(model, dev, per_class=40)
        log("    Fréchet %.3f，均值偏移 %.3f，尺度比 %.3f"
            % (E["drift"]["frechet"], E["drift"]["mean_shift"], E["drift"]["std_ratio"]))
        del model
        write_json(R)

    if "e11" in only and align_paths:
        log("  [E11] 端侧量化（ONNX → 动态 int8）")
        from .quant import run as quant_run
        E["edge"] = quant_run(align_paths[0], tag="align_s0",
                              episodes=max(40, args.eval_episodes // 3))
        e = E["edge"]
        log("    fp32 %.2f ms / %.2f MB" % (e["fp32"]["latency"]["mean_ms"],
                                           e["size_fp32_mb"]))
        log("    动态 int8 %.2f ms / %.2f MB（加速 %.2f×，精度 %+.2f pp）"
            % (e["dyn"]["latency"]["mean_ms"], e["size_dyn_mb"],
               e["speedup_dyn"], -e["drop_dyn_pp"]))
        log("    静态 int8 %.2f ms / %.2f MB（加速 %.2f×，精度 %+.2f pp）"
            % (e["static"]["latency"]["mean_ms"], e["size_static_mb"],
               e["speedup_static"], -e["drop_static_pp"]))
        write_json(R)

    R["meta"]["total_seconds"] = round(time.time() - t0, 1)
    out = write_json(R)
    log("写出 %s（%.1f 分钟）" % (out, R["meta"]["total_seconds"] / 60))


if __name__ == "__main__":
    main()
