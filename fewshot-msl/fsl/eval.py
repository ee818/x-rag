# -*- coding: utf-8 -*-
"""评测：episode 精度（含 95% 置信区间）、特征分布漂移度量。

评测被拆成「编码」与「打分」两步：同一个 checkpoint 上比较多种推理配置时，
episode 的特征只算一遍，然后反复打分。这让 E1–E4、E12 这类纯推理消融
快 4～7 倍，而且保证各配置看到的确实是同一批 episode。
"""

import numpy as np
import torch

from .data import EpisodeData, load_split
from .methods import calibrate, drift_stats, proto_logits, prototypes, refine_protos

DEFAULT_CFG = {"calib": "none", "n0": 5.0, "apr": 0, "beta": 0.6, "thresh": 0.0,
               "scale": 10.0}


def cfg_of(**kw):
    c = dict(DEFAULT_CFG)
    c.update(kw)
    return c


def _merge(cfg):
    m = dict(DEFAULT_CFG)
    m.update(cfg or {})          # 允许只指定关心的键，其余走默认
    return m


@torch.no_grad()
def embed_episodes(model, split, n_way=5, k_shot=5, q_query=10, episodes=200,
                   seed=0, device=None):
    """把 episodes 个回合的支持/查询特征一次性算出来，供后面的打分复用。"""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    ep = EpisodeData(split, n_way, k_shot, q_query, seed=seed, augment=False)
    out = []
    for _ in range(episodes):
        s, sy, q, qy = ep.sample()
        s = s.to(device).contiguous(memory_format=torch.channels_last)
        q = q.to(device).contiguous(memory_format=torch.channels_last)
        out.append((model(s), sy.to(device), model(q), qy.to(device)))
    return out


def score_episodes(feats, cfg=None, mu_g=None, var_g=None, return_drift=False,
                   n_way=5):
    """在已编码的特征上跑某个推理配置，返回精度统计。"""
    cfg = _merge(cfg)
    accs, shifts, ratios = [], [], []
    for zs, sy, zq, qy in feats:
        if return_drift:
            sh, rt = drift_stats(zs, zq)
            shifts.append(sh)
            ratios.append(rt)
        zq_used = calibrate(zs, zq, mu_g, var_g, cfg["n0"], cfg["calib"])
        p = prototypes(zs, sy, n_way)
        if cfg.get("apr", 0) > 0:
            p = refine_protos(zs, sy, zq_used, p, cfg["apr"], cfg["beta"],
                              cfg["scale"], cfg["thresh"])
        logits = proto_logits(zq_used, p, cfg["scale"])
        accs.append((logits.argmax(1) == qy).float().mean().item())

    a = np.array(accs)
    out = {"acc": float(a.mean()), "std": float(a.std()),
           "ci95": float(1.96 * a.std(ddof=1) / np.sqrt(len(a))),
           "n": int(len(a)), "accs": [round(float(v), 4) for v in a]}
    if return_drift:
        out["drift_shift"] = float(np.mean(shifts))
        out["drift_ratio"] = float(np.mean(ratios))
    return out


def evaluate(model, split, n_way=5, k_shot=5, q_query=10, episodes=200, seed=0,
             device=None, cfg=None, mu_g=None, var_g=None, return_drift=False):
    feats = embed_episodes(model, split, n_way, k_shot, q_query, episodes, seed, device)
    return score_episodes(feats, cfg, mu_g, var_g, return_drift, n_way)


def evaluate_multi(model, split, cfgs, n_way=5, k_shot=5, q_query=10, episodes=200,
                   seed=0, device=None, mu_g=None, var_g=None, return_drift=True):
    """同一批 episode 上依次评估多个配置（特征只算一次）。"""
    feats = embed_episodes(model, split, n_way, k_shot, q_query, episodes, seed, device)
    return [score_episodes(feats, c, mu_g, var_g, return_drift, n_way) for c in cfgs]


@torch.no_grad()
def embed_split(model, split, device=None, batch=256, max_per_class=None):
    """把一个 split 全部编码，返回 (特征, 标签)。max_per_class 用于控制成本。"""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    x, y = load_split(split)
    if max_per_class:
        keep = []
        for c in np.unique(y):
            idx = np.where(y == c)[0][:max_per_class]
            keep.append(idx)
        keep = np.concatenate(keep)
        x, y = x[keep], y[keep]
    feats = []
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(np.asarray(x[i:i + batch])).permute(0, 3, 1, 2).float() / 255.0
        feats.append(model(((xb - mean) / std).to(device)).cpu())
    return torch.cat(feats).numpy(), y


def frechet_diag(fa, fb):
    """对角高斯近似的 Fréchet 距离：||Δμ||² + ||Δσ||²，按维度平均。"""
    ma, mb = fa.mean(0), fb.mean(0)
    sa, sb = fa.std(0), fb.std(0)
    d = ((ma - mb) ** 2).mean() + ((sa - sb) ** 2).mean()
    return float(d), float(np.abs(ma - mb).mean()), float((sa / (sb + 1e-6)).mean())


def drift_report(model, device=None, per_class=60):
    """训练类（base）与新类（novel）特征分布的整体漂移。

    除了标量指标，还把逐维均值/标准差存下来，报告里的漂移图直接用它画。
    """
    fb, _ = embed_split(model, "train", device, max_per_class=per_class)
    fn, _ = embed_split(model, "test", device, max_per_class=per_class)
    d2, mshift, srat = frechet_diag(fb, fn)
    return {"frechet": d2, "mean_shift": mshift, "std_ratio": srat,
            "n_base": int(len(fb)), "n_novel": int(len(fn)),
            "dim": int(fb.shape[1]),
            "mu_base": [round(float(v), 4) for v in fb.mean(0)],
            "mu_novel": [round(float(v), 4) for v in fn.mean(0)],
            "sd_base": [round(float(v), 4) for v in fb.std(0)],
            "sd_novel": [round(float(v), 4) for v in fn.std(0)]}
