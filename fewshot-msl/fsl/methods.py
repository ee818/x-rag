# -*- coding: utf-8 -*-
"""方法层：原型分类、特征均值-方差校准（FMVC）、原型自适应更新（APR）、分布对齐正则。

记号：Zs/ys 为 support 特征与标签，Zq 为 query 特征，p_c 为第 c 类原型。
"""

import torch
import torch.nn.functional as F

EPS = 1e-6


# --------------------------------------------------------------------------- 原型
def prototypes(z, y, n_way):
    """按类求均值。z: (N, D) → (n_way, D)"""
    d = z.shape[1]
    out = z.new_zeros(n_way, d)
    for c in range(n_way):
        m = y == c
        out[c] = z[m].mean(0) if m.any() else 0.0
    return out


def proto_logits(zq, protos, scale=10.0):
    """负欧氏距离当 logits。scale 只影响 softmax 陡峭程度，不改变 argmax。"""
    d2 = torch.cdist(zq, protos) ** 2
    return -scale * d2 / zq.shape[1]


# ------------------------------------------------------- 特征均值-方差校准 FMVC
def calibrate(zs, zq, mu_g=None, var_g=None, n0=5.0, mode="mv"):
    """把 query 特征的一阶/二阶统计量对齐到 support（与全局先验做收缩）。

    小样本下 support 只有几十个样本，直接用它估的方差噪声很大，所以用
    κ = n0/(n0+n_s) 把 support 统计量与训练集上的全局统计量做加权收缩。
    mode: "none" 关闭 / "mean" 只校准均值 / "mv" 均值+方差
    """
    if mode == "none":
        return zq
    n_s = zs.shape[0]
    kappa = n0 / (n0 + n_s)
    mu_s, var_s = zs.mean(0), zs.var(0, unbiased=False)
    # 均值与方差的先验分开判断：端侧部署时不保存全局统计量，两者都可能为 None
    mu_c = (1 - kappa) * mu_s + kappa * mu_g.to(zs.device) if mu_g is not None else mu_s
    var_c = ((1 - kappa) * var_s + kappa * var_g.to(zs.device)
             if var_g is not None else var_s)
    mu_q, var_q = zq.mean(0), zq.var(0, unbiased=False)
    # 先把 query 标准化（去掉它自己的偏移），再搬到校准后的分布上
    z = (zq - mu_q) / (var_q + EPS).sqrt()
    if mode == "mean":
        return z * (var_q + EPS).sqrt() + mu_c
    return z * (var_c + EPS).sqrt() + mu_c


def drift_stats(zs, zq):
    """support 与 query 的分布差异：均值平移（按全局尺度归一）与方差比。"""
    mu_s, var_s = zs.mean(0), zs.var(0, unbiased=False)
    mu_q, var_q = zq.mean(0), zq.var(0, unbiased=False)
    shift = ((mu_q - mu_s).abs() / (var_s + EPS).sqrt()).mean().item()
    ratio = (var_q / (var_s + EPS)).mean().item()
    return shift, ratio


# --------------------------------------------------------------- 原型自适应更新
def refine_protos(zs, ys, zq, protos0, iters=2, beta=0.6, scale=10.0, thresh=0.0):
    """用 query 的软分配迭代修正原型（直推式），置信度低的样本不计入。"""
    p = protos0
    for _ in range(max(0, iters)):
        logits = proto_logits(zq, p, scale)
        prob = F.softmax(logits, dim=1)
        conf, _ = prob.max(1)
        w = prob * (conf >= thresh).float().unsqueeze(1)
        num = w.t() @ zq                       # (n_way, D)
        den = w.sum(0).unsqueeze(1)            # (n_way, 1)
        new = torch.where(den > EPS, num / den.clamp_min(EPS), p)
        p = beta * new + (1 - beta) * p
    return p


# ------------------------------------------------------------- 分布对齐正则项
def stat_loss(z, mu_g, var_g):
    """一阶/二阶矩匹配：episode 特征分布与训练集全局分布对齐。

    按全局方差归一，使损失与特征尺度无关（否则调一次学习率就得重调 λ）。
    """
    mu = z.mean(0)
    var = z.var(0, unbiased=False)
    vg = var_g.to(z.device) + EPS
    l_mu = (((mu - mu_g.to(z.device)) ** 2) / vg).mean()
    l_var = (((var - vg) / vg) ** 2).mean()
    return l_mu + l_var
