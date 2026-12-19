# -*- coding: utf-8 -*-
"""训练：episodic 元训练（ProtoNet 家族）与 FOMAML。

两种训练器都把「全局特征统计量」当成模型的一部分存进 checkpoint：
训练时用于分布对齐正则，评测时用于 FMVC 的收缩先验。
"""

import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import EpisodeData
from .methods import prototypes, proto_logits, stat_loss
from .models import build_backbone, count_params


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cosine_lr(opt, base_lr, step, total, warmup=100):
    if step < warmup:
        lr = base_lr * (step + 1) / warmup
    else:
        t = (step - warmup) / max(1, total - warmup)
        lr = base_lr * 0.5 * (1 + math.cos(math.pi * t))
    for g in opt.param_groups:
        g["lr"] = lr
    return lr


# --------------------------------------------------------------------- ProtoNet
def _cl(t):
    """CPU 上 conv 走 channels_last 能快 20% 左右。"""
    return t.contiguous(memory_format=torch.channels_last)


def train_proto(backbone="resnet12_lite", epochs=10, episodes=60, lr=1e-3, wd=5e-4,
                align=0.0, n_way=5, k_shot=5, q_query=10, n_train_class=None,
                seed=0, device=None, log=None, val_episodes=20, augment=True):
    """episodic 训练。align>0 时加上分布对齐正则（本文提出的训练侧改动）。"""
    device = device or get_device()
    set_seed(seed)
    model = build_backbone(backbone).to(device)
    if device.type == "cpu":
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    # 训练类数可裁剪：用来模拟「标注更少」的情形
    ep = EpisodeData("train", n_way, k_shot, q_query, seed=seed * 97 + 1, augment=augment)
    if n_train_class and n_train_class < ep.n_class:
        keep = np.random.RandomState(seed).permutation(ep.n_class)[:n_train_class]
        ep.class_idx = [ep.class_idx[c] for c in sorted(keep)]
        ep.n_class = len(ep.class_idx)

    mu_g = torch.zeros(model.out_dim, device=device)
    var_g = torch.ones(model.out_dim, device=device)
    total = epochs * episodes
    step = 0
    curve = {"epoch": [], "loss": [], "train_acc": [], "val_acc": []}
    t0 = time.time()

    for e in range(epochs):
        model.train()
        run_loss, run_acc, nb = 0.0, 0.0, 0
        for _ in range(episodes):
            s, sy, q, qy = ep.sample()
            s, q = _cl(s.to(device)), _cl(q.to(device))
            sy, qy = sy.to(device), qy.to(device)
            zs, zq = model(s), model(q)

            # 全局统计量用 EMA 跟踪（detach，不参与反传）
            with torch.no_grad():
                z = torch.cat([zs, zq], 0)
                mu_b, var_b = z.mean(0), z.var(0, unbiased=False)
                mu_g = 0.95 * mu_g + 0.05 * mu_b
                var_g = 0.95 * var_g + 0.05 * var_b

            p = prototypes(zs, sy, n_way)
            logits = proto_logits(zq, p)
            loss = F.cross_entropy(logits, qy)
            if align > 0:
                loss = loss + align * stat_loss(torch.cat([zs, zq], 0), mu_g, var_g)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            cosine_lr(opt, lr, step, total)
            opt.step()
            step += 1

            run_loss += loss.item()
            run_acc += (logits.argmax(1) == qy).float().mean().item()
            nb += 1

        va = evaluate(model, "val", n_way, k_shot, q_query, val_episodes,
                      seed=10_000 + e, device=device, cfg={"calib": "none", "apr": 0})["acc"]
        curve["epoch"].append(e + 1)
        curve["loss"].append(run_loss / nb)
        curve["train_acc"].append(run_acc / nb)
        curve["val_acc"].append(va)
        if log:
            log("    ep %2d/%d  loss %.3f  train %.3f  val %.3f  (%.0fs)"
                % (e + 1, epochs, run_loss / nb, run_acc / nb, va, time.time() - t0))

    state = {"backbone": model.state_dict(), "name": backbone,
             "mu_g": mu_g.cpu(), "var_g": var_g.cpu(),
             "meta": {"params": count_params(model), "align": align,
                      "n_train_class": ep.n_class, "seed": seed, "epochs": epochs,
                      "episodes": episodes, "seconds": round(time.time() - t0, 1)}}
    return model, state, curve


# ------------------------------------------------------------------------ MAML
class MAMLNet(nn.Module):
    """4 层卷积 + 线性头，去掉 BN（MAML 里 BN 的 running stats 会引入任务间串扰）。"""

    def __init__(self, width=32, in_ch=3, n_way=5, img=84):
        super().__init__()
        w = width
        self.conv1 = nn.Conv2d(in_ch, w, 3, padding=1)
        self.conv2 = nn.Conv2d(w, w, 3, padding=1)
        self.conv3 = nn.Conv2d(w, 2 * w, 3, padding=1)
        self.conv4 = nn.Conv2d(2 * w, 2 * w, 3, padding=1)
        f = (img // 16) ** 2 * 2 * w
        self.head = nn.Linear(f, n_way)
        self.out_dim = f

    def forward(self, x, params=None):
        p = params if params is not None else list(self.parameters())
        x = F.max_pool2d(F.relu(F.conv2d(x, p[0], p[1], padding=1)), 2)
        x = F.max_pool2d(F.relu(F.conv2d(x, p[2], p[3], padding=1)), 2)
        x = F.max_pool2d(F.relu(F.conv2d(x, p[4], p[5], padding=1)), 2)
        x = F.max_pool2d(F.relu(F.conv2d(x, p[6], p[7], padding=1)), 2)
        x = x.flatten(1)
        return F.linear(x, p[8], p[9])


def _ce(params, net, x, y):
    return F.cross_entropy(net(x, params), y)


def train_maml(epochs=10, episodes=60, inner_lr=0.1, inner_steps=5, outer_lr=1e-3,
               n_way=5, k_shot=5, q_query=10, seed=0, device=None, log=None,
               val_episodes=20):
    """一阶 MAML（FOMAML）：内层在 support 上走几步，外层用 query 的梯度更新元参数。"""
    device = device or get_device()
    set_seed(seed)
    net = MAMLNet(n_way=n_way).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=outer_lr)
    ep = EpisodeData("train", n_way, k_shot, q_query, seed=seed * 97 + 1, augment=True)
    total = epochs * episodes
    step = 0
    curve = {"epoch": [], "loss": [], "train_acc": [], "val_acc": []}
    t0 = time.time()

    for e in range(epochs):
        run_loss, run_acc, nb = 0.0, 0.0, 0
        for _ in range(episodes):
            s, sy, q, qy = ep.sample()
            s, q, sy, qy = s.to(device), q.to(device), sy.to(device), qy.to(device)
            fast = [p.clone() for p in net.parameters()]
            # 内层：support 上的几步 SGD
            for _ in range(inner_steps):
                loss_in = _ce(fast, net, s, sy)
                grads = torch.autograd.grad(loss_in, fast, create_graph=False)
                fast = [w - inner_lr * g for w, g in zip(fast, grads)]
            # 外层：query 损失对 fast 权重求导（一阶近似：直接把该梯度当元梯度）
            loss_out = _ce(fast, net, q, qy)
            grads = torch.autograd.grad(loss_out, fast, create_graph=False)
            opt.zero_grad(set_to_none=True)
            for p, g in zip(net.parameters(), grads):
                p.grad = g.clone()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            cosine_lr(opt, outer_lr, step, total)
            opt.step()
            step += 1
            run_loss += loss_out.item()
            with torch.no_grad():
                run_acc += (net(q, fast).argmax(1) == qy).float().mean().item()
            nb += 1

        va = eval_maml(net, "val", n_way, k_shot, q_query, val_episodes,
                       inner_lr, inner_steps, seed=20_000 + e, device=device)["acc"]
        curve["epoch"].append(e + 1)
        curve["loss"].append(run_loss / nb)
        curve["train_acc"].append(run_acc / nb)
        curve["val_acc"].append(va)
        if log:
            log("    ep %2d/%d  loss %.3f  train %.3f  val %.3f  (%.0fs)"
                % (e + 1, epochs, run_loss / nb, run_acc / nb, va, time.time() - t0))

    state = {"maml": net.state_dict(), "meta": {"params": count_params(net), "seed": seed,
                                                "epochs": epochs, "episodes": episodes,
                                                "inner_steps": inner_steps,
                                                "seconds": round(time.time() - t0, 1)}}
    return net, state, curve


def eval_maml(net, split, n_way, k_shot, q_query, episodes, inner_lr, inner_steps,
              seed=0, device=None):
    """MAML 的评测。内层仍然要求梯度，所以整个函数不能套 no_grad——
    只有最后算准确率那一步关掉梯度。"""
    device = device or get_device()
    ep = EpisodeData(split, n_way, k_shot, q_query, seed=seed, augment=False)
    accs = []
    for _ in range(episodes):
        s, sy, q, qy = ep.sample()
        s, q, sy, qy = s.to(device), q.to(device), sy.to(device), qy.to(device)
        fast = [p.clone() for p in net.parameters()]
        for _ in range(inner_steps):
            loss_in = _ce(fast, net, s, sy)
            grads = torch.autograd.grad(loss_in, fast)
            fast = [w - inner_lr * g for w, g in zip(fast, grads)]
        with torch.no_grad():
            accs.append((net(q, fast).argmax(1) == qy).float().mean().item())
    a = np.array(accs)
    return {"acc": float(a.mean()), "std": float(a.std()),
            "ci95": float(1.96 * a.std(ddof=1) / np.sqrt(len(a))), "n": len(a)}


from .eval import evaluate  # noqa: E402  （放在末尾避免循环导入）
