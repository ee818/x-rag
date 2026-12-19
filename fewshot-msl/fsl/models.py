# -*- coding: utf-8 -*-
"""主干网络：ResNet12（小样本领域常用）、轻量版 ResNet12-Lite、以及 MAML 用的 Conv4。

ResNet12 按 Closer-Look / FEAT 的通行结构实现：4 个 stage，每个 stage 3 个 3×3 卷积，
stage 之间 2×2 平均池化，最后全局平均池化得到 640 维特征。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv3x3(in_c, out_c):
    return nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)


class Block(nn.Module):
    """3 个 3×3 卷积 + 残差。残差加在第一个卷积的输入上。"""

    def __init__(self, in_c, out_c):
        super().__init__()
        self.c1 = conv3x3(in_c, out_c)
        self.b1 = nn.BatchNorm2d(out_c)
        self.c2 = conv3x3(out_c, out_c)
        self.b2 = nn.BatchNorm2d(out_c)
        self.c3 = conv3x3(out_c, out_c)
        self.b3 = nn.BatchNorm2d(out_c)
        self.short = (nn.Sequential(conv3x3(in_c, out_c), nn.BatchNorm2d(out_c))
                      if in_c != out_c else nn.Identity())

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        y = F.relu(self.b2(self.c2(y)), inplace=True)
        y = self.b3(self.c3(y))
        return F.relu(y + self.short(x), inplace=True)


class ResNet12(nn.Module):
    def __init__(self, widths=(64, 160, 320, 640), in_ch=3, drop=0.0):
        super().__init__()
        w = widths
        self.stem = nn.Sequential(conv3x3(in_ch, w[0]), nn.BatchNorm2d(w[0]), nn.ReLU(inplace=True))
        blocks = []
        prev = w[0]
        for i, c in enumerate(w):
            blocks.append(Block(prev, c))
            prev = c
        self.stages = nn.ModuleList(blocks)
        self.pool = nn.AvgPool2d(2)
        self.drop = nn.Dropout(drop) if drop > 0 else nn.Identity()
        self.out_dim = w[-1]

    def forward(self, x, return_map=False):
        x = self.stem(x)
        for blk in self.stages:
            x = self.pool(blk(x))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return (x, self.drop(x)) if return_map else self.drop(x)


class Conv4(nn.Module):
    """MAML 的经典 4 层卷积主干（32 通道，max-pool）。"""

    def __init__(self, in_ch=3, width=32):
        super().__init__()
        layers = []
        c = in_ch
        for _ in range(4):
            layers += [nn.Conv2d(c, width, 3, padding=1, bias=False),
                       nn.BatchNorm2d(width), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c = width
        self.body = nn.Sequential(*layers)
        self.out_dim = width * 5 * 5

    def forward(self, x):
        return self.body(x).flatten(1)


def build_backbone(name):
    if name == "resnet12":
        return ResNet12((64, 160, 320, 640))
    if name == "resnet12_lite":
        # 轻量版：宽度 24/56/112/224，1.8M 参数，约为标准版的 1/8 计算量。
        # 本机只有 CPU 可用，这就是全流程实际使用的主干。
        return ResNet12((24, 56, 112, 224))
    if name == "resnet12_tiny":
        # 再小一档：宽度 16/40/80/160，约 0.55M 参数，用于骨干规模的对照实验
        return ResNet12((16, 40, 80, 160))
    if name == "conv4":
        return Conv4()
    raise ValueError("未知主干: %s" % name)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
