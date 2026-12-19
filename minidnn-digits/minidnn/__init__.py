"""minidnn —— 一个只用 Python 标准库实现的微型深度学习框架。

用于《人工智能》第八章「人工神经网络与深度学习」课堂报告：
在不依赖 numpy / PyTorch 的前提下，把感知机、反向传播、卷积、
优化器与正则化完整地手写一遍，并跑通真实的手写数字识别任务。

设计原则
--------
1. 只依赖标准库（list / math / random），任何教学机可直接运行；
2. 每一层都显式实现前向与反向，不做自动微分，便于逐行讲解梯度；
3. 数值稳定性优先（softmax 减最大值、交叉熵取对数域）。
"""

__version__ = "1.0.0"

from .tensor import dot, matvec, softmax, argmax, one_hot, zeros, zeros2  # noqa: F401
from .nn import (Dense, Conv2D, Flatten, ReLU, Sigmoid, Tanh,  # noqa: F401
                 Dropout, Reshape, Sequential)
from .loss import softmax_cross_entropy  # noqa: F401
from .optim import SGD, Momentum, RMSProp, Adam, build_optimizer  # noqa: F401
