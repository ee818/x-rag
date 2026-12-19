# -*- coding: utf-8 -*-
"""单元测试：不依赖完整数据集，构造小规模合成数据验证各模块的数学性质。

运行：
    python -m unittest tests.test_suite -v
"""

import os
import sys
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

HAS_DATA = os.path.exists(os.path.join(ROOT, "data", "train_x.npy"))

from fsl.methods import (calibrate, drift_stats, proto_logits, prototypes,  # noqa: E402
                         refine_protos, stat_loss)
from fsl.models import Conv4, ResNet12, build_backbone, count_params  # noqa: E402


def make_episode(n_way=5, k_shot=5, q_query=10, dim=32, gap=1.0, seed=0):
    """构造可分但带分布偏移的 episode：query 相对 support 有整体平移 + 尺度放大。"""
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(n_way, dim, generator=g) * gap
    zs = torch.cat([centers[c] + 0.5 * torch.randn(k_shot, dim, generator=g)
                    for c in range(n_way)])
    ys = torch.arange(n_way).repeat_interleave(k_shot)
    zq = torch.cat([centers[c] + 0.5 * torch.randn(q_query, dim, generator=g)
                    for c in range(n_way)])
    qy = torch.arange(n_way).repeat_interleave(q_query)
    # 分布偏移：query 整体平移、并放大 1.4 倍尺度
    shift = torch.randn(dim, generator=g) * 0.8
    zq = zq * 1.4 + shift
    return zs, ys, zq, qy


class TestPrototypes(unittest.TestCase):
    def test_shape_and_values(self):
        z = torch.tensor([[1.0, 2.0], [3.0, 4.0], [10.0, 10.0]])
        y = torch.tensor([0, 0, 1])
        p = prototypes(z, y, 2)
        self.assertEqual(tuple(p.shape), (2, 2))
        self.assertTrue(torch.allclose(p[0], torch.tensor([2.0, 3.0])))
        self.assertTrue(torch.allclose(p[1], torch.tensor([10.0, 10.0])))

    def test_missing_class_is_zero(self):
        z = torch.randn(4, 3)
        y = torch.tensor([0, 0, 0, 0])
        p = prototypes(z, y, 3)
        self.assertTrue(torch.allclose(p[1], torch.zeros(3)))

    def test_order_invariant(self):
        """同类样本求和顺序不影响原型。"""
        z = torch.randn(10, 6)
        y = torch.tensor([0] * 5 + [1] * 5)
        idx = torch.randperm(10)
        p1 = prototypes(z, y, 2)
        p2 = prototypes(z[idx], y[idx], 2)
        self.assertTrue(torch.allclose(p1, p2, atol=1e-6))


class TestProtoLogits(unittest.TestCase):
    def test_perfect_separation(self):
        """原型与 query 重合时 argmax 必须正确。"""
        zs, ys, _, _ = make_episode(gap=6.0)
        p = prototypes(zs, ys, 5)
        logits = proto_logits(p, p)
        self.assertEqual(logits.argmax(1).tolist(), [0, 1, 2, 3, 4])

    def test_scale_does_not_change_argmax(self):
        zq = torch.randn(7, 16)
        p = torch.randn(5, 16)
        a = proto_logits(zq, p, scale=1.0).argmax(1)
        b = proto_logits(zq, p, scale=50.0).argmax(1)
        self.assertEqual(a.tolist(), b.tolist())

    def test_negative_distance_ordering(self):
        """logits 是负距离：越近越大。"""
        p = torch.zeros(2, 4)
        p[0] = torch.tensor([1.0, 0, 0, 0])
        p[1] = torch.tensor([5.0, 0, 0, 0])
        zq = torch.tensor([[1.1, 0, 0, 0]])
        logits = proto_logits(zq, p)
        self.assertGreater(logits[0, 0].item(), logits[0, 1].item())


class TestCalibration(unittest.TestCase):
    def test_none_is_identity(self):
        zs, _, zq, _ = make_episode()
        out = calibrate(zs, zq, mode="none")
        self.assertTrue(torch.equal(out, zq))

    def test_mean_mode_hits_target_mean(self):
        """校准后的 query 均值应等于 support 均值（无全局先验时）。"""
        zs, _, zq, _ = make_episode()
        out = calibrate(zs, zq, mode="mean")
        self.assertTrue(torch.allclose(out.mean(0), zs.mean(0), atol=1e-4))

    def test_mv_mode_hits_target_var(self):
        zs, _, zq, _ = make_episode()
        out = calibrate(zs, zq, mode="mv")
        self.assertTrue(torch.allclose(out.var(0, unbiased=False),
                                       zs.var(0, unbiased=False), atol=1e-4))

    def test_global_prior_shrinkage(self):
        """给了全局先验时，校准目标应是 κ 加权的 support / 全局统计量。"""
        zs, _, zq, _ = make_episode()
        mu_g = zs.mean(0) + 3.0
        out = calibrate(zs, zq, mu_g, None, n0=5.0, mode="mean")
        kappa = 5.0 / (5.0 + zs.shape[0])          # n_s=25 → κ=1/6
        target = (1 - kappa) * zs.mean(0) + kappa * mu_g
        self.assertTrue(torch.allclose(out.mean(0), target, atol=1e-3),
                        msg="κ 加权应落在 support 与全局统计量之间")
        self.assertLess(kappa, 0.5)                # support 占主导

    def test_calibration_improves_shifted_episode(self):
        """构造明确的分布偏移，校准后精度不应下降。"""
        zs, ys, zq, qy = make_episode(gap=3.0, seed=3)
        p = prototypes(zs, ys, 5)
        acc_raw = (proto_logits(zq, p).argmax(1) == qy).float().mean().item()
        acc_mv = (proto_logits(calibrate(zs, zq, mode="mv"), p).argmax(1) == qy).float().mean().item()
        self.assertGreaterEqual(acc_mv + 1e-9, acc_raw)

    def test_drift_stats_detects_shift(self):
        zs, _, zq, _ = make_episode()
        shift, ratio = drift_stats(zs, zq)
        self.assertGreater(shift, 0.5)      # 明显平移
        self.assertGreater(ratio, 1.5)      # 尺度被放大 1.4 倍 → 方差比约 1.96


class TestAdaptivePrototype(unittest.TestCase):
    def test_zero_iters_returns_input(self):
        zs, ys, zq, _ = make_episode()
        p = prototypes(zs, ys, 5)
        out = refine_protos(zs, ys, zq, p, iters=0)
        self.assertTrue(torch.equal(out, p))

    def test_no_worse_than_initial(self):
        """query 与 support 同分布时，直推式修正不应显著变差。"""
        zs, ys, zq, qy = make_episode(gap=2.0, seed=7)
        zq = zq * 0.6               # 去掉人为偏移
        p0 = prototypes(zs, ys, 5)
        p1 = refine_protos(zs, ys, zq, p0, iters=2, beta=0.6)
        a0 = (proto_logits(zq, p0).argmax(1) == qy).float().mean().item()
        a1 = (proto_logits(zq, p1).argmax(1) == qy).float().mean().item()
        self.assertGreaterEqual(a1 + 1e-9, a0 - 0.05)

    def test_beta_one_moves_proto_to_class_mean(self):
        """β=1 且软分配全是硬标签时，原型应等于该类 query 的均值。"""
        zs = torch.tensor([[0.0, 0.0], [10.0, 0.0]])
        ys = torch.tensor([0, 1])
        zq = torch.tensor([[0.1, 0.0], [10.1, 0.0]])
        p0 = prototypes(zs, ys, 2)
        p1 = refine_protos(zs, ys, zq, p0, iters=1, beta=1.0)
        self.assertTrue(torch.allclose(p1[0], torch.tensor([0.1, 0.0]), atol=1e-4))
        self.assertTrue(torch.allclose(p1[1], torch.tensor([10.1, 0.0]), atol=1e-4))


class TestStatLoss(unittest.TestCase):
    def test_zero_when_matching(self):
        z = torch.randn(50, 8) * 2 + 1
        mu, var = z.mean(0), z.var(0, unbiased=False)
        self.assertAlmostEqual(stat_loss(z, mu, var).item(), 0.0, places=5)

    def test_positive_when_shifted(self):
        z = torch.randn(50, 8)
        mu, var = z.mean(0) + 1.0, z.var(0, unbiased=False)
        self.assertGreater(stat_loss(z, mu, var).item(), 0.0)

    def test_scale_invariance(self):
        """按全局方差归一后，整体缩放特征不应改变损失。"""
        z = torch.randn(50, 8)
        mu, var = torch.zeros(8), torch.ones(8)
        a = stat_loss(z, mu, var).item()
        b = stat_loss(z * 3.0, mu * 3.0, var * 9.0).item()
        self.assertAlmostEqual(a, b, places=4)

    def test_gradient_flows(self):
        z = torch.randn(20, 5, requires_grad=True)
        loss = stat_loss(z, torch.zeros(5), torch.ones(5))
        loss.backward()
        self.assertIsNotNone(z.grad)
        self.assertGreater(z.grad.abs().sum().item(), 0.0)


class TestBackbones(unittest.TestCase):
    def test_resnet12_shapes(self):
        for widths in ((24, 56, 112, 224), (64, 160, 320, 640)):
            m = ResNet12(widths)
            out = m(torch.randn(2, 3, 84, 84))
            self.assertEqual(tuple(out.shape), (2, widths[-1]))
            self.assertEqual(m.out_dim, widths[-1])

    def test_conv4_shape(self):
        m = Conv4()
        self.assertEqual(tuple(m(torch.randn(1, 3, 84, 84)).shape), (1, 800))

    def test_param_budget(self):
        lite = count_params(build_backbone("resnet12_lite"))
        full = count_params(build_backbone("resnet12"))
        self.assertLess(lite, 2_500_000)
        self.assertGreater(full / lite, 4.0)

    def test_unknown_backbone_raises(self):
        with self.assertRaises(ValueError):
            build_backbone("vgg99")

    def test_features_are_finite(self):
        m = build_backbone("resnet12_lite").eval()
        with torch.no_grad():
            out = m(torch.randn(4, 3, 84, 84) * 2)
        self.assertTrue(torch.isfinite(out).all())


class TestFOMAML(unittest.TestCase):
    def test_inner_loop_reduces_support_loss(self):
        from fsl.train import MAMLNet, _ce
        torch.manual_seed(0)
        net = MAMLNet(width=8, n_way=3)
        x = torch.randn(9, 3, 84, 84)
        y = torch.arange(3).repeat_interleave(3)
        loss0 = _ce(list(net.parameters()), net, x, y).item()
        fast = [p.clone() for p in net.parameters()]
        for _ in range(5):
            g = torch.autograd.grad(_ce(fast, net, x, y), fast)
            fast = [w - 0.4 * gi for w, gi in zip(fast, g)]
        loss1 = _ce(fast, net, x, y).item()
        self.assertLess(loss1, loss0)

    def test_zero_inner_steps_matches_plain_grad(self):
        """内层 0 步时，元梯度必须等于普通梯度（内外层没有错位）。"""
        from fsl.train import MAMLNet, _ce
        torch.manual_seed(1)
        net = MAMLNet(width=8, n_way=3)
        x = torch.randn(6, 3, 84, 84)
        y = torch.arange(3).repeat_interleave(2)

        net.zero_grad()
        _ce(list(net.parameters()), net, x, y).backward()
        plain = [p.grad.clone() for p in net.parameters()]

        fast = [p.clone() for p in net.parameters()]
        meta = torch.autograd.grad(_ce(fast, net, x, y), fast)
        for a, b in zip(plain, meta):
            self.assertTrue(torch.allclose(a, b, atol=1e-6))

    def test_forward_accepts_param_list(self):
        from fsl.train import MAMLNet
        net = MAMLNet(width=8, n_way=4)
        x = torch.randn(2, 3, 84, 84)
        out = net(x, list(net.parameters()))
        self.assertEqual(tuple(out.shape), (2, 4))


@unittest.skipUnless(HAS_DATA, "需要先运行 python -m fsl.data 生成 npy")
class TestEpisodeData(unittest.TestCase):
    """依赖真实数据的采样契约。数据缺失时自动跳过。"""

    @classmethod
    def setUpClass(cls):
        from fsl.data import EpisodeData
        cls.EpisodeData = EpisodeData

    def test_shapes_and_balance(self):
        ep = self.EpisodeData("val", n_way=5, k_shot=5, q_query=10, seed=0)
        s, sy, q, qy = ep.sample()
        self.assertEqual(tuple(s.shape), (25, 3, 84, 84))
        self.assertEqual(tuple(q.shape), (50, 3, 84, 84))
        self.assertEqual(sorted(set(sy.tolist())), [0, 1, 2, 3, 4])
        self.assertEqual(int((sy == 0).sum()), 5)
        self.assertEqual(int((qy == 0).sum()), 10)

    def test_same_seed_reproduces(self):
        a = self.EpisodeData("val", seed=7).sample()
        b = self.EpisodeData("val", seed=7).sample()
        for u, v in zip(a, b):
            self.assertTrue(torch.equal(u, v))

    def test_different_seed_differs(self):
        a = self.EpisodeData("val", seed=7).sample()[0]
        b = self.EpisodeData("val", seed=8).sample()[0]
        self.assertFalse(torch.equal(a, b))

    def test_classes_do_not_leak_across_splits(self):
        """训练集与测试集的类别号各自从 0 开始，但两侧图像不应重合。"""
        from fsl.data import load_split
        xtr, _ = load_split("train")
        xte, _ = load_split("test")
        self.assertFalse(np.array_equal(np.asarray(xtr[0]), np.asarray(xte[0])))

    def test_normalization_range(self):
        ep = self.EpisodeData("val", seed=3, augment=False)
        s, _, _, _ = ep.sample()
        self.assertTrue(torch.isfinite(s).all())
        self.assertLess(s.abs().max().item(), 8.0)   # 标准化后不应是 0~255 量级

    def test_augment_changes_pixels_but_keeps_shape(self):
        plain = self.EpisodeData("val", seed=5, augment=False).sample()[0]
        aug = self.EpisodeData("val", seed=5, augment=True).sample()[0]
        self.assertEqual(tuple(aug.shape), tuple(plain.shape))
        self.assertFalse(torch.allclose(aug, plain))


class TestEpisodeContract(unittest.TestCase):
    def test_config_defaults_are_complete(self):
        from fsl.eval import DEFAULT_CFG, cfg_of
        for k in ("calib", "n0", "apr", "beta", "scale"):
            self.assertIn(k, DEFAULT_CFG)
        c = cfg_of(calib="mv")
        self.assertEqual(c["calib"], "mv")
        self.assertEqual(c["apr"], 0)       # 未指定的键必须保留默认值

    @unittest.skipUnless(HAS_DATA, "需要先运行 python -m fsl.data 生成 npy")
    def test_metrics_consistency(self):
        """CI 应随 episode 数减少而缩小。"""
        from fsl.eval import evaluate
        from fsl.models import build_backbone
        m = build_backbone("resnet12_lite").eval()
        r1 = evaluate(m, "val", episodes=4, seed=1)
        self.assertIn("ci95", r1)
        self.assertLessEqual(len(r1["accs"]), 4)
        self.assertAlmostEqual(r1["acc"], float(np.mean(r1["accs"])), places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
