# -*- coding: utf-8 -*-
"""单元测试：把“手写深度学习框架最容易错的地方”钉死。

运行：python -m unittest discover -s tests -v
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minidnn.data import from_grid, load_test, load_train, shift, to_grid
from minidnn.gradcheck import summary as grad_summary
from minidnn.loss import softmax_cross_entropy
from minidnn.models import build_cnn, build_mlp
from minidnn.nn import (Conv2D, Dense, Dropout, Flatten, ReLU, Reshape,
                        Sigmoid, Tanh)
from minidnn.optim import Adam, Momentum, SGD
from minidnn.tensor import argmax, softmax
from minidnn.train import Trainer, confusion_matrix, macro_f1


class TestData(unittest.TestCase):
    def test_split_sizes(self):
        X, y = load_train()
        Xt, yt = load_test()
        self.assertEqual(len(X), 3823)
        self.assertEqual(len(Xt), 1797)
        self.assertEqual(len(X[0]), 64)
        self.assertTrue(all(0 <= v <= 1 for v in X[0]))
        self.assertTrue(all(0 <= t <= 9 for t in y))

    def test_grid_roundtrip(self):
        v = [i / 63.0 for i in range(64)]
        self.assertEqual(from_grid(to_grid(v)), v)

    def test_shift_behaviour(self):
        X, _ = load_train()
        self.assertEqual(shift(X[0], 0, 0), X[0])          # 不平移即恒等
        b = sum(shift(X[0], 1, 0))
        self.assertLessEqual(b, sum(X[0]) + 1e-9)          # 移出边界的笔画被丢弃


class TestTensor(unittest.TestCase):
    def test_softmax_sums_to_one(self):
        p = softmax([1.0, 2.0, 3.0])
        self.assertAlmostEqual(sum(p), 1.0, places=12)

    def test_softmax_stable(self):
        p = softmax([1000.0, 1001.0])
        self.assertAlmostEqual(sum(p), 1.0, places=12)
        self.assertGreater(p[1], p[0])

    def test_argmax(self):
        self.assertEqual(argmax([0.1, 0.9, 0.3]), 1)


class TestLoss(unittest.TestCase):
    def test_correct_is_cheaper(self):
        good, _ = softmax_cross_entropy([3.0, 0.1, 0.1], 0)
        bad, _ = softmax_cross_entropy([3.0, 0.1, 0.1], 2)
        self.assertLess(good, bad)

    def test_grad_sums_to_zero(self):
        _, g = softmax_cross_entropy([0.3, 1.2, -0.5], 1)
        self.assertAlmostEqual(sum(g), 0.0, places=9)

    def test_grad_direction(self):
        _, g = softmax_cross_entropy([0.3, 1.2, -0.5], 1)
        self.assertLess(g[1], 0)          # 正确类别的 logit 应被推高
        self.assertGreater(g[0], 0)


class TestLayers(unittest.TestCase):
    def test_dense_shape(self):
        d = Dense(6, 3)
        self.assertEqual(len(d.forward([0.5] * 6)), 3)

    def test_relu_mask(self):
        r = ReLU()
        out = r.forward([-1.0, 2.0, 0.0])
        self.assertEqual(out, [0.0, 2.0, 0.0])
        self.assertEqual(r.backward([1.0, 1.0, 1.0]), [0.0, 1.0, 0.0])

    def test_sigmoid_derivative(self):
        s = Sigmoid()
        y = s.forward([0.0])
        self.assertAlmostEqual(y[0], 0.5, places=9)
        self.assertAlmostEqual(s.backward([1.0])[0], 0.25, places=6)

    def test_tanh_range(self):
        t = Tanh()
        y = t.forward([-100.0, 0.0, 100.0])
        self.assertAlmostEqual(y[0], -1.0, places=9)
        self.assertAlmostEqual(y[2], 1.0, places=9)

    def test_conv_output_size(self):
        c = Conv2D(k=4, size=3)
        img = [[1.0] * 8 for _ in range(8)]
        out = c.forward(img)
        self.assertEqual(len(out), 4)
        self.assertEqual(len(out[0]), 6)
        self.assertEqual(len(out[0][0]), 6)

    def test_conv_param_count(self):
        c = Conv2D(k=6, size=3)
        self.assertEqual(c.n_params(), 6 * 9 + 6)

    def test_reshape_flatten_inverse(self):
        v = [i / 10.0 for i in range(64)]
        g = Reshape(8, 8).forward(v)
        self.assertEqual(len(g), 8)
        self.assertEqual(len(g[0]), 8)
        back = Flatten().forward([g])                       # Flatten 吃 [k][H][W]
        self.assertEqual(back, v)

    def test_dropout_identity_in_eval(self):
        d = Dropout(0.5)
        d.train(False)
        x = [1.0, 2.0, 3.0]
        self.assertEqual(d.forward(x), x)

    def test_dropout_zeroes_in_train(self):
        d = Dropout(0.9)
        d.train(True)
        out = d.forward([1.0] * 200)
        self.assertTrue(any(v == 0.0 for v in out))
        self.assertGreater(max(out), 1.0)      # 倒置 Dropout 会放大


class TestGradients(unittest.TestCase):
    def test_mlp_gradcheck(self):
        X, y = load_train()
        s = grad_summary(build_mlp((64, 8, 10), "relu", "he"), X[0], y[0])
        self.assertLess(s["max_rel_err"], 1e-6)

    def test_cnn_gradcheck(self):
        X, y = load_train()
        s = grad_summary(build_cnn(3, 8), X[0], y[0])
        self.assertLess(s["max_rel_err"], 1e-6)

    def test_sigmoid_gradcheck(self):
        X, y = load_train()
        s = grad_summary(build_mlp((64, 8, 10), "sigmoid", "xavier"), X[3], y[3])
        self.assertLess(s["max_rel_err"], 1e-6)


class TestOptimizers(unittest.TestCase):
    def _toy(self):
        m = build_mlp((64, 4, 10), "relu", "he")
        X, y = load_train()
        return m, X[:4], y[:4]

    def test_sgd_moves_param(self):
        m, _, _ = self._toy()
        before = m.layers[0].W[0][0]
        tr = Trainer(m, SGD(0.1), batch_size=4)
        tr._zero_grad()
        # 用全 1 输入，保证每个权重都有非零梯度（真实样本边缘像素常为 0）
        for i in range(4):
            logits = m.forward([0.5] * 64)
            _, d = softmax_cross_entropy(logits, i % 10)
            m.backward(d)
        tr._scale_grad(0.25)
        tr.opt.step(m)
        self.assertLess(abs(before - m.layers[0].W[0][0]), 1.0)
        self.assertNotAlmostEqual(before, m.layers[0].W[0][0], places=12)

    def test_momentum_accumulates(self):
        p = [1.0]
        g = [0.5]
        opt = Momentum(lr=0.1, mu=0.9)
        class M:
            def params(self_inner):
                return [{"p": p, "g": g}]
        opt.step(M())
        first = p[0]
        opt.step(M())
        self.assertLess(p[0], first)              # 第二步走得更远

    def test_adam_first_step_size(self):
        p = [0.0]
        g = [1.0]
        class M:
            def params(self_inner):
                return [{"p": p, "g": g}]
        Adam(lr=0.1).step(M())
        self.assertAlmostEqual(p[0], -0.1, places=3)   # 偏差修正后约等于 lr


class TestTrainer(unittest.TestCase):
    def test_early_stopping(self):
        X, y = load_train()
        m = build_mlp((64, 16, 10), "relu", "he")
        tr = Trainer(m, Adam(0.01), batch_size=32, seed=0)
        hist = tr.fit(X[:600], y[:600], X[600:800], y[600:800],
                      epochs=8, patience=1)
        # 触发早停时记录 stop_epoch，未触发也应停在第 8 轮
        self.assertLessEqual(len(hist["epoch"]), 8)
        self.assertIn("best_epoch", hist)

    def test_metrics(self):
        cm = confusion_matrix([0, 1, 1, 2], [0, 2, 1, 1])
        self.assertEqual(cm[0][0], 1)
        self.assertEqual(cm[1][1], 1)
        self.assertEqual(cm[1][2], 1)
        self.assertEqual(cm[2][1], 1)
        f1 = macro_f1(cm)
        self.assertGreater(f1, 0.0)
        self.assertLessEqual(f1, 1.0)

    def test_predict_returns_distribution(self):
        X, y = load_train()
        m = build_mlp((64, 8, 10), "relu", "he")
        tr = Trainer(m, SGD(0.01), 8)
        pred, probs = tr.predict(X[0])
        self.assertIn(pred, range(10))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)


class TestPersist(unittest.TestCase):
    def test_dump_load_same_prediction(self):
        import tempfile
        from minidnn.persist import dump, load
        X, y = load_train()
        m = build_cnn(3, 8)
        tr = Trainer(m, SGD(0.0), 8)
        p1 = tr.predict(X[0])[0]
        path = os.path.join(tempfile.gettempdir(), "minidnn_test_model.json")
        dump(m, path)
        m2, _ = load(path)
        self.assertEqual(Trainer(m2, SGD(0.0), 8).predict(X[0])[0], p1)
        os.remove(path)


if __name__ == "__main__":
    unittest.main()
