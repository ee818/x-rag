# -*- coding: utf-8 -*-
"""训练演示用的 CNN 并落盘，供工作台「手写识别 / 模型剖析」两个面板直接加载。

    python scripts/train_demo_model.py

输出 results/model_cnn.json（约 60 KB 纯文本），工作台启动时读取。
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minidnn.data import load_test, load_train, split_train_val   # noqa: E402
from minidnn.models import build_cnn                              # noqa: E402
from minidnn.optim import Adam                                    # noqa: E402
from minidnn.persist import dump                                  # noqa: E402
from minidnn.train import Trainer, confusion_matrix, macro_f1     # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "model_cnn.json")


def main(epochs=22):
    Xtr, ytr = load_train()
    Xte, yte = load_test()
    Xt, yt, Xv, yv = split_train_val(Xtr, ytr)
    model = build_cnn(k=6, hidden=32)
    tr = Trainer(model, Adam(0.01), batch_size=32, seed=0)
    t0 = time.time()
    print("训练 CNN（%d 轮，%d 参数）..." % (epochs, model.n_params()))
    tr.fit(Xt, yt, Xv, yv, epochs=epochs, log_every=2)
    _, acc, probs = tr.evaluate(Xte, yte)
    preds = [max(range(10), key=lambda c: p[c]) for p in probs]
    cm = confusion_matrix(yte, preds)
    print("测试准确率 %.4f  宏 F1 %.4f  用时 %.1fs"
          % (acc, macro_f1(cm), time.time() - t0))
    dump(model, OUT)
    print("已保存", OUT, "%.1f KB" % (os.path.getsize(OUT) / 1024))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 22)
