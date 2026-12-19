# -*- coding: utf-8 -*-
"""把 results.json 里的结论同步进 README 的「核心结果」表。

README 是最容易被随手改坏的地方：手抄一遍数字，下次重跑实验就对不上了。
这里改成从 JSON 生成，重跑实验后执行一次即可。

    python scripts/make_readme.py
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from derive import label  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = os.path.join(ROOT, "README.md")
BEGIN = "<!-- RESULTS:BEGIN 由 scripts/make_readme.py 自动生成，勿手改 -->"
END = "<!-- RESULTS:END -->"


def pct(x, n=2):
    return ("%." + str(n) + "f%%") % (x * 100)


def main():
    with open(os.path.join(ROOT, "results", "results.json"), encoding="utf-8") as f:
        R = json.load(f)
    E, S, D = R["experiments"], R["summary"], R.get("derived", {})
    depth, act, opt, reg, cnn = E["depth"], E["activation"]["runs"], E["optimizer"], E["regularization"], E["cnn_vs_mlp"]
    g = E["activation"]["layer_grads"]

    def depth_name(tag):
        return tag.replace("个隐藏层", "层").replace("无隐藏层", "无隐藏层")

    depth_txt = " → ".join("%s %s" % (depth_name(r["tag"]), pct(r["acc_mean"]))
                           for r in depth)
    best_opt = max(opt, key=lambda r: r["acc_mean"])
    lines = [
        "| 对比 | 结果 |",
        "|---|---|",
        "| 梯度检验 | MLP %.1e，CNN %.1e（判据 1e-6）"
        % (E["gradcheck"]["mlp"]["max_rel_err"], E["gradcheck"]["cnn"]["max_rel_err"]) + " |",
        "| 深度（3 种子） | %s |" % depth_txt,
        "| 激活函数（2 种子） | %s 最高（%s）；sigmoid 首层梯度范数 %.3f，ReLU %.3f |"
        % (label(max(act, key=lambda r: r["acc_mean"])["tag"]),
           pct(max(r["acc_mean"] for r in act)),
           g["sigmoid"][0][1], g["relu"][0][1]),
        "| 优化器（2 种子） | %s 最好（%s），%s 最低（%s），极差 %.2f pp |"
        % (label(best_opt["tag"]), pct(best_opt["acc_mean"]),
           label(min(opt, key=lambda r: r["acc_mean"])["tag"]),
           pct(min(r["acc_mean"] for r in opt)),
           (max(r["acc_mean"] for r in opt) - min(r["acc_mean"] for r in opt)) * 100),
        "| 正则化 | 无正则训练/测试差 %.2f pp，Dropout 0.3 降到 %.2f pp |"
        % (reg[0]["train_test_gap"] * 100, reg[2]["train_test_gap"] * 100),
        "| 卷积 | CNN %s vs MLP %s（+%.2f pp），参数量 %d vs %d |"
        % (pct(cnn[1]["acc_mean"]), pct(cnn[0]["acc_mean"]),
           (cnn[1]["acc_mean"] - cnn[0]["acc_mean"]) * 100,
           cnn[1]["params"], cnn[0]["params"]),
        "| 误差 | 测试 %s，宏 F1 %.3f，错分 %d / %d |"
        % (pct(E["errors"]["test_acc"]), E["errors"]["macro_f1"],
           E["errors"]["n_wrong"], R["meta"]["test"]),
    ]
    block = BEGIN + "\n" + "\n".join(lines) + "\n" + END

    with open(README, encoding="utf-8") as f:
        src = f.read()
    if BEGIN not in src or END not in src:
        raise SystemExit("README 里找不到 RESULTS 标记")
    src = re.sub(re.escape(BEGIN) + r"[\s\S]*?" + re.escape(END), block, src)

    # 顺带同步耗时与规模描述
    src = re.sub(r"# 1\) 跑全部实验，写出 results/results.json（约 \d+ 分钟）",
                 "# 1) 跑全部实验，写出 results/results.json（约 %d 分钟）"
                 % int(round(R["meta"]["total_seconds"] / 60.0)), src)
    if D:
        src = re.sub(r"- 纯 Python 训练慢（MLP 约 [\d.]+ s/轮，CNN 约 [\d.]+ s/轮）",
                     "- 纯 Python 训练慢（MLP 约 %.1f s/轮，CNN 约 %.1f s/轮）"
                     % (D.get("mlp_sec_per_epoch", 1.3), D.get("cnn_sec_per_epoch", 5.0)), src)

    with open(README, "w", encoding="utf-8") as f:
        f.write(src)
    print("README 已同步")


if __name__ == "__main__":
    main()
