# -*- coding: utf-8 -*-
"""单独重测「单步训练耗时」并写回 results.json。

为什么不直接用 bench 里的成本探针：整套实验跑了两小时，中间还并行了
报告编译、PDF 渲染等任务，探针测到的 2~3 秒/步里混进了争抢 CPU 的时间。
报告里的成本表要和训练日志里的真实速度自洽，所以等机器空了再单独量一次。

    python scripts/remeasure_cost.py
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fsl.bench import probe_costs  # noqa: E402
from fsl.train import get_device  # noqa: E402

RES = os.path.join(ROOT, "results", "results.json")


def main():
    dev = get_device()
    print("设备 %s，重测三档骨干的单步耗时（每档跑 3 步取后 2 步）…" % dev)
    cost = probe_costs(dev, rounds=2)
    with open(RES, encoding="utf-8") as f:
        R = json.load(f)
    R["experiments"].setdefault("backbone", {})["cost"] = cost
    R["meta"]["cost_remeasured"] = True
    with open(RES, "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1)
    print("已写回 %s" % os.path.relpath(RES, ROOT))
    for k, v in cost.items():
        print("  %-14s %8d 参数  %.3f s/步" % (k, v["params"], v["sec_per_step"]))


if __name__ == "__main__":
    main()
