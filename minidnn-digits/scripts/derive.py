# -*- coding: utf-8 -*-
"""在 results.json 里补一层派生指标，供报告正文用占位符引用。

bench 负责「跑出事实」，这个脚本负责「算出结论要用的差值」：
报告里凡是「高 1.89 个百分点」「差 3.56 pp」这类数字，都从这里来，
避免正文里出现手算的数字而与 JSON 对不上。

    python scripts/derive.py
"""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.environ.get("MINIDNN_RESULTS") or os.path.join(ROOT, "results", "results.json")

# 实验里的 tag 是代码里的短名，正文要用人看的写法
LABEL = {"sgd": "SGD", "momentum": "Momentum", "rmsprop": "RMSProp", "adam": "Adam",
         "relu": "ReLU", "tanh": "tanh", "sigmoid": "sigmoid",
         "zeros": "全零", "small": "小随机", "xavier": "Xavier", "he": "He"}


def label(tag):
    return LABEL.get(tag, tag)


def main():
    with open(PATH, "r", encoding="utf-8") as f:
        R = json.load(f)
    E = R["experiments"]
    d = {}

    depth = E["depth"]
    d["depth_spread_pp"] = round((max(r["acc_mean"] for r in depth)
                                 - min(r["acc_mean"] for r in depth)) * 100, 2)
    d["depth_first_pp"] = round((depth[0]["acc_mean"] - depth[1]["acc_mean"]) * 100, 2)
    # 带符号的写法：正数表示「加深更好」，负数表示「加深更差」
    d["depth_first_signed"] = "%+.2f" % ((depth[1]["acc_mean"] - depth[0]["acc_mean"]) * 100)
    d["depth_std_max_pp"] = round(max(r["acc_std"] for r in depth) * 100, 2)
    d["depth_slow_ratio"] = round(depth[3]["seconds"] / max(depth[1]["seconds"], 1e-9), 1)
    best_depth = max(depth, key=lambda r: r["acc_mean"])
    d["depth_best_tag"] = best_depth["tag"]
    d["depth_best_acc"] = best_depth["acc_mean"]

    cnn, mlp = E["cnn_vs_mlp"][1], E["cnn_vs_mlp"][0]
    d["cnn_gain_pp"] = round((cnn["acc_mean"] - mlp["acc_mean"]) * 100, 2)
    d["mlp_gain_pp"] = round((mlp["acc_mean"] - depth[0]["acc_mean"]) * 100, 2)
    d["param_ratio"] = round(cnn["params"] / mlp["params"], 2)
    # seconds 是多个种子的耗时之和，要除以「轮数 × 种子数」才是单轮耗时
    def per_epoch(rec):
        runs = rec["epochs"] * max(len(rec.get("seeds") or [0]), 1)
        return round(rec["seconds"] / max(runs, 1), 2)

    d["cnn_sec_per_epoch"] = per_epoch(cnn)
    d["mlp_sec_per_epoch"] = per_epoch(mlp)

    # 训练曲线上的三个「讲故事用」的点：起手损失、第 3 轮损失、验证进入平台期的轮次
    cv = cnn.get("curve") or {}
    tl = cv.get("train_loss") or []
    va = cv.get("val_acc") or []
    d["cnn_loss_first"] = round(tl[0], 2) if tl else 0.0
    d["cnn_loss_e3"] = round(tl[2], 3) if len(tl) > 2 else 0.0
    if va:
        best = max(va)
        plateau = next((i + 1 for i, v in enumerate(va) if v >= best - 0.01), len(va))
        d["cnn_plateau_epoch"] = plateau
        d["cnn_best_val"] = round(best, 4)
    else:
        d["cnn_plateau_epoch"] = 0
        d["cnn_best_val"] = 0.0

    g = E["activation"]["layer_grads"]
    d["grad_ratio_relu_sigmoid"] = round(g["relu"][0][1] / max(g["sigmoid"][0][1], 1e-9), 2)
    acts = E["activation"]["runs"]
    d["act_spread_pp"] = round((max(r["acc_mean"] for r in acts)
                                - min(r["acc_mean"] for r in acts)) * 100, 2)
    d["act_best_tag"] = label(max(acts, key=lambda r: r["acc_mean"])["tag"])
    d["act_worst_tag"] = label(min(acts, key=lambda r: r["acc_mean"])["tag"])
    d["act_best_acc"] = max(r["acc_mean"] for r in acts)
    d["act_std_max_pp"] = round(max(r["acc_std"] for r in acts) * 100, 2)
    d["act_worst_acc"] = min(r["acc_mean"] for r in acts)

    opt = E["optimizer"]
    d["opt_best_tag"] = label(max(opt, key=lambda r: r["acc_mean"])["tag"])
    # 前 5 轮损失降幅：用来说明「谁起步快」，比主观写「最快」可靠
    d["opt_loss5"] = [round(r["curve"]["train_loss"][0] - r["curve"]["train_loss"][4], 3)
                      for r in opt]
    # 绝对降幅会被起点高低带偏（RMSProp 首轮损失本来就大），所以同时给出起止值与相对降幅
    d["opt_loss_first"] = [round(r["curve"]["train_loss"][0], 3) for r in opt]
    d["opt_loss_fifth"] = [round(r["curve"]["train_loss"][4], 3) for r in opt]
    d["opt_rel_drop"] = [round((r["curve"]["train_loss"][0] - r["curve"]["train_loss"][4])
                               / r["curve"]["train_loss"][0] * 100, 1) for r in opt]
    d["opt_first_ratio"] = round(max(d["opt_loss_first"]) / min(d["opt_loss_first"]), 1)
    d["opt_best_gap_pp"] = round((max(r["acc_mean"] for r in opt)
                                  - min(r["acc_mean"] for r in opt)) * 100, 2)
    d["opt_best_acc"] = max(r["acc_mean"] for r in opt)
    d["opt_worst_tag"] = label(min(opt, key=lambda r: r["acc_mean"])["tag"])
    d["opt_spread_pp"] = round((max(r["acc_mean"] for r in opt)
                               - min(r["acc_mean"] for r in opt)) * 100, 2)

    reg = E["regularization"]
    d["reg_gap_pp"] = [round(r["train_test_gap"] * 100, 2) for r in reg]
    d["reg_best_test"] = max(r["acc_mean"] for r in reg)
    d["reg_stop_epoch"] = reg[3].get("curve", {}).get("best_epoch", reg[3]["epochs"])

    lr = E["lr"]
    d["lr_best_tag"] = max(lr, key=lambda r: r["acc_mean"])["tag"].split("=")[1]
    d["lr_worst_tag"] = min(lr, key=lambda r: r["acc_mean"])["tag"].split("=")[1]
    d["lr_spread_pp"] = round((max(r["acc_mean"] for r in lr)
                               - min(r["acc_mean"] for r in lr)) * 100, 2)

    init = E["init"]
    zero = [r for r in init if r["tag"] == "zeros"][0]
    d["init_zero_acc"] = zero["acc_mean"]
    d["init_best_tag"] = label(max(init, key=lambda r: r["acc_mean"])["tag"])
    nz = [r["acc_mean"] for r in init if r["tag"] != "zeros"]
    d["init_nonzero_spread_pp"] = round((max(nz) - min(nz)) * 100, 2)
    d["init_spread_pp"] = round((max(r["acc_mean"] for r in init) - zero["acc_mean"]) * 100, 2)

    aug = E["augment"]
    d["augment_delta_pp"] = round((aug[1]["acc_mean"] - aug[0]["acc_mean"]) * 100, 2)

    lc = E["learning_curve"]
    d["lc_gain_pp"] = round((lc[-1]["acc_mean"] - lc[0]["acc_mean"]) * 100, 2)

    err = E["errors"]
    d["wrong_rate_p"] = round(err["n_wrong"] / R["meta"]["test"] * 100, 2)
    d["top_confusion"] = err["top_confusions"][0][0] if err["top_confusions"] else "-"
    d["top_confusion_n"] = err["top_confusions"][0][1] if err["top_confusions"] else 0

    gc = E["gradcheck"]
    d["gradcheck_mlp"] = gc["mlp"]["max_rel_err"]
    d["gradcheck_cnn"] = gc["cnn"]["max_rel_err"]
    d["gradcheck_gap_order"] = round(__import__("math").log10(1e-6 / max(gc["mlp"]["max_rel_err"], 1e-12)), 1)

    d["total_min"] = round(R["meta"]["total_seconds"] / 60, 1)
    d["n_experiments"] = 11
    d["n_tests"] = 28

    # 各种子标准差的中位数与最大值，用来说明「多大差距才算真差距」
    stds = sorted(r.get("acc_std", 0.0) for grp in
                  (E["depth"], E["activation"]["runs"], E["optimizer"], E["cnn_vs_mlp"])
                  for r in grp)
    d["std_med_pp"] = round(stds[len(stds) // 2] * 100, 2)
    d["std_max_pp"] = round(stds[-1] * 100, 2)

    R["derived"] = d
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1)
    print("派生指标已写入：")
    for k, v in d.items():
        print("  %-24s %s" % (k, v))


if __name__ == "__main__":
    main()
