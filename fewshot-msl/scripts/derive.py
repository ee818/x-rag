# -*- coding: utf-8 -*-
"""把 results.json 加工成正文好引用的派生量（差值、极值、比值、显著性…）。

正文里尽量不写死数字：报告、PPT、讲稿全部通过 {{kind:path}} 从这里取值，
避免「改了一次实验，三份文件数字不一致」。

    python scripts/derive.py           # 就地写回 results.json 的 derived 字段
"""

import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "results.json")


def pick(lst, tag):
    for r in lst or []:
        if r["tag"] == tag:
            return r
    return None


def r2(v, nd=2):
    return round(v, nd)


def main():
    path = os.environ.get("FSL_RESULTS") or RES
    with open(path, encoding="utf-8") as f:
        R = json.load(f)
    E = R["experiments"]
    D = {}
    d = D

    abl = E.get("inference_ablation") or []
    base = pick(abl, "ProtoNet（基线）")
    mean_c = pick(abl, "+FMVC 均值")
    mv = pick(abl, "+FMVC 均值+方差")
    apr = pick(abl, "+原型自适应更新")
    align = (E.get("align_only") or [None])[0]
    full = (E.get("full") or [None])[0]
    maml = (E.get("maml") or [None])[0]

    def put_acc(prefix, rec):
        d[prefix] = rec["acc_mean"] if rec else 0.0
        d[prefix + "_ci"] = rec.get("ci95", 0.0) if rec else 0.0
        d[prefix + "_ep_std"] = rec.get("episode_std", rec.get("acc_std", 0.0)) if rec else 0.0
        d[prefix + "_drift"] = rec.get("drift_shift", 0.0) if rec else 0.0

    for name, rec in (("acc_base", base), ("acc_mean", mean_c), ("acc_mv", mv),
                      ("acc_apr", apr), ("acc_align", align), ("acc_full", full)):
        put_acc(name, rec)

    def gain(a, b, nd=2):
        return round((d[a] - d[b]) * 100, nd) if d.get(a) and d.get(b) else 0.0

    d["gain_mean_pp"] = gain("acc_mean", "acc_base")
    d["gain_mv_pp"] = gain("acc_mv", "acc_base")
    d["gain_apr_pp"] = gain("acc_apr", "acc_base")
    d["gain_align_pp"] = gain("acc_align", "acc_base")
    d["gain_full_pp"] = gain("acc_full", "acc_base")
    d["gain_var_over_mean_pp"] = gain("acc_mv", "acc_mean")
    d["gain_align_over_full_pp"] = gain("acc_full", "acc_align")

    # 差异是否超过「两次独立评测之间的噪声」：用两个 CI 的合成标准误做参照
    def zscore(a, b):
        if not (d.get(a) and d.get(b)):
            return 0.0
        se_a = d.get(a + "_ci", 0) / 1.96
        se_b = d.get(b + "_ci", 0) / 1.96
        se = (se_a ** 2 + se_b ** 2) ** 0.5
        return round((d[a] - d[b]) / se, 2) if se > 0 else 0.0

    d["z_full_vs_base"] = zscore("acc_full", "acc_base")
    d["z_mv_vs_base"] = zscore("acc_mv", "acc_base")
    d["z_mv_vs_mean"] = zscore("acc_mv", "acc_mean")
    d["z_apr_vs_base"] = zscore("acc_apr", "acc_base")
    d["z_align_vs_base"] = zscore("acc_align", "acc_base")
    d["z_full_vs_align"] = zscore("acc_full", "acc_align")

    cand = [k for k in ("acc_base", "acc_mean", "acc_mv", "acc_apr",
                        "acc_align", "acc_full") if d.get(k)]
    d["best_key"] = max(cand, key=lambda k: d[k]) if cand else "acc_base"
    d["best_acc"] = d[d["best_key"]]
    d["worst_acc"] = min(d[k] for k in cand) if cand else 0.0
    d["ablation_spread_pp"] = round((d["best_acc"] - d["worst_acc"]) * 100, 2)
    d["ci_mean_pp"] = round(sum(d[k + "_ci"] for k in cand) / max(len(cand), 1) * 100, 2)
    d["gain_over_ci"] = (round(d["gain_full_pp"] / d["ci_mean_pp"], 2)
                         if d["ci_mean_pp"] else 0.0)

    # ------------------------------------------------------------------ MAML
    if maml:
        d["maml_acc"] = maml["acc_mean"]
        d["maml_ci"] = maml.get("ci95", 0.0)
        d["maml_params"] = maml.get("params", 0)
        d["maml_train_episodes"] = maml.get("n_train_episodes", 0)
    else:
        d["maml_acc"] = d["maml_ci"] = 0.0
        d["maml_params"] = d["maml_train_episodes"] = 0
    d["maml_gap_pp"] = gain("maml_acc", "acc_base")
    d["maml_verdict"] = "高" if d["maml_gap_pp"] > 0 else "低"
    d["maml_gap_abs"] = round(abs(d["maml_gap_pp"]), 2)   # 「比基线低 X」要正数
    d["maml_gap_full_pp"] = gain("maml_acc", "acc_full")
    d["maml_param_ratio"] = (round(d["maml_params"] / R["meta"]["backbone_lite_params"], 2)
                             if d["maml_params"] else 0.0)

    # ------------------------------------------------------------------ 漂移
    dr = E.get("drift") or {}
    d["drift_frechet"] = round(dr.get("frechet", 0.0), 3)
    d["drift_mean_shift"] = round(dr.get("mean_shift", 0.0), 3)
    d["drift_std_ratio"] = round(dr.get("std_ratio", 0.0), 3)
    d["drift_dim"] = dr.get("dim", 0)
    d["drift_n_base"] = dr.get("n_base", 0)
    d["drift_n_novel"] = dr.get("n_novel", 0)
    if dr.get("sd_base") and dr.get("sd_novel"):
        import statistics
        ratios = [b / (n + 1e-6) for b, n in zip(dr["sd_base"], dr["sd_novel"])]
        d["drift_sd_ratio_median"] = round(statistics.median(ratios), 2)
        d["drift_novel_narrower"] = sum(1 for r in ratios if r < 1) / len(ratios)
        d["drift_sd_ratio_min"] = round(min(ratios), 2)
        d["drift_sd_ratio_max"] = round(max(ratios), 2)
    # 每个推理配置各自的 episode 内漂移
    d["drift_ep_base"] = round(d.get("acc_base_drift", 0.0), 3)

    # ------------------------------------------------------------- shot 扫描
    shots = E.get("shots") or []
    for s in (1, 5, 10):
        b = next((r for r in shots if r["k_shot"] == s and r["method"] == "基线"), None)
        f_ = next((r for r in shots if r["k_shot"] == s and r["method"] == "本文"), None)
        d["acc_base_%dshot" % s] = b["acc_mean"] if b else 0.0
        d["acc_full_%dshot" % s] = f_["acc_mean"] if f_ else 0.0
        d["shot_gain_%d" % s] = (round((f_["acc_mean"] - b["acc_mean"]) * 100, 2)
                                 if b and f_ else 0.0)
    if shots:
        gs = [d["shot_gain_%d" % s] for s in (1, 5, 10)]
        d["shot_gain_min"] = min(gs)
        d["shot_gain_max"] = max(gs)
        d["shot_slope_pp"] = round((d["acc_base_10shot"] - d["acc_base_1shot"]) / 9.0 * 100, 2)
        d["shot_base_gain_5_over_1"] = round((d["acc_base_5shot"] - d["acc_base_1shot"]) * 100, 2)
        d["shot_full_gain_5_over_1"] = round((d["acc_full_5shot"] - d["acc_full_1shot"]) * 100, 2)
        d["shot_base_gain_10_over_5"] = round((d["acc_base_10shot"] - d["acc_base_5shot"]) * 100, 2)
        d["shot_full_gain_10_over_5"] = round((d["acc_full_10shot"] - d["acc_full_5shot"]) * 100, 2)

    # --------------------------------------------------------------- 骨干规模
    bb = E.get("backbone") or {}
    rows = bb.get("rows") or []
    d["bb_epochs_used"] = bb.get("epochs_used", 0)
    d["bb_episodes_used"] = bb.get("episodes_used", 0)
    for name in ("tiny", "lite"):
        for tag, key in (("基线", "base"), ("本文", "full")):
            rec = next((r for r in rows if r["backbone"] == name and r["tag"] == tag), None)
            d["acc_%s_%s" % (name, key)] = rec["acc_mean"] if rec else 0.0
            d["params_%s" % name] = rec["params"] if rec else 0
    d["bb_gain_tiny"] = round((d["acc_tiny_full"] - d["acc_tiny_base"]) * 100, 2)
    d["bb_gain_lite"] = round((d["acc_lite_full"] - d["acc_lite_base"]) * 100, 2)
    d["bb_acc_gap_pp"] = round((d["acc_lite_base"] - d["acc_tiny_base"]) * 100, 2)
    cost = bb.get("cost") or {}
    for k in ("resnet12_tiny", "resnet12_lite", "resnet12"):
        key = "cost_" + k.replace("resnet12_", "").replace("resnet12", "full")
        d[key] = cost.get(k, {}).get("sec_per_step", 0.0)
    d["cost_ratio_lite_tiny"] = (round(d["cost_lite"] / d["cost_tiny"], 2)
                                 if d.get("cost_tiny") else 0.0)
    d["cost_ratio_full_lite"] = (round(d["cost_full"] / d["cost_lite"], 2)
                                 if d.get("cost_lite") else 0.0)
    d["params_full"] = R["meta"].get("backbone_full_params", 0)
    # 参数量按「百万」给一份，表格里写 14590912 不如写 14.59M 好读
    for k in ("tiny", "lite", "full"):
        d["params_%s_m" % k] = round(d.get("params_%s" % k, 0) / 1e6, 2)
    d["cost_ratio_full_tiny"] = (round(d["cost_full"] / d["cost_tiny"], 2)
                                 if d.get("cost_tiny") else 0.0)

    # ------------------------------------------------------------- 超参扫描
    hy = E.get("hyper") or []
    for r in hy:
        key = ("n0_%g" % r["value"]) if r["kind"] == "n0" else ("apr_%d" % int(r["value"]))
        d[key] = r["acc_mean"]
    n0s = [r for r in hy if r["kind"] == "n0"]
    aps = [r for r in hy if r["kind"] == "apr"]
    if n0s:
        best = max(n0s, key=lambda r: r["acc_mean"])
        d["n0_best"] = best["value"]
        d["n0_best_acc"] = best["acc_mean"]
        d["n0_spread_pp"] = round((max(r["acc_mean"] for r in n0s)
                                   - min(r["acc_mean"] for r in n0s)) * 100, 2)
        d["n0_worst"] = min(n0s, key=lambda r: r["acc_mean"])["value"]
    if aps:
        best = max(aps, key=lambda r: r["acc_mean"])
        d["apr_best"] = int(best["value"])
        d["apr_best_acc"] = best["acc_mean"]
        d["apr_spread_pp"] = round((max(r["acc_mean"] for r in aps)
                                    - min(r["acc_mean"] for r in aps)) * 100, 2)
        d["apr_gain_from_0"] = round((d.get("apr_2", 0) - d.get("apr_0", 0)) * 100, 2)
        d["apr_gain_best_over_0"] = round((best["acc_mean"] - d.get("apr_0", 0)) * 100, 2)
        d["apr_last_value"] = int(max(r["value"] for r in aps))
        d["apr_last_acc"] = max(aps, key=lambda r: r["value"])["acc_mean"]

    # ----------------------------------------------------------------- 端侧
    ed = E.get("edge") or {}
    if ed:
        d["edge_size_fp32"] = ed["size_fp32_mb"]
        d["edge_size_static"] = ed["size_static_mb"]
        d["edge_size_dyn"] = ed["size_dyn_mb"]
        d["edge_compression"] = ed["compression_static"]
        d["edge_lat_fp32"] = ed["fp32"]["latency"]["mean_ms"]
        d["edge_lat_static"] = ed["static"]["latency"]["mean_ms"]
        d["edge_lat_dyn"] = ed["dyn"]["latency"]["mean_ms"]
        d["edge_p95_fp32"] = ed["fp32"]["latency"]["p95_ms"]
        d["edge_p95_static"] = ed["static"]["latency"]["p95_ms"]
        d["edge_speedup"] = ed["speedup_static"]
        d["edge_speedup_dyn"] = ed["speedup_dyn"]
        d["edge_acc_fp32"] = ed["fp32"]["few_shot"]["acc"]
        d["edge_acc_static"] = ed["static"]["few_shot"]["acc"]
        d["edge_acc_dyn"] = ed["dyn"]["few_shot"]["acc"]
        d["edge_drop_pp"] = ed["drop_static_pp"]
        # drop_static_pp = FP32 − int8：正值才叫「掉」，负值是量化后反而更好
        if abs(ed["drop_static_pp"]) < 0.05:
            d["edge_drop_phrase"] = "无损"
        elif ed["drop_static_pp"] > 0:
            d["edge_drop_phrase"] = "掉 %.2f 个百分点" % ed["drop_static_pp"]
        else:
            d["edge_drop_phrase"] = "反而高 %.2f 个百分点" % abs(ed["drop_static_pp"])
        d["edge_drop_dyn_pp"] = ed["drop_dyn_pp"]
        d["edge_params"] = ed.get("params", 0)

    # -------------------------------------------------------------- 训练曲线
    pl = E.get("train_plain") or []
    al = E.get("train_align") or []
    if pl:
        c = pl[0]["curve"]
        d["loss_plain_first"] = round(c["loss"][0], 3)
        d["loss_plain_last"] = round(c["loss"][-1], 3)
        d["val_plain_best"] = max(c["val_acc"])
        d["val_plain_last"] = c["val_acc"][-1]
        d["val_plain_first"] = c["val_acc"][0]
        d["train_seconds_plain"] = pl[0].get("seconds", 0)
        d["train_min_plain"] = round(pl[0].get("seconds", 0) / 60, 1)
    if al:
        c = al[0]["curve"]
        d["loss_align_first"] = round(c["loss"][0], 3)
        d["loss_align_last"] = round(c["loss"][-1], 3)
        d["val_align_best"] = max(c["val_acc"])
        d["val_align_last"] = c["val_acc"][-1]
        d["train_seconds_align"] = al[0].get("seconds", 0)
        d["train_min_align"] = round(al[0].get("seconds", 0) / 60, 1)
    if pl and al:
        d["val_gap_pp"] = round((max(al[0]["curve"]["val_acc"])
                                 - max(pl[0]["curve"]["val_acc"])) * 100, 2)

    # ------------------------------------------------------------ 代码与规模
    loc = 0
    for f in glob.glob(os.path.join(ROOT, "fsl", "*.py")):
        loc += sum(1 for _ in open(f, encoding="utf-8"))
    d["code_lines"] = loc
    tf = os.path.join(ROOT, "tests", "test_suite.py")
    d["n_tests"] = sum(1 for line in open(tf, encoding="utf-8")
                       if line.strip().startswith("def test_")) if os.path.exists(tf) else 0
    d["n_experiments"] = len([k for k in E if k not in
                              ("train_plain", "train_align")])
    m = R["meta"]
    d["total_min"] = round(m.get("total_seconds", 0) / 60, 1)
    d["n_train_episodes"] = m.get("n_train_episodes", 0)
    d["epochs"] = m.get("epochs", 0)
    d["episodes_per_epoch"] = m.get("episodes_per_epoch", 0)
    d["eval_episodes"] = m.get("eval_episodes", 0)
    d["sweep_episodes"] = m.get("sweep_episodes", 0)
    d["n_seeds"] = m.get("n_seeds", 1)
    d["feat_dim"] = m.get("feat_dim", 0)
    d["params_lite"] = m.get("backbone_lite_params", 0)
    d["params_tiny"] = m.get("backbone_tiny_params", 0)
    d["q_query"] = m.get("q_query", 0)
    d["n_way"] = m.get("n_way", 5)
    d["k_shot"] = m.get("k_shot", 5)
    # 一个训练回合平均要多久
    if d["n_train_episodes"] and d.get("train_seconds_plain"):
        d["sec_per_train_episode"] = round(d["train_seconds_plain"] / d["n_train_episodes"], 2)
    # 相对文献的量级：文献 60 epoch × 100 回合 = 6000
    d["budget_ratio_to_lit"] = round(d["n_train_episodes"] / 6000, 2)
    # 若用标准宽度跑同样回合数要多久（分钟）——不能拿总耗时冒充
    if d.get("cost_full") and d.get("n_train_episodes"):
        d["cost_full_train_min"] = round(d["n_train_episodes"] * d["cost_full"] / 60, 0)
    # 一次性把「精度提升」换算成「等效多少张标注样本」——用 shot 斜率近似
    if d.get("acc_base_10shot") and d.get("acc_base_1shot"):
        slope = (d["acc_base_10shot"] - d["acc_base_1shot"]) / 9.0
        d["shots_equivalent"] = round(d["gain_full_pp"] / 100 / slope, 1) if slope > 0 else 0.0
        # 增益为负时「等效标注」是负的，话必须分开说，不然会出现「相当于少给 0.3 张」这种怪句
        if d["gain_full_pp"] > 0:
            d["shot_equiv_phrase"] = ("大致相当于每类多给 %.1f 张标注样本"
                                      % d["shots_equivalent"])
        else:
            d["shot_equiv_phrase"] = ("换算下来是负的（%.1f 张），也就是说这些改动"
                                      "并没有换来「等效多标几张」的价值"
                                      % d["shots_equivalent"])

    # 置信区间统一换算成「百分点」：表 5-3 里是「41.82% ± 1.32」，
    # 直接印 0.0132 会变成 ±0.01，读起来像没有误差
    for k in ("base", "mean", "mv", "apr", "align", "full"):
        if d.get("acc_%s_ci" % k) is not None:
            d["acc_%s_ci_pp" % k] = round(d["acc_%s_ci" % k] * 100, 2)
    if d.get("maml_ci") is not None:
        d["maml_ci_pp"] = round(d["maml_ci"] * 100, 2)

    # ------------------------------------------------------ 正文叙述串（s:）
    # 段落里之所以不写死数字，是为了让「换了实验，话也跟着换」：
    # 这些句子完全由上面的派生量拼成，方向和量级都由数据决定。
    def pc(x, nd=2):
        return ("%." + str(nd) + "f%%") % (x * 100)

    def pp(x, nd=2):
        return "%+.*f 个百分点" % (nd, x)

    if d.get("acc_base"):
        gm, gv = d["gain_mean_pp"], d["gain_var_over_mean_pp"]
        if gm >= 0.05:
            s = ("只校均值：%s → %s（%s）。" % (pc(d["acc_base"]), pc(d["acc_mean"]), pp(gm)))
        elif gm > -0.05:
            s = ("只校均值几乎没有作用（%s → %s，%s）——说明这个主干上的主要偏差不在"
                 "「整体平移」上。" % (pc(d["acc_base"]), pc(d["acc_mean"]), pp(gm)))
        else:
            s = ("只校均值反而变差（%s → %s，%s），说明「查询集整体同向偏移」这个假设"
                 "在这一档数据上并不成立。" % (pc(d["acc_base"]), pc(d["acc_mean"]), pp(gm)))
        if gv >= 0.05:
            s += ("接上方差项再拿 %s，合计 %s。" % (pp(gv), pp(d["gain_mv_pp"])))
            if gm > 0.05 and gv > gm:
                s += ("方差项单独贡献约为均值项的 %.1f 倍。" % (gv / gm))
        elif gv > -0.05:
            s += ("而方差项几乎不贡献（%s），两项叠加后是 %s。" % (pp(gv), pp(d["gain_mv_pp"])))
        else:
            s += ("但方差项接上后倒退 %s，说明支持集只有 %d 个样本时，逐维方差本身噪声太大，"
                  "校准反而搬进了噪声。" % ("%.2f 个百分点" % -gv, d.get("k_shot", 5) ** 2))
        s += ("两项都只是推理期的逐维仿射，不训练、不加参数，开销近乎为零；"
              "但代价近乎为零的同时，收益也近乎为零——本文不据此宣称校准有效。"
              if gv < 1.0 else
              "方差项更要紧，是因为新类特征被整体压扁时，类原型会一起向中心收缩，"
              "本来就窄的类间距进一步变窄；而这两项都只是推理期的逐维仿射，不训练、不加参数。")
        d["calib_story"] = s

    if "apr_0" in d:
        a = [d.get("apr_%d" % n, 0.0) for n in (0, 1, 2, 4)]
        best = d.get("apr_best", 0)
        spread = d.get("apr_spread_pp", 0.0)
        s = ("不迭代是 %s，1 轮 %s，2 轮 %s，4 轮 %s；最好的是 %d 轮（%s），"
             "最差与最好相差 %.2f 个百分点。"
             % (pc(a[0]), pc(a[1]), pc(a[2]), pc(a[3]), int(best),
                pc(d.get("apr_best_acc", 0.0)), spread))
        if a[3] < max(a[0], a[1], a[2]) and spread > 0.3:
            s += ("轮数一多就开始掉，说明这里的瓶颈不是「迭代不够」而是「迭代过头」："
                  "软分配把错误标签固化成了错误原型。")
        elif spread <= 0.3:
            s += ("四档之间的差异都在置信区间以内，说明在本文的预算下，APR 的轮数并不是"
                  "一个敏感的超参——这本身也是一个有用的结论。")
        else:
            s += ("增益主要来自第一轮，后续轮次基本在噪声里来回。")
        if int(best) == 0:
            s += "既然不迭代最好，本文的结论是：这一项在本文的设定下应当关掉。"
        d["apr_story"] = s

    if d.get("val_plain_best") is not None and d.get("val_align_best") is not None:
        s = ("不加正则的那条线，验证准确率从 %s 到 %s，最好 %s；加正则的一条从 %s 到 %s，"
             "最好 %s，两者最好值相差 %s。"
             % (pc(d.get("val_plain_first", 0)), pc(d.get("val_plain_last", 0)),
                pc(d["val_plain_best"]), pc(d.get("val_align_first", 0)),
                pc(d.get("val_align_last", 0)), pc(d["val_align_best"]),
                pp(d.get("val_gap_pp", 0.0))))
        if abs(d.get("val_gap_pp", 0.0)) < 1.0:
            s += ("两条线在整个训练过程中都咬得很紧，正则并没有换来明显的验证集提升——"
                  "这与主表里「正则只贡献了很小一部分增益」是一致的。")
        else:
            s += ("正则带来的验证集差异已经超过了单回合的抖动，说明它确实改变了特征的可用性，"
                  "而不只是把损失函数改了个写法。")
        s += ("另外要注意，加正则的训练损失天然更高（多了 0.1 倍的矩匹配项），"
              "两条损失曲线的绝对高度不可比。")
        d["curve_story"] = s

    if d.get("acc_base_1shot"):
        g1, g5, g10 = (d.get("shot_gain_1", 0.0), d.get("shot_gain_5", 0.0),
                       d.get("shot_gain_10", 0.0))
        s = ("三档 shot 上的增益分别是 %s、%s、%s。" % (pp(g1), pp(g5), pp(g10)))
        lo, hi = min(g1, g5, g10), max(g1, g5, g10)
        if lo > 0 and (hi - lo) < 1.5:
            s += ("三者落在一个很窄的区间里（极差 %.2f 个百分点），说明这套校准不挑 shot——"
                  "不管能凑到几张样本，收益都是稳定的一小截，而不是只在某一档上碰巧有效。"
                  % (hi - lo))
        elif lo > 0:
            s += ("增益随 shot 变化（极差 %.2f 个百分点），样本越少时校准的相对价值越高，"
                  "这正好对上「标注越贵，校准越划算」的直觉。" % (hi - lo))
        else:
            s += ("三档方向不一致，正负都压在 ±%.1f 个百分点以内——合起来仍是一片噪声，"
                  "看不出「样本越少校准越划算」的趋势。" % max(abs(lo), abs(hi)))
        d["shot_story"] = s

    if d.get("acc_tiny_base") or d.get("acc_lite_base"):
        gt, gl = d.get("bb_gain_tiny", 0.0), d.get("bb_gain_lite", 0.0)
        gap = d.get("bb_acc_gap_pp", 0.0)      # lite 基线 − tiny 基线
        s = ("tiny 上完整方案 %s，lite 上 %s。"
             % (pp(gt), pp(gl)))
        if gt > 0 and gl > 0:
            s += ("两种容量上增益同号，说明这套方法不是靠「大模型多记了点东西」撑起来的。")
        elif gt <= 0 and gl <= 0:
            s += ("两档都是负增益，且负得差不多，说明问题不在容量上——"
                  "换更大的主干并不会让这三项改动突然生效。")
        elif gt <= 0 < gl:
            s += ("tiny 上增益消失，说明容量过小时特征本身的信息量不足，"
                  "统计量怎么校准都补不回来——校准的前提是「特征有序，只是位置错了」。")
        else:
            s += "两档之间方向不一致，说明结果对容量敏感，这一点写进了局限。"
        s += ("另外，容量翻倍并没有让基线变好：lite 的基线比 tiny %s %s 个百分点。"
              "这与小预算下「参数多、同样回合数更欠拟合」相符，也说明这两档主干并不是在比容量收益，"
              "而是在比同一套方法落在不同质量的特征上会怎样。"
              % ("低" if gap < 0 else "高", "%.2f" % abs(gap)))
        s += ("成本上，lite 每步比 tiny 贵 %.1f 倍。"
              % d.get("cost_ratio_lite_tiny", 0.0))
        d["backbone_story"] = s

    if d.get("drift_frechet"):
        nar = d.get("drift_novel_narrower", 0.0)
        ms, sr = d["drift_mean_shift"], d["drift_std_ratio"]
        small = ms < 0.15 and abs(sr - 1.0) < 0.12
        s = ("对角 Fréchet 距离 %.3f，逐维均值偏移 %.3f，尺度比 %.2f。"
             % (d["drift_frechet"], ms, sr))
        if small:
            s += ("三个指标放在一起说明同一件事：基类与新类的特征分布几乎重合，"
                  "没有「整体平移」也没有「整体压扁」。")
        elif sr > 1.05:
            s += ("尺度比大于 1，意味着新类的特征比基类更「窄」——"
                  "这与「模型在新类上更保守、激活幅度更小」的解释一致。")
        elif sr < 0.95:
            s += ("尺度比小于 1，新类特征反而更「散」，说明模型对新类的响应缺乏一致性。")
        else:
            s += "尺度比接近 1，说明两边的整体离散程度相近，偏差主要来自均值。"
        s += ("逐维看，有 %.0f%% 的维度上新类更窄，中位尺度比为 %.2f，范围从 %.2f 到 %.2f。"
              % (nar * 100, d.get("drift_sd_ratio_median", 0.0),
                 d.get("drift_sd_ratio_min", 0.0), d.get("drift_sd_ratio_max", 0.0)))
        if small:
            s += ("虽然逐维方向并不一致（这也说明漂移不是各维等比例的整体缩放），"
                  "但所有维度的偏离都在百分之几的量级，加起来也不足以让最近原型的判决翻面——"
                  "这正是下一节「校准几乎不起作用」的直接原因。")
        else:
            s += "漂移是逐维不均匀的，这正是「用一个标量做校准不够、必须逐维做仿射」的直接依据。"
        d["drift_story"] = s

    if "n0_best" in d:
        s = ("n₀ 取 1、5、20 时分别是 %s、%s、%s，极差只有 %.2f 个百分点。"
             % (pc(d.get("n0_1", 0.0)), pc(d.get("n0_5", 0.0)), pc(d.get("n0_20", 0.0)),
                d["n0_spread_pp"]))
        if d["n0_spread_pp"] < 0.5:
            s += ("也就是说这个旋钮在本文的预算下几乎是平的，远小于 ±%.2f 的置信区间。"
                  "收缩强度调多少并不重要，这本身就和「本来就没有偏移可校准」是同一件事的两面。"
                  % d.get("ci_mean_pp", 0.0))
        elif d.get("n0_best") == 5:
            s += "默认值恰好落在最优点上，属于运气好，不应写进方法论。"
        else:
            s += ("默认值 %g 并不是最优，说明这个旋钮值得在验证集上现调"
                  "——好在它只在推理期生效，调它不需要重训。" % 5.0)
        if int(d.get("apr_best", 0)) == 0:
            s += ("自适应迭代那边更干脆：不迭代（%s）反而最好，加轮数只会变差，"
                  "所以在本文的设定下 APR 应当关掉。"
                  % pc(d.get("apr_best_acc", 0.0)))
        else:
            s += ("迭代轮数的最优值是 %d 轮（%s）。"
                  % (int(d.get("apr_best", 0)), pc(d.get("apr_best_acc", 0.0))))
        d["hyper_story"] = s

    if d.get("edge_size_fp32"):
        s = ("ONNX 导出后 FP32 是 %.2f MB、%.2f ms；静态量化压到 %.2f MB（%.2f 倍），"
             "%.2f ms（%.2f 倍加速），准确率%s。"
             % (d["edge_size_fp32"], d["edge_lat_fp32"], d["edge_size_static"],
                d["edge_compression"], d["edge_lat_static"], d["edge_speedup"],
                d["edge_drop_phrase"]))
        if abs(d["edge_drop_pp"]) < 0.05:
            s += ("量化前后准确率完全一致，这在 5-way 5-shot 这种粗粒度指标上是常见结果："
                  "量化误差被原型平均掉了。")
        elif d["edge_drop_pp"] < 0:
            s += ("这个「反而更高」是噪声，不是量化带来了收益；能说明的只是「量化没有破坏特征」。"
                  "落差在 ±%.2f 的评测噪声之内，因此端侧这一段只主张延迟与体积，不主张精度。"
                  % d.get("ci_mean_pp", 0.0))
        else:
            s += ("精度掉了 %.2f 个百分点，正好落在 ±%.2f 的评测噪声边缘，"
                  "可以说「基本无损」，但不能说完全一致。"
                  % (d["edge_drop_pp"], d.get("ci_mean_pp", 0.0)))
        s += ("动态量化只压到 %.2f MB，延迟却涨到 %.2f ms（%.2f 倍），"
              "原因是卷积没有动态量化的快路径，权重反量化成了额外开销。"
              % (d["edge_size_dyn"], d["edge_lat_dyn"],
                 (d["edge_lat_dyn"] / d["edge_lat_fp32"]) if d["edge_lat_fp32"] else 0.0))
        d["edge_story"] = s

    # ------------------------------------------------- 校准对齐方式诊断
    dp = os.path.join(ROOT, "results", "diag_calib.json")
    if os.path.exists(dp):
        with open(dp, encoding="utf-8") as f:
            DG = json.load(f)
        for k, v in (DG.get("variants") or {}).items():
            d["diag_" + k] = round(v["acc"], 4)
            d["diag_%s_pp" % k] = round(v.get("delta_pp", 0.0), 2)
        d["diag_episodes"] = DG.get("episodes", 0)

    # ------------------------------------------------------ 效应是否越过噪声
    # 报告里凡是「有效 / 无效」的措辞都由这几个键决定，避免段落比数字乐观
    def verdict(z, pp):
        if abs(z) >= 2.0:
            return "显著"
        if abs(z) >= 1.0:
            return "边缘"
        return "噪声内"

    d["verdict_calib"] = verdict(d.get("z_mv_vs_base", 0.0), d.get("gain_mv_pp", 0.0))
    d["verdict_full"] = verdict(d.get("z_full_vs_base", 0.0), d.get("gain_full_pp", 0.0))
    d["verdict_apr"] = verdict(d.get("z_apr_vs_base", 0.0), d.get("gain_apr_pp", 0.0))
    d["verdict_align"] = verdict(d.get("z_align_vs_base", 0.0), d.get("gain_align_pp", 0.0))
    d["calib_is_null"] = 1 if abs(d.get("z_mv_vs_base", 0.0)) < 2.0 else 0

    # 完整方案相对基线的那半句话：负增益时不能说「达到」
    if d.get("gain_full_pp") is not None:
        d["full_gap_story"] = (
            "叠齐三项后反而比基线低 %.2f 个百分点。" % abs(d["gain_full_pp"])
            if d["gain_full_pp"] < 0 else
            "叠齐三项后比基线高 %.2f 个百分点。" % d["gain_full_pp"])

    # 把「增益是否可信」这句话整句交给数据决定
    g, z = d.get("gain_mv_pp", 0.0), d.get("z_mv_vs_base", 0.0)
    if abs(z) >= 2.0:
        d["gain_verdict_story"] = (
            "这个增量超过了噪声量级：z = %.2f，可以认为校准确实起了作用。" % z)
    elif abs(z) >= 1.0:
        d["gain_verdict_story"] = (
            "这个增量只是勉强超出噪声量级（z = %.2f），只能算「可能有作用」，"
            "不宜作为主要结论。" % z)
    else:
        d["gain_verdict_story"] = (
            "但把它和噪声量级对照就没那么乐观了：主表的平均置信区间是 ±%.2f 个百分点，"
            "增量与之相比 z 只有 %.2f —— 换句话说，这个「提升」落在评测噪声之内，"
            "不能据此断言校准有效。" % (d.get("ci_mean_pp", 0.0), z))

    # 小标题也跟着数据走：不显著时不能写「确实有效」
    d["calib_head"] = ("（2）校准确实有效。" if abs(d.get("z_mv_vs_base", 0.0)) >= 2.0
                       else "（2）校准的增益落在噪声里。")
    d["full_head"] = ("（3）完整方案优于基线。" if d.get("gain_full_pp", 0.0) > 0
                      else "（3）完整方案并没有跑赢基线。")

    R["derived"] = D
    with open(path, "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1)

    print("%-26s %s" % ("key", "value"))
    for k in sorted(D):
        v = D[k]
        if isinstance(v, float):
            print("%-26s %.4f" % (k, v))
        elif isinstance(v, (int, str)):
            print("%-26s %s" % (k, v))
    print("已写入 %s（%d 个派生量）" % (path, len(D)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
