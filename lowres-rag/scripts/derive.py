"""把 results/*.json 里的实验数字，压成报告正文可以直接引用的派生量。

设计原则：正文里一个数字都不手写，全部走 {{p:derived.xxx}}。
这样「正文与实测一致」不需要靠人盯着，靠脚本保证。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from xrag.data import DATA

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def load(name: str) -> dict:
    p = RES / name
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def pick(d: dict, *path, default=None):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def pp(a, b) -> float:
    """两个百分点之差。"""
    if a is None or b is None:
        return 0.0
    return round(float(a) - float(b), 2)


def main():
    retr = load("retrieval.json")
    ft = load("retrieval_ft.json")
    gen = load("generation.json")
    llm = load("llm.json")

    s = retr.get("summary", {})
    f = ft.get("summary", {})
    d: dict = {}

    # ---------------- 检索：第一期（零样本）
    d["kb_size"] = retr.get("kb_size", 0)
    # 噪声段落：直接数知识库里的 is_target 标记，不按比例估算
    _kb = ROOT / "data" / "kb.jsonl"
    if _kb.exists():
        with _kb.open(encoding="utf-8") as _f:
            d["kb_noise"] = sum(
                1 for _l in _f if _l.strip() and not json.loads(_l).get("is_target")
            )
    else:
        d["kb_noise"] = 0
    d["n_test"] = retr.get("n_examples", 0)
    for key, name in (("bm25_cross", "bm25"), ("bm25_mono", "bm25_mono"),
                      ("dense_zero", "zero"), ("dense_zero_en", "zero_en"),
                      ("hybrid_zero", "hybrid"),
                      ("dense_zero_maxsim", "zero_maxsim"),
                      ("hybrid_zero_maxsim", "hybrid_maxsim")):
        v = s.get(key, {})
        d["r1_" + name] = v.get("recall@1")
        d["r10_" + name] = v.get("recall@10")
        d["mrr_" + name] = v.get("mrr@10")
        d["ndcg_" + name] = v.get("ndcg@10")

    # ---------------- 检索：第二期（对比微调）
    for key, name in (("dense_ft", "ft"), ("dense_ft_en", "ft_en"),
                      ("dense_ft_maxsim", "ft_maxsim"),
                      ("hybrid_ft", "hybrid_ft")):
        v = f.get(key, {})
        d["r1_" + name] = v.get("recall@1")
        d["r10_" + name] = v.get("recall@10")
        d["mrr_" + name] = v.get("mrr@10")

    # ---------------- 差值（报告里最关键的几张对比）
    d["d_ft_zero"] = pp(d.get("r1_ft"), d.get("r1_zero"))
    d["rel_ft_zero"] = (round(100 * (float(d["r1_ft"]) / float(d["r1_zero"]) - 1), 1)
                        if d.get("r1_ft") and d.get("r1_zero") else None)
    d["d_ft_bm25"] = pp(d.get("r1_ft"), d.get("r1_bm25"))
    d["d_zero_bm25"] = pp(d.get("r1_zero"), d.get("r1_bm25"))
    d["d_zero_en_zero"] = pp(d.get("r1_zero_en"), d.get("r1_zero"))
    d["d_ft_en_ft"] = pp(d.get("r1_ft_en"), d.get("r1_zero_en"))
    d["d_ft_maxsim_ft"] = pp(d.get("r1_ft_maxsim"), d.get("r1_ft"))
    d["d_ft_hybrid_bm25"] = pp(d.get("r1_hybrid_ft"), d.get("r1_bm25"))
    d["gap_ft_mono"] = pp(d.get("r1_bm25_mono"), d.get("r1_ft"))
    d["gap_zero_mono"] = pp(d.get("r1_bm25_mono"), d.get("r1_zero"))
    d["d_zero_maxsim_zero"] = pp(d.get("r1_zero_maxsim"), d.get("r1_zero"))
    d["d_hybrid_zero"] = pp(d.get("r1_hybrid"), d.get("r1_zero"))
    d["ratio_zero_bm25"] = round(float(d["r1_zero"]) / float(d["r1_bm25"]), 2) \
        if d.get("r1_zero") and d.get("r1_bm25") else None

    # ---------------- 逐语言（重点是 swa：训练时完全没出现过的语言）
    langs = ["swa", "yor", "hau", "twi"]
    for lang in langs:
        z = pick(s, "dense_zero", "by_lang", lang, default={}) or {}
        n = pick(s, "bm25_cross", "by_lang", lang, default={}) or {}
        t = pick(f, "dense_ft", "by_lang", lang, default={}) or {}
        d["r1_zero_" + lang] = z.get("recall@1")
        d["r1_bm25_" + lang] = n.get("recall@1")
        d["r1_ft_" + lang] = t.get("recall@1")
        d["d_ft_zero_" + lang] = pp(t.get("recall@1"), z.get("recall@1"))
    trained = [l for l in langs if l != "swa"]
    seen = [d.get("d_ft_zero_" + l) for l in trained if d.get("d_ft_zero_" + l) is not None]
    d["d_ft_zero_seen_mean"] = round(sum(seen) / len(seen), 2) if seen else None
    d["d_ft_zero_swa"] = d.get("d_ft_zero_swa")

    # ---------------- 字面匹配靠什么活着：按问题里有没有专有名词切开
    rk_p = RES / "rankings.jsonl"
    if rk_p.exists():
        rk = [json.loads(l) for l in rk_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        gold = {e["ex_id"]: e["gold_pid"]
                for e in (json.loads(l) for l in
                          (DATA / "examples.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
        ent = [r for r in rk if re.search(r"\b[A-Z][a-zA-Z'’-]{2,}", r["question"] or "")]
        noent = [r for r in rk if not re.search(r"\b[A-Z][a-zA-Z'’-]{2,}", r["question"] or "")]
        d["pct_ent"] = round(100 * len(ent) / max(1, len(rk)), 1)
        for sysname, tag in (("bm25_cross", "bm25"), ("dense_zero", "zero"), ("dense_ft", "ft")):
            if not rk or sysname not in rk[0].get("systems", {}):
                continue
            for sub, suf in ((ent, "ent"), (noent, "noent")):
                if not sub:
                    continue
                hit = sum(1 for r in sub if gold.get(r["ex_id"]) == r["systems"][sysname][0])
                d["r1_%s_%s" % (tag, suf)] = round(100 * hit / len(sub), 2)

    # ---------------- 证据可答率：gold 有没有进到送给模型的前 3 段里
    # 这是「检索质量」到「生成幻觉率」之间唯一的中介变量，4.5 节要用它做对照
    rk_all = {}
    for name in ("rankings.jsonl", "rankings_ft.jsonl"):
        p2 = RES / name
        if not p2.exists():
            continue
        for line in p2.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rk_all.setdefault(r["ex_id"], {}).update(r["systems"])
    if rk_all and (DATA / "examples.jsonl").exists():
        gold2 = {}
        for line in (DATA / "examples.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                e2 = json.loads(line)
                gold2[e2["ex_id"]] = e2
        sub_ids = [i for i in rk_all
                   if gold2.get(i, {}).get("split") == "test"
                   and gold2.get(i, {}).get("lang") in ("swa", "yor", "hau", "twi")]
        for sysname, tag in (("bm25_cross", "bm25"), ("dense_zero", "zero"),
                             ("dense_ft", "ft"), ("dense_ft_maxsim", "ftmax")):
            hit = sum(1 for i in sub_ids
                      if gold2[i]["gold_pid"] in (rk_all[i].get(sysname) or [])[:3])
            d["evi_hit_" + tag] = round(100 * hit / max(1, len(sub_ids)), 2)
        d["evi_hit_n"] = len(sub_ids)

    # ---------------- 生成侧（真实小模型，五种证据配置）
    ge = load("llm_eval.json").get("summary", {})
    d["llm_n"] = pick(ge, "llm_no_rag", "all", "n")
    for cfg, tag in (("llm_no_rag", "no"), ("llm_rag_bm25", "bm25"),
                     ("llm_rag_zero", "zero"), ("llm_rag_ft", "ft"),
                     ("llm_rag_ft_maxsim", "ftmax")):
        a = pick(ge, cfg, "all", default={}) or {}
        for m, sfx in (("EM", "em"), ("F1", "f1"), ("grounded", "gr"),
                       ("hallucinated", "hal"), ("misgrounded", "mis"),
                       ("abstain", "ab"), ("answer_rate", "ans"),
                       ("EM_post", "em_post"), ("hallucinated_post", "hal_post"),
                       ("misgrounded_post", "mis_post"), ("abstain_post", "ab_post"), ("answer_rate_post", "ans_post")):
            d["llm_%s_%s" % (sfx, tag)] = a.get(m)
    d["d_llm_hal_rag"] = pp(d.get("llm_hal_bm25"), d.get("llm_hal_no"))
    d["d_llm_hal_ft"] = pp(d.get("llm_hal_ft"), d.get("llm_hal_no"))
    d["d_llm_hal_verify"] = pp(d.get("llm_hal_post_ft"), d.get("llm_hal_ft"))
    d["d_llm_ans_verify"] = pp(d.get("llm_ans_post_ft"), d.get("llm_ans_ft"))
    d["d_llm_abstain_verify"] = pp(d.get("llm_ab_post_ft"), d.get("llm_ab_ft"))
    d["d_llm_hal_ft_bm25"] = pp(d.get("llm_hal_ft"), d.get("llm_hal_bm25"))
    d["d_llm_hal_verify_bm25"] = pp(d.get("llm_hal_post_bm25"), d.get("llm_hal_bm25"))

    # 生成侧超参（写进报告正文，避免手写）
    le = load("llm_eval.json")
    d["llm_topk"] = le.get("topk") or 3
    d["llm_max_new"] = le.get("max_new") or 20
    d["llm_model"] = "Qwen2.5-0.5B-Instruct"
    # 校验动作的分布（4.6 节用）：每个配置里 pass / revise / 各类 abstain 各占多少
    sc_p = RES / "llm_eval_scored.jsonl"
    if sc_p.exists():
        cnt = {}
        for line in sc_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            cnt.setdefault(r["config"], []).append(r.get("verify_reason") or r.get("verify_action"))
        for cfg, tag in (("llm_rag_bm25", "bm25"), ("llm_rag_ft", "ft"),
                         ("llm_rag_zero", "zero"), ("llm_rag_ft_maxsim", "ftmax"),
                         ("llm_no_rag", "no")):
            rows_c = cnt.get(cfg)
            if not rows_c:
                continue
            tot = len(rows_c)
            for reason, sfx in (("verbatim", "pass"), ("relevant_repair", "revise"),
                                ("low_sim", "abs_low"), ("paraphrase_unverifiable", "abs_para"),
                                ("empty", "abs_empty")):
                d["llm_v_%s_%s" % (sfx, tag)] = round(100 * rows_c.count(reason) / tot, 2)

    # 抽样内的证据可答率（直接数 evi_pids 里有没有 gold，比全量统计更贴合本次评测）
    rows_p = RES / "llm_eval_rows.jsonl"
    if rows_p.exists() and (DATA / "examples.jsonl").exists():
        gold3 = {}
        for line in (DATA / "examples.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                e3 = json.loads(line)
                gold3[e3["ex_id"]] = e3["gold_pid"]
        acc = {}
        for line in rows_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("evi_pids"):
                continue
            acc.setdefault(r["config"], []).append(
                1.0 if gold3.get(r["ex_id"]) in r["evi_pids"] else 0.0)
        for cfg, tag in (("llm_rag_bm25", "bm25"), ("llm_rag_zero", "zero"),
                         ("llm_rag_ft", "ft"), ("llm_rag_ft_maxsim", "ftmax")):
            if acc.get(cfg):
                d["llm_evi_" + tag] = round(100 * float(np.mean(acc[cfg])), 2)

    if d.get("llm_n"):
        nb = len(pick(ge, "llm_no_rag", "by_lang", default={}) or {})
        d["llm_per_lang"] = int(round(d["llm_n"] / max(1, nb)))
        # 二项分布下最坏情况的 95% 半宽（p=0.5），用来提醒单个点位的差异不可解读
        d["llm_ci"] = round(196.0 * (0.25 / d["llm_n"]) ** 0.5, 1)

    # 训练轮数消融（4.7 节）
    ab = load("epoch_ablation.json")
    if ab:
        for name in ("base", "ep1", "ep2", "ep3", "ep4", "ep5(final)"):
            if name not in ab:
                continue
            tag = "base" if name == "base" else "ep" + name[2]
            d["ab_%s_native" % tag] = pick(ab, name, "native", "recall@1")
            d["ab_%s_en" % tag] = pick(ab, name, "english", "recall@1")
            d["ab_%s_native10" % tag] = pick(ab, name, "native", "recall@10")
        d["ab_epochs"] = len([k for k in ab if k != "base"])
        if d.get("ab_base_native") is not None and d.get("ab_ep1_native") is not None:
            d["ab_d_native_ep1"] = pp(d.get("ab_ep1_native"), d.get("ab_base_native"))
            d["ab_d_native_ep2"] = pp(d.get("ab_ep2_native"), d.get("ab_base_native"))
            d["ab_d_en_ep1"] = pp(d.get("ab_ep1_en"), d.get("ab_base_en"))
        if d.get("ab_base_native") is not None and d.get("ab_ep5_native") is not None:
            d["ab_d_native"] = pp(d.get("ab_ep5_native"), d.get("ab_base_native"))
            d["ab_d_en"] = pp(d.get("ab_ep5_en"), d.get("ab_base_en"))

    # ---------------- 训练侧
    ex_p = DATA / "examples.jsonl"
    if ex_p.exists():
        ex = [json.loads(l) for l in ex_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        tr = [r for r in ex if r["split"] == "train"]
        d["train_pairs_all"] = len(tr)
        for lang in ("hau", "yor", "twi", "swa"):
            d["train_pairs_" + lang] = sum(1 for r in tr if r["lang"] == lang)
    meta_p = ROOT / "data" / "ckpt" / "mminilm-ft" / "train_meta.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        d["train_pairs"] = meta.get("pairs")
        d["train_epochs"] = meta.get("epochs")
        d["train_batch"] = meta.get("batch")
        d["train_lr"] = meta.get("lr")
        d["train_loss"] = round(meta.get("final_loss", 0.0), 4)
        d["train_langs_n"] = len(meta.get("langs", []))
    log_p = RES / "_train.log"
    if log_p.exists():
        txt = log_p.read_text(encoding="utf-8", errors="ignore")
        losses = [float(m) for m in re.findall(r"step \d+/\d+\s+loss ([\d.]+)", txt)]
        if losses:
            d["train_loss_first"] = round(losses[0], 4)
            d["train_loss_last"] = round(losses[-1], 4)
        d["train_steps"] = len(losses) or None

    # 绝对值别名：正文里「低了 X 个百分点」这类表述需要正数
    for k in list(d):
        v = d[k]
        if isinstance(v, (int, float)) and v < 0 and k.startswith(("d_", "ab_d_")):
            d[k + "_abs"] = round(-v, 2)

    # ---------------- 代码规模（写进 6.2 节，避免手抄）
    loc = 0
    nf = 0
    for sub in ("xrag", "scripts"):
        for f in sorted((ROOT / sub).glob("*.py")):
            loc += len(f.read_text(encoding="utf-8", errors="ignore").splitlines())
            nf += 1
    d["code_lines"] = loc
    d["code_files"] = nf
    d["n_test_langs"] = len({e["lang"] for e in ex if e["split"] == "test"}) if ex_p.exists() else None

    # 变化量格式化用的绝对值得有一个可读版本
    def fmt(x):
        return x

    out = {k: (fmt(v) if v is not None else None) for k, v in d.items()}
    out["_meta"] = {"has_ft": bool(ft), "has_gen": bool(gen), "has_llm": bool(llm)}

    (RES / "derived.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    # build_docx 默认读 results/results.json，占位符形如 {{p:derived.r1_ft}}
    (RES / "results.json").write_text(
        json.dumps({"derived": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    miss = [k for k, v in out.items() if v is None and not k.startswith("_")]
    print("写出 results/derived.json，共 %d 个派生量" % (len(out) - 1))
    if miss:
        print("缺失（对应实验还没跑）：%s" % ", ".join(miss))


if __name__ == "__main__":
    main()
