# -*- coding: utf-8 -*-
"""编译前自检：报告 HTML 里的 {{kind:path}} 占位符是否都能在 results.json 里取到值。

build_docx.py 遇到取不到的占位符会直接抛错，这个脚本把「哪一条取不到」
提前打印出来，方便改正文，而不是等编译到一半才失败。

    python scripts/check_tokens.py
"""

import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKEN = re.compile(r"\{\{([a-z0-9]+):([A-Za-z0-9_.]+)\}\}")
# 任何残留的 {{...}} 都是错的：没有 kind 前缀的占位符不会被 TOKEN 匹配，
# 编译时会被当成普通文字原样印进 Word，比报错更隐蔽，所以单独兜一层。
ANY_BRACE = re.compile(r"\{\{[^}]*\}\}")
KNOWN_KINDS = {"p", "p1", "pct", "f0", "f1", "f1s", "f2", "f2s", "f3", "f4",
               "e", "e0", "i", "s"}


def resolve(R, path):
    cur = R
    for part in path.split("."):
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif isinstance(cur, dict):
            cur = cur[part]
        else:
            raise KeyError(path)
    return cur


def main():
    path = os.environ.get("FSL_RESULTS") or os.path.join(ROOT, "results", "results.json")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    R = dict(raw.get("experiments") or {})
    R.update({k: v for k, v in raw.items() if k != "experiments"})
    bad, total, files = [], 0, 0
    for path in sorted(glob.glob(os.path.join(ROOT, "docs", "report", "p*.html"))):
        files += 1
        with open(path, encoding="utf-8") as f:
            src = f.read()
        for raw_tok in ANY_BRACE.findall(src):
            m = TOKEN.fullmatch(raw_tok)
            if not m:
                bad.append((os.path.basename(path), "?", raw_tok[2:-2], "缺少 kind 前缀，如 {{s:...}}"))
                continue
            kind, p = m.group(1), m.group(2)
            if kind not in KNOWN_KINDS:
                bad.append((os.path.basename(path), kind, p, "未知的 kind"))
                continue
            total += 1
            try:
                v = resolve(R, p)
            except (KeyError, IndexError, ValueError):
                bad.append((os.path.basename(path), kind, p, "路径取不到"))
                continue
            if v is None:
                bad.append((os.path.basename(path), kind, p, "值为 None"))
    print("扫描 %d 个文件，%d 处占位符" % (files, total))
    if bad:
        print("有 %d 处无法解析：" % len(bad))
        for b in bad:
            print("   %-10s {{%s:%s}}  %s" % b)
        return 1
    print("全部可解析 OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
