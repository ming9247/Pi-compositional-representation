"""评估「800 张 + 修复文本」对照模型，并归因（① 的一部分）。

用法（等 gen_800f 训练完）::

    & $py scripts\\eval_factors.py --ckpt D:\\Pi\\runs\\gen_800f\\gen.pt `
        --tokenizer D:\\Pi\\runs\\tokenizer_800f\\tokenizer.pt `
        --outdir D:\\Pi\\runs\\eval\\gen_800f --steps 60 --cfg 3.0 --seeds 0 1 2

本脚本做两件小事，方便最后合并成归因表：
1) 读三个 eval 结果的 factors.json：
     gen_800(旧文本, v0.4) / gen_3000_full(v0.5a, 修复文本)
     / gen_800f(本轮, 修复文本)
2) 输出归因汇总 dict/json：把「数据量」与「文本修复」两轴分开展示。

诚实前提
-------
严格 2×2（数据量×文本）凑不齐：历史上只在 800 张上训过旧 buggy 文本模型，
3000 张只有修复文本模型。所以能做的是两条干净对比：
  A 文本修复轴：  gen_800(旧)  →  gen_800f(新)      （同一数据量 800，只换文本修复+tokenizer重训）
  B 数据量轴：    gen_800f(新)  →  gen_3000_full(新) （同一修复文本，只换数据量 800→3000）
这两条在本轮都能独立给结论。tokenizer 的率失真本身只影响重建，不直接影响因子可控性，
故把 tokenizer 差异在归因时单独说明。
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\Pi")


def load_factors(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def key_of(r):
    """单个 result 的唯一 key：factor[/shape]"""
    fac = r.get("factor")
    sh = r.get("shape")
    return f"{fac}/{sh}" if sh is not None else fac


def summarize(fj):
    """factors.json -> {factor_key: {nn_acc, prompt_distinct, collapse}}"""
    out = {}
    res = fj.get("results", [])
    if isinstance(res, dict):
        res = [dict(v, factor=k) for k, v in res.items()]
    for r in res:
        nn = r.get("reference_nn") or {}
        out[key_of(r)] = {
            "nn_acc": nn.get("accuracy"),
            "prompt_distinct": r.get("prompt_distinct"),
            "collapse": bool(r.get("prompt_collapse")),
        }
    return out


def main():
    base = r"D:\Pi\runs\eval"
    paths = {
        "gen_800_old": os.path.join(base, "gen_800", "factors.json"),
        "gen_3000_full": os.path.join(base, "gen_3000_full", "factors.json"),
        "gen_800f": os.path.join(base, "gen_800f", "factors.json"),
    }
    frames = {}
    for name, p in paths.items():
        frames[name] = summarize(load_factors(p))

    # 用户关键因子集合（不完全 2×2，按诚实说明）
    report = {
        "meta": {
            "note": "严格 2×2 凑不齐：历史只在 800 张训过旧 buggy 文本。两条独立干净对比见下。",
            "A_text_fix_axis": "gen_800_old -> gen_800f  (同 800 张，换文本修复+tokenizer重训)",
            "B_data_axis": "gen_800f -> gen_3000_full  (同修复文本，800 -> 3000)",
        },
        "frames": frames,
    }
    # 提取通用因子行用于展示（shape 分开）
    keys = sorted(set(k for f in frames.values() for k in f))
    print("\n" + "=" * 90)
    print("数据量/文本归因对照表  nn_acc (prompt_distinct)[collapse]")
    print("=" * 90)
    print("%-20s %-28s %-28s %-28s" % ("factor", "gen_800_old", "gen_800f(新)", "gen_3000_full"))
    for k in keys:
        cells = []
        for name in ("gen_800_old", "gen_800f", "gen_3000_full"):
            s = frames[name].get(k)
            if not s or s.get("nn_acc") is None:
                cells.append("-")
            else:
                tag = "⚠c" if s["collapse"] else ""
                cells.append(f"{s['nn_acc']:.3f}({s['prompt_distinct']}){tag}")
        print("%-20s %-28s %-28s %-28s" % (k, cells[0], cells[1], cells[2]))

    out = r"D:\Pi\runs\attribution\attribution_summary.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("->", out)


if __name__ == "__main__":
    main()