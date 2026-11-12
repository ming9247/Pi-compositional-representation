"""docs/29 C1/C2 正式对照统计：读取 eval_v4 的 summary.json，按训练种子(每 run)聚合 G1/G2，
计算 π vs B2-64 的 Δ、per-run 范围、Welch t（描述性）、精确置换 p（6 选 3=20 种）、Cohen's h。

用法::
    & $py scripts\\v4_formal_stats.py --summary runs/task2v4/eval_c2_formal/summary.json \
        --out runs/task2v4/eval_c2_formal/stats.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys

import numpy as np


def welch_t(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = math.sqrt(va / len(a) + vb / len(b))
    t = (ma - mb) / se if se > 0 else float("nan")
    # Welch-Satterthwaite
    df = (va / len(a) + vb / len(b)) ** 2 / (
        (va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1))
    return t, df


def perm_p(a, b):
    """精确置换检验：合并 6 个 run，观察 |mean diff| 的双侧 p（20 种分组）。"""
    vals = np.concatenate([a, b]); n_a = len(a)
    obs = abs(np.mean(a) - np.mean(b))
    cnt = total = 0
    for comb in itertools.combinations(range(len(vals)), n_a):
        ga = vals[list(comb)]
        gb = np.array([v for i, v in enumerate(vals) if i not in comb])
        d = abs(ga.mean() - gb.mean())
        total += 1
        if d >= obs - 1e-12:
            cnt += 1
    return cnt / total, total


def cohens_h(p1, p2):
    def phi(p): return 2 * math.asin(math.sqrt(min(max(p, 0.0), 1.0)))
    return phi(p1) - phi(p2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pi-prefix", default="gen_", help="π 臂目录名前缀匹配")
    ap.add_argument("--b2-prefix", default="gen_", help="B2 臂目录名前缀匹配")
    args = ap.parse_args()

    s = json.load(open(args.summary, encoding="utf-8"))
    runs = s["runs"]
    pi = [r for r in runs if r["arm"].startswith("gen_") and "_pi_s" in r["arm"]]
    b2 = [r for r in runs if r["arm"].startswith("gen_") and "_b2_s" in r["arm"]]
    pi.sort(key=lambda r: r["arm"]); b2.sort(key=lambda r: r["arm"])
    print("π runs:", [r["arm"] for r in pi])
    print("B2 runs:", [r["arm"] for r in b2])

    def g(r, k): return float(r[k])
    pi_g1 = [g(r, "G1_all") for r in pi]; b2_g1 = [g(r, "G1_all") for r in b2]
    pi_g2 = [g(r, "G2_all") for r in pi]; b2_g2 = [g(r, "G2_all") for r in b2]

    out = {
        "meta": {"summary": args.summary, "task": s["meta"]["task"],
                 "n_pi_runs": len(pi), "n_b2_runs": len(b2)},
        "arms": {
            "pi": {"G1_mean": float(np.mean(pi_g1)), "G2_mean": float(np.mean(pi_g2)),
                   "G2_runs": pi_g2, "G2_range": [min(pi_g2), max(pi_g2)],
                   "G1_runs": pi_g1},
            "b2_64": {"G1_mean": float(np.mean(b2_g1)), "G2_mean": float(np.mean(b2_g2)),
                      "G2_runs": b2_g2, "G2_range": [min(b2_g2), max(b2_g2)],
                      "G1_runs": b2_g1},
        },
    }
    if len(pi) >= 2 and len(b2) >= 2:
        t, df = welch_t(pi_g2, b2_g2)
        p_perm, n_comb = perm_p(pi_g2, b2_g2) if (len(pi) + len(b2)) <= 10 else (float("nan"), 0)
        delta = float(np.mean(pi_g2) - np.mean(b2_g2))
        out["compare"] = {
            "delta_G2_pi_minus_b2": delta,
            "welch_t": t, "welch_df": df,
            "perm_p_two_sided": p_perm, "n_perm_groups": n_comb,
            "cohens_h": cohens_h(float(np.mean(pi_g2)), float(np.mean(b2_g2))),
            "pi_minus_b2_g1": float(np.mean(pi_g1) - np.mean(b2_g1)),
            "ranges_disjoint": bool(min(pi_g2) > max(b2_g2) or max(pi_g2) < min(b2_g2)),
        }
    # counter 分解汇总
    def avg_decomp(rs):
        keys = rs[0]["G2_decomp"]["counter_object"].keys() if rs else []
        return {k: float(np.mean([r["G2_decomp"]["counter_object"][k] for r in rs
                                  if isinstance(r["G2_decomp"]["counter_object"][k], (int, float))]))
                for k in keys if isinstance(rs[0]["G2_decomp"]["counter_object"][k], (int, float))}
    out["arms"]["pi"]["G2_decomp_mean"] = avg_decomp(pi)
    out["arms"]["b2_64"]["G2_decomp_mean"] = avg_decomp(b2)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
