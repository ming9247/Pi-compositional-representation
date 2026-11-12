"""B2（T-Patch）vs π（B0）对照 + docs/24 §5 分流判读。

读 runs/p2/b2_eval/summary.json 与 runs/multiobject_v2/formal/summary.json（π 正式对照 cfg3）。
输出 runs/p2/b2_compare.json + 控制台表。

分流（docs/24 §5）：
  · B2 的 G2 ≈ π  → 联合绑定是条件生成通病 → 架构对准绑定机制 C1/C2；
  · B2 明显高于 π → 是函数基元表征问题 → 对准表征 C3/C2（结合 A3'）；
  · B2 明显低于 π → π 表征在组合上有优势 → 转正面证据、准备写作。
"""
from __future__ import annotations

import json
import os
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

P2 = r"D:\Pi\runs\p2"
FORMAL = r"D:\Pi\runs\multiobject_v2\formal\summary.json"
TOL = 0.10   # “明显”阈值（描述性；各臂 3 vs 2 训练种子）


def main():
    b2 = json.load(open(os.path.join(P2, "b2_eval", "summary.json"), encoding="utf-8"))
    formal = json.load(open(FORMAL, encoding="utf-8"))

    b2_runs = b2["runs"]
    b2_g2 = [r["G2_both"] for r in b2_runs]
    b2_g1 = [r["G1_both"] for r in b2_runs]
    pi_b0 = [r for r in formal["runs"] if r["arm"] == "B0"]
    pi_g2 = [r["G2_both"] for r in pi_b0]
    pi_g1 = [r["G1_both"] for r in pi_b0]

    import numpy as np
    b2_g2_mean = float(np.mean(b2_g2)) if b2_g2 else float("nan")
    pi_g2_mean = float(np.mean(pi_g2))
    b2_g1_mean = float(np.mean(b2_g1)) if b2_g1 else float("nan")
    pi_g1_mean = float(np.mean(pi_g1))
    delta = b2_g2_mean - pi_g2_mean

    # 判读
    if b2_g1_mean < 0.90:
        branch = "B2 G1<0.90：T-Patch 基线未学会已见任务（可能 AE 重建/训练不足），先确认基线有效再谈分流。"
        verdict = "B2_invalid"
    elif abs(delta) < TOL:
        branch = "B2 的 G2 ≈ π → 联合绑定是**条件生成通病**（非 π 特有）→ 架构对准绑定机制 C1、C2。"
        verdict = "general_conditional_generation"
    elif delta >= TOL:
        branch = "B2 明显高于 π → 是**函数基元表征**问题 → 对准表征 C3、C2（结合 A3′）。"
        verdict = "pi_representation_problem"
    else:
        branch = "B2 明显低于 π → π 表征在组合上有**优势** → 转正面证据、准备写作。"
        verdict = "pi_advantage"

    out = {
        "pi_B0": {"G1_mean": pi_g1_mean, "G2_mean": pi_g2_mean,
                  "G2_per_run": pi_g2, "G2_range": [min(pi_g2), max(pi_g2)],
                  "source": FORMAL},
        "B2_tpatch": {"G1_mean": b2_g1_mean, "G2_mean": b2_g2_mean,
                      "G2_per_run": b2_g2, "G2_range": [min(b2_g2), max(b2_g2)] if b2_g2 else None,
                      "G1_per_run": b2_g1,
                      "per_run_detail": [{"arm": r["arm"], "G1": r["G1_both"], "G2": r["G2_both"],
                                          "counter_shape": r["G2_decomp"]["shape_acc"],
                                          "counter_hue": r["G2_decomp"]["hue_acc"]} for r in b2_runs]},
        "delta_B2_minus_pi_G2": delta,
        "tolerance": TOL,
        "verdict": verdict,
        "branch": branch,
    }
    os.makedirs(P2, exist_ok=True)
    with open(os.path.join(P2, "b2_compare.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print("B2 T-Patch vs π(B0) 对照（cfg3, steps60）")
    print("-" * 72)
    print(f"  π  B0 : G1={pi_g1_mean:.3f}  G2={pi_g2_mean:.3f}  per-run={pi_g2}")
    print(f"  B2 TP : G1={b2_g1_mean:.3f}  G2={b2_g2_mean:.3f}  per-run={b2_g2}")
    print(f"  delta(B2-pi) G2 = {delta:+.3f}  (tol +/-{TOL})")
    for d in out["B2_tpatch"]["per_run_detail"]:
        print(f"     {d['arm']}: G1={d['G1']:.3f} G2={d['G2']:.3f} "
              f"(cnt hue={d['counter_hue']:.3f} shape={d['counter_shape']:.3f})")
    print("-" * 72)
    print(f"  verdict = {verdict}")
    print(f"  branch  = {branch}")
    print("=" * 72)
    print("JSON ->", os.path.join(P2, "b2_compare.json"))


if __name__ == "__main__":
    main()
