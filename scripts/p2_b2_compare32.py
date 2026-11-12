"""三方对照：π(B0,32tok20d) vs B2-64(tpach 64tok10d) vs B2-32(tpach 32tok20d)。

分离「表征几何」与「token 数」混淆，并纳入 AE 天花板（roundtrip counter shape）。

结论口径：
  · 与 π 对齐 token 数（B2-32）后，T-Patch G2 仍远低于 π → token 数不是 π 优势的成因；
  · 但 32-token patch AE 自身对 counter 形状保真只有 ~0.30（64-token 为 ~0.95），
    故 32-token 对照被 AE 表征上限额外混淆（属"表征"而非"token 数"的一部分）。
产出 runs/p2/b2t32_compare.json
"""
from __future__ import annotations

import json
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

P2 = r"D:\Pi\runs\p2"
FORMAL = r"D:\Pi\runs\multiobject_v2\formal\summary.json"
TOL = 0.10


def g2stats(summary):
    runs = summary["runs"]
    return {"n": len(runs),
            "G1_mean": float(np.mean([r["G1_both"] for r in runs])),
            "G2_mean": float(np.mean([r["G2_both"] for r in runs])),
            "G2_per_run": [r["G2_both"] for r in runs],
            "shape_mean": float(np.mean([r["G2_decomp"]["shape_acc"] for r in runs]))}


def optional_json(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main():
    formal = json.load(open(FORMAL, encoding="utf-8"))
    pi = [r for r in formal["runs"] if r["arm"] == "B0"]
    pi_stats = {"n": len(pi), "G1_mean": float(np.mean([r["G1_both"] for r in pi])),
                "G2_mean": float(np.mean([r["G2_both"] for r in pi])),
                "G2_per_run": [r["G2_both"] for r in pi],
                "shape_mean": float(np.mean([r["decomp"]["shape_acc"] for r in pi]))}
    b64 = g2stats(json.load(open(os.path.join(P2, "b2_eval", "summary.json"), encoding="utf-8")))
    b32s = optional_json(os.path.join(P2, "b2t32_eval", "summary.json"))
    b32 = g2stats(b32s) if b32s else None
    ae64 = optional_json(os.path.join(P2, "b2_ae_check.json"))
    ae32 = optional_json(os.path.join(P2, "b2t32_ae_check.json"))

    out = {"pi": pi_stats, "B2_64tok": b64, "B2_32tok": b32,
           "ae_ceiling": {"B2_64_roundtrip_counter_shape": (ae64 or {}).get("ae_roundtrip_real", {}).get("counter_shape"),
                          "B2_32_roundtrip_counter_shape": (ae32 or {}).get("ae_roundtrip_real", {}).get("counter_shape")},
           "note": "π=32tok×20d(640); B2-64=64tok×10d(640); B2-32=32tok×20d(640，同 π token 数/维)"}

    print("=" * 80)
    print("三方对照（cfg3, steps60, mo2 G2 反规范留出）")
    print("-" * 80)
    print(f"  π B0        : G1={pi_stats['G1_mean']:.3f} G2={pi_stats['G2_mean']:.3f} per-run={['%.3f'%v for v in pi_stats['G2_per_run']]} shape={pi_stats['shape_mean']:.3f}")
    print(f"  B2-64tok10d : G1={b64['G1_mean']:.3f} G2={b64['G2_mean']:.3f} per-run={['%.3f'%v for v in b64['G2_per_run']]} shape={b64['shape_mean']:.3f}")
    if b32:
        print(f"  B2-32tok20d : G1={b32['G1_mean']:.3f} G2={b32['G2_mean']:.3f} per-run={['%.3f'%v for v in b32['G2_per_run']]} shape={b32['shape_mean']:.3f}")
    print(f"  AE roundtrip counter_shape: 64tok={out['ae_ceiling']['B2_64_roundtrip_counter_shape']}  32tok={out['ae_ceiling']['B2_32_roundtrip_counter_shape']}")

    if b32:
        d_token = b32["G2_mean"] - b64["G2_mean"]
        d_repr = pi_stats["G2_mean"] - b32["G2_mean"]
        ae32_rt = out["ae_ceiling"]["B2_32_roundtrip_counter_shape"] or 0.0
        # token 数不是成因：与 π 同 token 数后 T-Patch 仍远低于 π
        token_not_cause = (d_repr >= TOL)
        out["delta_B2_32_minus_64"] = d_token
        out["delta_pi_minus_B2_32"] = d_repr
        out["ae32_ceiling_caps_G2"] = bool(ae32_rt < b32["G2_mean"] + 0.05)  # AE 上限≈/低于生成
        if token_not_cause:
            verdict = "pi_advantage_robust_token_not_cause"
            branch = (
                f"与 π 对齐 token 数（32×20）后，T-Patch G2={b32['G2_mean']:.3f}（反而比 64tok 的 {b64['G2_mean']:.3f} 更差 "
                f"Δ={d_token:+.3f}），而 π 在 32 token 下 G2={pi_stats['G2_mean']:.3f}（同 token 数领先 {d_repr:+.3f}）"
                f"→ **token 数不是 π 优势的成因；π 函数基元表征在组合生成上更优**。"
                f"但 32-token patch AE 的 counter 形状 roundtrip 仅 {ae32_rt:.2f}（64-token 为 "
                f"{out['ae_ceiling']['B2_64_roundtrip_counter_shape']:.2f}）——该对照本身被'粗网格表征上限'混淆，"
                f"属表征问题而非 token 数问题。")
        else:
            verdict = "token_count_confound"
            branch = f"对齐 token 数后 T-Patch G2 逼近 π（Δ_repr={d_repr:+.3f}），token 数可能是主因。"
        out["verdict"] = verdict
        out["branch"] = branch
        print("-" * 80)
        print(f"  Δ(token 64->32)={d_token:+.3f}   Δ(π − B2-32, 同 token)={d_repr:+.3f}")
        print(f"  verdict = {verdict}")
        print(f"  branch  = {branch}")
    print("=" * 80)
    with open(os.path.join(P2, "b2t32_compare.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("JSON ->", os.path.join(P2, "b2t32_compare.json"))


if __name__ == "__main__":
    main()
