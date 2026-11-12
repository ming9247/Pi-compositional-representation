"""为「π 组合优势」证据节计算统计量（从原始 eval JSON 重算）。

输出：runs/p2/advantage_stats.json
内容：
  · 各臂 per-run G2 / 均值 / 范围；
  · π vs B2-64 / B2-32 的 **scene 级合并 bootstrap**（把每 run 的 (seed,scene) 命中展平后重采样）
    与 **run 级** 均值对比（训练种子为单位，n=2 vs 3）；
  · 效应量 Cohen's h；counter shape 与 AE roundtrip。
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
FORMAL = r"D:\Pi\runs\multiobject_v2\formal"
PREP = r"D:\Pi\data\prepared"


def hits_from_preds(preds, lab):
    lh = np.asarray(preds["left_hue"]); ls = np.asarray(preds["left_shape"])
    rh = np.asarray(preds["right_hue"]); rs = np.asarray(preds["right_shape"])
    return (lh == lab[:, 0]) & (ls == lab[:, 1]) & (rh == lab[:, 2]) & (rs == lab[:, 3])


def pi_run_hits(path, lab):
    d = json.load(open(path, encoding="utf-8"))
    hs = [hits_from_preds(s["preds"], lab) for s in d["per_seed"]["heldout"]]
    return np.array(hs)  # (S,40)


def b2_run_hits(path):
    d = json.load(open(path, encoding="utf-8"))
    return np.array(d["G2_hits"])  # (S,40)


def boot_diff_pool(a, b, B=20000, seed=0):
    rng = np.random.default_rng(seed)
    obs = float(a.mean() - b.mean())
    n, m = len(a), len(b)
    diffs = np.empty(B)
    for k in range(B):
        diffs[k] = a[rng.integers(0, n, n)].mean() - b[rng.integers(0, m, m)].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, float(lo), float(hi)


def cohens_h(p1, p2):
    return float(2 * (np.arcsin(np.sqrt(p1)) - np.arcsin(np.sqrt(p2))))


def main():
    lab = np.load(os.path.join(PREP, "mo2_test_heldout_labels.npy"))
    which = np.load(os.path.join(PREP, "mo2_test_heldout_which.npy"))

    pi_paths = [os.path.join(FORMAL, "b0_s0", "eval.json"),
                os.path.join(FORMAL, "b0_s1", "eval.json")]
    b64_paths = [os.path.join(P2, "b2_eval", f"gen_mo2_tpatch_s{i}_eval.json") for i in range(3)]
    b32_paths = [os.path.join(P2, "b2t32_eval", f"gen_mo2_tpatch32_s{i}_eval.json") for i in range(3)]

    def collect(paths, loader):
        runs, pools = [], []
        for p in paths:
            if not os.path.exists(p):
                continue
            h = loader(p)                    # (S,40) bool
            runs.append(float(h.mean()))
            pools.append(h.reshape(-1))
        return runs, np.concatenate(pools) if pools else np.array([])

    pi_runs, pi_pool = collect(pi_paths, lambda p: pi_run_hits(p, lab))
    b64_runs, b64_pool = collect(b64_paths, b2_run_hits)
    b32_runs, b32_pool = collect(b32_paths, b2_run_hits)

    out = {
        "per_run_G2": {"pi_B0": pi_runs, "B2_64": b64_runs, "B2_32": b32_runs},
        "mean_G2": {"pi_B0": float(np.mean(pi_runs)), "B2_64": float(np.mean(b64_runs)),
                    "B2_32": float(np.mean(b32_runs)) if b32_runs else None},
        "range_G2": {"pi_B0": [min(pi_runs), max(pi_runs)],
                     "B2_64": [min(b64_runs), max(b64_runs)] if b64_runs else None,
                     "B2_32": [min(b32_runs), max(b32_runs)] if b32_runs else None},
        "pooled_units": {"pi_B0": int(len(pi_pool)), "B2_64": int(len(b64_pool)), "B2_32": int(len(b32_pool))},
    }

    # scene 级合并 bootstrap（anti-conservative：忽略训练种子聚类，仅作 scene 级稳健性）
    d64 = boot_diff_pool(pi_pool, b64_pool)
    out["bootstrap_pi_minus_B2_64_pooled"] = {"delta": d64[0], "ci95": [d64[1], d64[2]],
                                              "cohens_h": cohens_h(float(pi_pool.mean()), float(b64_pool.mean()))}
    if len(b32_pool):
        d32 = boot_diff_pool(pi_pool, b32_pool)
        out["bootstrap_pi_minus_B2_32_pooled"] = {"delta": d32[0], "ci95": [d32[1], d32[2]],
                                                  "cohens_h": cohens_h(float(pi_pool.mean()), float(b32_pool.mean()))}

    # run 级 Welch t（n=2 vs 3，描述性）
    def welch(a, b):
        a = np.asarray(a, float); b = np.asarray(b, float)
        va, vb = a.var(ddof=1), b.var(ddof=1)
        t = (a.mean() - b.mean()) / np.sqrt(va / len(a) + vb / len(b))
        return float(t), float(a.mean() - b.mean())
    try:
        out["welch_run_level_pi_vs_B2_64"] = welch(pi_runs, b64_runs)
        if b32_runs:
            out["welch_run_level_pi_vs_B2_32"] = welch(pi_runs, b32_runs)
    except Exception as e:
        out["welch_error"] = str(e)

    # AE ceiling
    for tag, fp in [("B2_64", os.path.join(P2, "b2_ae_check.json")),
                    ("B2_32", os.path.join(P2, "b2t32_ae_check.json"))]:
        if os.path.exists(fp):
            a = json.load(open(fp, encoding="utf-8"))
            out.setdefault("ae_roundtrip_counter_shape", {})[tag] = a["ae_roundtrip_real"]["counter_shape"]

    with open(os.path.join(P2, "advantage_stats.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("=" * 74)
    print("π 组合优势 —— 统计汇总")
    print("-" * 74)
    print(f"  per-run G2: π={['%.3f'%v for v in pi_runs]}  B2-64={['%.3f'%v for v in b64_runs]}  B2-32={['%.3f'%v for v in b32_runs]}")
    print(f"  mean G2   : π={out['mean_G2']['pi_B0']:.3f}  B2-64={out['mean_G2']['B2_64']:.3f}  B2-32={out['mean_G2']['B2_32']}")
    print(f"  range     : π={out['range_G2']['pi_B0']}  B2-64={out['range_G2']['B2_64']}  B2-32={out['range_G2']['B2_32']}")
    print(f"  scene-pooled bootstrap π−B2_64: Δ={d64[0]:+.3f} CI[{d64[1]:+.3f},{d64[2]:+.3f}] h={out['bootstrap_pi_minus_B2_64_pooled']['cohens_h']:.2f}")
    if len(b32_pool):
        print(f"  scene-pooled bootstrap π−B2_32: Δ={d32[0]:+.3f} CI[{d32[1]:+.3f},{d32[2]:+.3f}] h={out['bootstrap_pi_minus_B2_32_pooled']['cohens_h']:.2f}")
    print(f"  welch(run-level) π vs B2-64: t={out.get('welch_run_level_pi_vs_B2_64')}")
    print(f"  AE roundtrip counter_shape: {out.get('ae_roundtrip_counter_shape')}")
    print("=" * 74)
    print("JSON ->", os.path.join(P2, "advantage_stats.json"))


if __name__ == "__main__":
    main()
