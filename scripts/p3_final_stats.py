"""P3 终版统计：主任务各臂 G2（≥5 训练种子）对照 + 场景级 bootstrap + Cohen's h + run 级 Welch。

数据源（全部 mo2 主任务）：
  π B0      : runs/p2/pi_eval/s{0..4}/eval.json（eval_multiobject_v2 输出，per_seed.heldout[].preds）
  B2-64     : runs/p2/b2_64_eval/summary.json（runs[].G2_hits；缺失则回退旧 runs/p2/b2_eval）
  B2-32(f)  : runs/p2/b2_32f_eval/summary.json（改进 32-token AE）
  T-VAE     : runs/p2/tvae_eval/summary.json
  T-1D      : runs/p2/t1d_eval/summary.json
输出：runs/p3/final_stats.json + 控制台表。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = r"D:\Pi"
PREP = os.path.join(ROOT, "data", "prepared")
P2 = os.path.join(ROOT, "runs", "p2")
P3 = os.path.join(ROOT, "runs", "p3")


def _hits_from_preds(preds, lab):
    lh = np.asarray(preds["left_hue"]); ls = np.asarray(preds["left_shape"])
    rh = np.asarray(preds["right_hue"]); rs = np.asarray(preds["right_shape"])
    return (lh == lab[:, 0]) & (ls == lab[:, 1]) & (rh == lab[:, 2]) & (rs == lab[:, 3])


def collect_pi(lab):
    runs, pools = [], []
    base = os.path.join(P2, "pi_eval")
    for f in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        p = os.path.join(base, f, "eval.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding="utf-8"))
        hs = np.array([_hits_from_preds(s["preds"], lab) for s in d["per_seed"]["heldout"]])
        runs.append(float(hs.mean())); pools.append(hs.reshape(-1))
        print(f"  [pi] {f}: G2={hs.mean():.3f}  n_seed_g2={hs.shape[0]}")
    return runs, (np.concatenate(pools) if pools else np.array([]))


def collect_ae(summary_path):
    if not os.path.exists(summary_path):
        return [], np.array([])
    d = json.load(open(summary_path, encoding="utf-8"))
    runs, pools = [], []
    for r in d.get("runs", []):
        h = np.array(r["G2_hits"])
        runs.append(float(h.mean())); pools.append(h.reshape(-1))
        print(f"  [ae] {r['arm']}: G2={h.mean():.3f}")
    return runs, (np.concatenate(pools) if pools else np.array([]))


def boot_diff(a, b, B=20000, seed=0):
    rng = np.random.default_rng(seed)
    obs = float(a.mean() - b.mean())
    n, m = len(a), len(b)
    d = np.empty(B)
    for k in range(B):
        d[k] = a[rng.integers(0, n, n)].mean() - b[rng.integers(0, m, m)].mean()
    lo, hi = np.percentile(d, [2.5, 97.5])
    return obs, float(lo), float(hi)


def cohens_h(p1, p2):
    return float(2 * (np.arcsin(np.sqrt(p1)) - np.arcsin(np.sqrt(p2))))


def welch(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = a.var(ddof=1), b.var(ddof=1)
    denom = np.sqrt(va / len(a) + vb / len(b))
    if denom == 0:
        return {"t": None, "delta": float(a.mean() - b.mean()), "n": [len(a), len(b)]}
    return {"t": float((a.mean() - b.mean()) / denom), "delta": float(a.mean() - b.mean()),
            "n": [len(a), len(b)], "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "sd_a": float(a.std(ddof=1)), "sd_b": float(b.std(ddof=1))}


def main():
    lab = np.load(os.path.join(PREP, "mo2_test_heldout_labels.npy"))
    os.makedirs(P3, exist_ok=True)
    print("== π B0 =="); pi_runs, pi_pool = collect_pi(lab)
    print("== B2-64 =="); b64_runs, b64_pool = collect_ae(os.path.join(P2, "b2_64_eval", "summary.json"))
    if not b64_runs:
        print("  (fallback old b2_eval)"); b64_runs, b64_pool = collect_ae(os.path.join(P2, "b2_eval", "summary.json"))
    print("== B2-32f =="); b32f_runs, b32f_pool = collect_ae(os.path.join(P2, "b2_32f_eval", "summary.json"))
    print("== T-VAE =="); tvae_runs, tvae_pool = collect_ae(os.path.join(P2, "tvae_eval", "summary.json"))
    print("== T-1D =="); t1d_runs, t1d_pool = collect_ae(os.path.join(P2, "t1d_eval", "summary.json"))

    arms = {"pi_B0": (pi_runs, pi_pool), "B2_64": (b64_runs, b64_pool),
            "B2_32f": (b32f_runs, b32f_pool), "T_VAE": (tvae_runs, tvae_pool),
            "T_1D": (t1d_runs, t1d_pool)}
    out = {"per_run_G2": {}, "mean_G2": {}, "range_G2": {}, "n_seeds": {}}
    for k, (r, pool) in arms.items():
        out["per_run_G2"][k] = r
        out["mean_G2"][k] = float(np.mean(r)) if r else None
        out["range_G2"][k] = [float(min(r)), float(max(r))] if r else None
        out["n_seeds"][k] = len(r)
    out["comparisons_vs_pi"] = {}
    for k in ("B2_64", "B2_32f", "T_VAE", "T_1D"):
        r, pool = arms[k]
        if not pi_runs or not r:
            continue
        delta, lo, hi = boot_diff(pi_pool, pool)
        out["comparisons_vs_pi"][k] = {
            "delta": delta, "ci95": [lo, hi],
            "cohens_h": cohens_h(float(np.mean(pi_runs)), float(np.mean(r))),
            "welch": welch(pi_runs, r),
            "per_run_disjoint": bool(min(pi_runs) > max(r)),
            "pi_min": float(min(pi_runs)), "arm_max": float(max(r))}
    with open(os.path.join(P3, "final_stats.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 78)
    print("P3 主任务 G2（每臂训练种子数 / 均值 / 范围）")
    for k in arms:
        r = out["per_run_G2"][k]
        if r:
            print(f"  {k:7s} n={len(r)} mean={np.mean(r):.3f} range=[{min(r):.3f},{max(r):.3f}] runs={['%.3f'%v for v in r]}")
    print("-" * 78)
    for k, v in out["comparisons_vs_pi"].items():
        w = v["welch"] or {}
        print(f"  π − {k:6s}: Δ={v['delta']:+.3f} CI[{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] "
              f"h={v['cohens_h']:.2f} per-run disjoint={v['per_run_disjoint']} welch_t={w.get('t')}")
    print("=" * 78)
    print("JSON ->", os.path.join(P3, "final_stats.json"))


if __name__ == "__main__":
    main()
