"""正式显著性核验：Welch p、精确置换 p、Holm 校正；并核对各 AE/生成器 token 预算。"""
import json, os
import numpy as np
from scipy import stats
import torch

ROOT = r"D:\Pi"; P2 = os.path.join(ROOT, "runs", "p2")
fs = json.load(open(os.path.join(ROOT, "runs", "p3", "final_stats.json"), encoding="utf-8"))
pr = fs["per_run_G2"]
pi = np.array(pr["pi_B0"], float)


def welch(a, b):
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return float(t), float(p)


def perm_p(a, b, B=200000, seed=0):
    rng = np.random.default_rng(seed)
    obs = abs(a.mean() - b.mean())
    pool = np.concatenate([a, b]); na = len(a); n = len(pool)
    cnt = 0
    for _ in range(B):
        idx = rng.permutation(n)
        d = abs(pool[idx[:na]].mean() - pool[idx[na:]].mean())
        if d >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (B + 1)


print("=== 逐臂 vs π：Welch / 置换 / 范围 ===")
ps = {}
for arm in ["B2_64", "B2_32f", "T_VAE", "T_1D"]:
    a = np.array(pr[arm], float)
    t, pw = welch(pi, a)
    pp = perm_p(pi, a, B=100000)
    ps[arm] = pp
    print(f"  {arm:7s}: π={pi.mean():.3f} arm={a.mean():.3f} Δ={pi.mean()-a.mean():+.3f} "
          f"welch_t={t:.2f} welch_p={pw:.2e} perm_p={pp:.4f} "
          f"disjoint={pi.min()>a.max()} (pi_min={pi.min():.3f}, arm_max={a.max():.3f})")

print("\n=== Holm 校正（4 个比较，按 perm_p 升序）===")
order = sorted(ps, key=lambda k: ps[k])
m = len(order)
for i, k in enumerate(order):
    thr = 0.05 / (m - i)
    print(f"  {k:7s}: p={ps[k]:.4f}  Holm阈={thr:.4f}  {'PASS' if ps[k] <= thr else 'FAIL'}")

print("\n=== AE token 预算 ===")
aes = {
    "patch_mo2(64)": r"D:\Pi\runs\tokenizer_patch_mo2\patch_ae.pt",
    "patch_mo2_t32(32)": r"D:\Pi\runs\tokenizer_patch_mo2_t32\patch_ae.pt",
    "patch32_ap(clean32)": r"D:\Pi\runs\tokenizer_patch32_ap\patch_ae.pt",
    "tvae_mo2b": r"D:\Pi\runs\tokenizer_tvae_mo2b\tvae_ae.pt",
    "t1d_mo2": r"D:\Pi\runs\tokenizer_t1d_mo2\t1d_ae.pt",
}
for nm, p in aes.items():
    if os.path.exists(p):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck.get("cfg", ck.get("ae_cfg", {}))
        # 计算 token 数
        ntok = None
        try:
            if "grid_h" in cfg: ntok = cfg["grid_h"] * cfg["grid_w"]
            elif "n_tokens" in cfg: ntok = cfg["n_tokens"]
        except Exception: pass
        print(f"  {nm}: cfg={cfg} token_n={ntok}")

print("\n=== 生成器 dcfg（应为同架构，仅 n_slots/prim_dim 随表征）===")
gens = {"π": r"D:\Pi\runs\gen_mo2_b0\gen.pt", "B2-64": r"D:\Pi\runs\gen_mo2_tpatch_s0\gen.pt",
        "B2-32f": r"D:\Pi\runs\gen_mo2_patch32ap_s0\gen.pt", "T-VAE": r"D:\Pi\runs\gen_mo2_tvae_s0\gen.pt",
        "T-1D": r"D:\Pi\runs\gen_mo2_t1d_s0\gen.pt"}
for nm, p in gens.items():
    if os.path.exists(p):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        d = ck["dcfg"]
        print(f"  {nm}: width={d['width']} depth={d['depth']} heads={d['heads']} "
              f"n_slots={d['n_slots']} prim_dim={d['prim_dim']} repr={ck.get('repr')}")
