"""docs/42 之后的零训练诊断（只读已有权重/数据，不改任何现有代码）。

A. π 系学到的几何偏置 / FiLM / 低秩算子到底多大
B. 分时间步 t 的 train/val flow-loss，并与"线性高斯最优去噪器"基线对比
C. 潜空间记忆化检验：生成样本到训练集最近邻距离（val caption / train caption）

运行：D:\Pi\.venv\Scripts\python.exe D:\Pi\runs\_diag43\diag_static.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch

ROOT = r"D:\Pi"
sys.path.insert(0, ROOT)
from pi.models.arms_v2 import ArmConfig, build_arm  # noqa: E402
from pi.models.latent_patch import patchify  # noqa: E402

dev = torch.device("cuda")
D = os.path.join(ROOT, "runs", "real", "guofeng2430")
OUT = os.path.join(ROOT, "runs", "_diag43")
RUNS = ["pi_s0", "pi_v2a_s1", "pi_v2b_s0", "dit_s0", "mmdit_s0"]

man = json.load(open(os.path.join(D, "manifest.json"), encoding="utf-8"))
L = torch.from_numpy(np.load(os.path.join(D, "latents.npy"))).float()
cm = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1)
cs = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1)
Tok = patchify((L - cm) / cs)                                   # (2430,64,64)
sp = json.load(open(os.path.join(D, "split.json")))
tr = torch.tensor(sp["train"]); va = torch.tensor(sp["val"])
z = np.load(os.path.join(D, "text_emb.npz"))
EMB = torch.from_numpy(z["emb"]); MASK = torch.from_numpy(z["mask"])
Tok_tr = Tok[tr].to(dev); Tok_va = Tok[va].to(dev)
emb_va = EMB[va].to(dev); mask_va = MASK[va].to(dev)
sub = tr[:230]
Tok_sub = Tok[sub].to(dev); emb_sub = EMB[sub].to(dev); mask_sub = MASK[sub].to(dev)
print(f"train {tuple(Tok_tr.shape)} val {tuple(Tok_va.shape)}; token std={float(Tok_tr.std()):.3f} mean={float(Tok_tr.mean()):.3f}")


def load(run):
    ck = torch.load(os.path.join(ROOT, "runs", "_full", run, "model.pt"), map_location="cpu", weights_only=False)
    cfg = ArmConfig(**ck["cfg"])
    model = build_arm(ck["args"]["arm"], cfg).to(dev).eval()
    model.load_state_dict(ck["model"])
    return ck["args"]["arm"], cfg, model


@torch.no_grad()
def fwd(model, zt, t, emb, mask, bs=64):
    outs = []
    for s in range(0, zt.shape[0], bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = model(zt[s:s + bs], t[s:s + bs], emb[s:s + bs].float(), text_mask=mask[s:s + bs])
        outs.append(v.float())
    return torch.cat(outs)


@torch.no_grad()
def protocol_val(pred_fn):
    """逐字复刻 train_v2_fast.eval_val_raw 的噪声/时间步（t~U，seed 20240101，val_batch 64）。"""
    g = torch.Generator(device=dev).manual_seed(20240101)
    tot, cnt = 0.0, 0
    for s in range(0, Tok_va.shape[0], 64):
        z1 = Tok_va[s:s + 64]; m = z1.shape[0]
        z0 = torch.randn(z1.shape, device=dev, generator=g)
        t = torch.rand(m, device=dev, generator=g).clamp(1e-3, 1 - 1e-3)
        tt = t[:, None, None]
        zt = (1 - tt) * z0 + tt * z1
        v = pred_fn(zt, t, s, m)
        tot += float(((v - (z1 - z0)) ** 2).mean()) * m; cnt += m
    return tot / cnt


T_BINS = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]


@torch.no_grad()
def per_t(pred_fn, z1):
    g = torch.Generator(device=dev).manual_seed(777)
    z0 = torch.randn(z1.shape, device=dev, generator=g)
    out = []
    for tv in T_BINS:
        t = torch.full((z1.shape[0],), tv, device=dev)
        zt = (1 - tv) * z0 + tv * z1
        v = pred_fn(zt, t)
        out.append(float(((v - (z1 - z0)) ** 2).mean()))
    return out


# ---------------------------------------------------------------- 线性高斯基线
def gauss_gain(lam, t):
    return (t * lam - (1 - t)) / (t * t * lam + (1 - t) ** 2)


class GaussFull:
    """全协方差线性高斯最优去噪器（训练集均值+协方差，带各向同性收缩 alpha）。"""

    def __init__(self, X, alpha):
        self.mu = X.mean(0, keepdim=True)
        Xc = X - self.mu
        U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
        lam = S ** 2 / (X.shape[0] - 1)
        tot = float(lam.sum()) / X.shape[1]
        self.V = Vh.t()                       # (d,r)
        self.lam = (1 - alpha) * lam + alpha * tot
        self.lam_res = alpha * tot

    def __call__(self, zt, t):
        b = zt.shape[0]
        x = zt.reshape(b, -1) - t[:, None] * self.mu
        c = x @ self.V
        g = gauss_gain(self.lam[None], t[:, None])
        gres = gauss_gain(torch.full_like(t, self.lam_res), t)[:, None]
        v = (c * g) @ self.V.t() + gres * (x - c @ self.V.t()) + self.mu
        return v.reshape(zt.shape)


class GaussPatch:
    """逐 token 共享的 64 维协方差（=纯局部、平移等变的线性去噪器）。"""

    def __init__(self, T):
        X = T.reshape(-1, T.shape[-1])
        self.mu = X.mean(0, keepdim=True)
        C = torch.cov((X - self.mu).t())
        lam, V = torch.linalg.eigh(C)
        self.lam, self.V = lam.clamp_min(1e-6), V

    def __call__(self, zt, t):
        b, n, d = zt.shape
        x = zt - t[:, None, None] * self.mu
        c = x @ self.V
        g = gauss_gain(self.lam[None, None], t[:, None, None])
        return (c * g) @ self.V.t() + self.mu


res = {"t_bins": T_BINS}
iso = lambda zt, t: gauss_gain(torch.ones_like(t), t)[:, None, None] * zt
zero = lambda zt, t: torch.zeros_like(zt)
gp = GaussPatch(Tok_tr)
Xtr = Tok_tr.reshape(Tok_tr.shape[0], -1)
# 收缩系数只在训练集内部留出上选（不碰 val）
perm = torch.randperm(Xtr.shape[0], generator=torch.Generator().manual_seed(0)).to(dev)
fit_idx, ho_idx = perm[:2000], perm[2000:]
best = None
for a in [0.003, 0.01, 0.03, 0.1, 0.3]:
    gf = GaussFull(Xtr[fit_idx], a)
    lo = float(np.mean(per_t(gf, Tok_tr[ho_idx])))
    print(f"[gauss-full] alpha={a} train-internal holdout mean-per-t loss {lo:.4f}")
    if best is None or lo < best[1]:
        best = (a, lo)
gfull = GaussFull(Xtr, best[0])
print("[gauss-full] chosen alpha", best[0])
base = {}
for name, fn in [("zero(v=0)", zero), ("gauss-iso", iso), ("gauss-patch64", gp), ("gauss-full", gfull)]:
    base[name] = {
        "protocol_val": protocol_val(lambda zt, t, s, m, fn=fn: fn(zt, t)),
        "val_per_t": per_t(fn, Tok_va), "train_per_t": per_t(fn, Tok_sub),
    }
    print(f"[baseline] {name:14s} protocol-val={base[name]['protocol_val']:.4f} "
          f"val/t={np.round(base[name]['val_per_t'], 3).tolist()}")
res["baselines"] = base
res["gauss_full_alpha"] = best[0]

# ---------------------------------------------------------------- 记忆化参照
Xva = Tok_va.reshape(Tok_va.shape[0], -1)
dim = Xtr.shape[1]


def nn_stats(G, exclude_self=False):
    d = torch.cdist(G, Xtr) / math.sqrt(dim)          # RMS / 维
    if exclude_self:
        d = d + torch.eye(d.shape[0], d.shape[1], device=dev) * 1e6
    top = d.topk(2, largest=False)
    return top.values[:, 0], top.values[:, 1], top.indices[:, 0]


ref_d1, ref_d2, _ = nn_stats(Xva)
tr_d1, _, _ = nn_stats(Xtr[:230], exclude_self=True)
REF = float(ref_d1.median())
res["mem_reference"] = {"real_val_to_train_nn_rms_median": REF,
                        "real_val_d1_over_d2_median": float((ref_d1 / ref_d2).median()),
                        "real_train_to_train_nn_rms_median": float(tr_d1.median())}
print("[mem-ref] real val→train NN RMS median", round(REF, 4), "| d1/d2", round(res["mem_reference"]["real_val_d1_over_d2_median"], 3),
      "| train→train(LOO)", round(float(tr_d1.median()), 4))


@torch.no_grad()
def sample(model, emb, mask, seed, steps=40):
    g = torch.Generator(device=dev).manual_seed(seed)
    zz = torch.randn(emb.shape[0], 64, 64, device=dev, generator=g)
    for i in range(steps):
        t = torch.full((emb.shape[0],), i / steps, device=dev)
        zz = zz + fwd(model, zz, t, emb, mask) / steps
    return zz


def mem_block(model, emb, mask, paired):
    g0 = sample(model, emb, mask, 0).reshape(emb.shape[0], -1)
    g1 = sample(model, emb, mask, 1).reshape(emb.shape[0], -1)
    d1, d2, idx = nn_stats(g0)
    pair = (g0 - paired.reshape(paired.shape[0], -1)).norm(dim=1) / math.sqrt(dim)
    seedd = (g0 - g1).norm(dim=1) / math.sqrt(dim)
    return {
        "nn_train_rms_median": float(d1.median()),
        "nn_train_over_real_ref": float(d1.median()) / REF,
        "frac_near_copy(d1<0.5*ref)": float((d1 < 0.5 * REF).float().mean()),
        "frac_d1_over_d2_lt_1/3": float((d1 / d2 < 1 / 3).float().mean()),
        "dist_to_paired_image_median": float(pair.median()),
        "seed_pair_rms_median": float(seedd.median()),
        "gen_std": float(g0.std()),
    }, idx


# ---------------------------------------------------------------- 逐臂
for run in RUNS:
    arm, cfg, model = load(run)
    r = {"arm": arm, "width": cfg.width}
    r["protocol_val_80k"] = protocol_val(lambda zt, t, s, m: fwd(model, zt, t, emb_va[s:s + m], mask_va[s:s + m]))
    r["val_per_t"] = per_t(lambda zt, t: fwd(model, zt, t, emb_va, mask_va), Tok_va)
    r["train_per_t"] = per_t(lambda zt, t: fwd(model, zt, t, emb_sub, mask_sub), Tok_sub)
    # A：几何 / 算子
    if hasattr(model, "geometry_bias"):
        b = model.geometry_bias()[0, 0].float()
        sig = model.log_sigma.exp().mean(-1).clamp(0.05, 2.0)
        adj = float(b[0, 1]); far = float(b.min())
        r["geo"] = {"bias_scale": float(model.bias_scale), "sigma_min": float(sig.min()), "sigma_mean": float(sig.mean()),
                    "sigma_max": float(sig.max()), "bias_adjacent(0,1)": adj, "bias_most_negative": far,
                    "attn_weight_ratio_far_vs_self": math.exp(far)}
        with torch.no_grad():
            if getattr(model, "mode", "pool") == "token_op":
                film, U, V = model.operator(emb_va.float(), mask_va)
            else:
                m_ = mask_va[..., None].float()
                pool = (emb_va.float() * m_).sum(1) / m_.sum(1).clamp_min(1.0)
                film, U, V = model.operator(pool)
        gain = 1 + film[:, :, 0].float()                        # (B,L,W)
        prod = gain.prod(dim=1)                                 # 12 层连乘增益
        A = U.float() @ V.float().transpose(-1, -2)             # (B,W,W)
        sv = torch.linalg.matrix_norm(A, ord=2)
        r["operator"] = {
            "film_gain_min": float(gain.min()), "film_gain_max": float(gain.max()),
            "film_|scale|_mean": float(film[:, :, 0].abs().mean()), "film_|shift|_mean": float(film[:, :, 1].abs().mean()),
            "prod12_gain_median": float(prod.median()), "prod12_gain_p1": float(prod.quantile(0.01)),
            "prod12_gain_p99": float(prod.quantile(0.99)),
            "film_scale_std_across_captions/abs_mean": float(film[:, :, 0].std(0).mean() / film[:, :, 0].abs().mean()),
            "lowrank_spectral_norm_mean": float(sv.mean()),
            "lowrank_std_across_captions_rel": float(A.std(0).norm() / A.mean(0).norm()),
        }
    # C：记忆化
    r["mem_val_caption"], _ = mem_block(model, emb_va, mask_va, Tok_va)
    r["mem_train_caption"], idx = mem_block(model, emb_sub, mask_sub, Tok_sub)
    r["mem_train_caption"]["frac_nn_is_own_paired_image"] = float((idx == torch.arange(230, device=dev)).float().mean())
    res[run] = r
    print(f"\n== {run} ({arm}, w{cfg.width}) protocol-val@80k={r['protocol_val_80k']:.4f}")
    print("  val/t  ", np.round(r["val_per_t"], 3).tolist())
    print("  train/t", np.round(r["train_per_t"], 3).tolist())
    if "geo" in r:
        print("  geo", {k: round(v, 4) for k, v in r["geo"].items()})
        print("  op ", {k: round(v, 4) for k, v in r["operator"].items()})
    print("  mem[val cap]  ", {k: round(v, 4) for k, v in r["mem_val_caption"].items()})
    print("  mem[train cap]", {k: round(v, 4) for k, v in r["mem_train_caption"].items()})
    del model
    torch.cuda.empty_cache()

json.dump(res, open(os.path.join(OUT, "diag_static.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\nsaved", os.path.join(OUT, "diag_static.json"))
