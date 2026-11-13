"""高效版诊断（GPU，约 3-5 分钟）。替换 diag_static.py 的昂贵全协方差 SVD：
用 Gram 矩阵特征分解（2200×2200）等价得到 X 的右奇异向量，避免 2000×4096 SVD。

输出 runs/_diag43/diag_fast.json + 控制台表格。
"""
from __future__ import annotations
import json, math, os, sys, time
import numpy as np
import torch
sys.path.insert(0, r"D:\Pi")
from pi.models.arms_v2 import ArmConfig, build_arm
from pi.models.latent_patch import patchify

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

dev = torch.device("cuda")
D = r"D:\Pi\runs\real\guofeng2430"; OUT = r"D:\Pi\runs\_diag43"
man = json.load(open(D + r"\manifest.json", encoding="utf-8"))
L = torch.from_numpy(np.load(D + r"\latents.npy")).float()
cm = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1)
cs = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1)
Tok = patchify((L - cm) / cs)
sp = json.load(open(D + r"\split.json"))
tr = torch.tensor(sp["train"]); va = torch.tensor(sp["val"])
z = np.load(D + r"\text_emb.npz")
EMB = torch.from_numpy(z["emb"]); MASK = torch.from_numpy(z["mask"])
Tok_tr = Tok[tr].to(dev); Tok_va = Tok[va].to(dev)
emb_va = EMB[va].to(dev); mask_va = MASK[va].to(dev)
sub = tr[:230]; Tok_sub = Tok[sub].to(dev); emb_sub = EMB[sub].to(dev); mask_sub = MASK[sub].to(dev)
dim = 64 * 64
log("data", tuple(Tok_tr.shape))

def load(run):
    ck = torch.load(os.path.join(r"runs\_full", run, "model.pt"), map_location="cpu", weights_only=False)
    cfg = ArmConfig(**ck["cfg"]); m = build_arm(ck["args"]["arm"], cfg).to(dev).eval()
    m.load_state_dict(ck["model"]); return ck["args"]["arm"], cfg, m

@torch.no_grad()
def fwd(m, zt, t, emb, mask, bs=96):
    outs = []
    for s in range(0, zt.shape[0], bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = m(zt[s:s+bs], t[s:s+bs], emb[s:s+bs].float(), text_mask=mask[s:s+bs])
        outs.append(v.float())
    return torch.cat(outs)

@torch.no_grad()
def protocol_val(pred):
    g = torch.Generator(device=dev).manual_seed(20240101); tot = cnt = 0.0
    for s in range(0, Tok_va.shape[0], 64):
        z1 = Tok_va[s:s+64]; m_ = z1.shape[0]
        z0 = torch.randn(z1.shape, device=dev, generator=g)
        t = torch.rand(m_, device=dev, generator=g).clamp(1e-3, 1-1e-3)
        zt = (1-t[:,None,None])*z0 + t[:,None,None]*z1
        tot += float(((pred(zt,t,s,m_)-(z1-z0))**2).mean())*m_; cnt += m_
    return tot/max(cnt,1)

T_BINS = [0.05,0.15,0.25,0.35,0.45,0.55,0.65,0.75,0.85,0.95]
@torch.no_grad()
def per_t(pred, z1):
    g = torch.Generator(device=dev).manual_seed(777)
    z0 = torch.randn(z1.shape, device=dev, generator=g); out=[]
    for tv in T_BINS:
        t = torch.full((z1.shape[0],), tv, device=dev)
        zt = (1-tv)*z0 + tv*z1
        out.append(float(((pred(zt,t)-(z1-z0))**2).mean()))
    return out

# ---------- 线性高斯基线（Gram 特征分解） ----------
def gain(lam, t): return (t*lam-(1-t))/(t*t*lam+(1-t)**2)

class GaussFull:
    def __init__(self, X, alpha, precomputed=None):
        self.mu = X.mean(0, keepdim=True)
        Xc = X - self.mu
        n = X.shape[0]
        if precomputed is None:
            G = Xc @ Xc.t()                                  # (n,n)
            lam, U = torch.linalg.eigh(G)                    # U(n,r), lam(r,)
            lam = (lam.clamp_min(0) / (n - 1))[:, None]      # Gram→covariance
            keep = lam[:, 0] > 1e-8 * lam.max()
            lam, U = lam[keep], U[:, keep]
            V = Xc.t() @ U / (lam * (n - 1)).sqrt().t()      # (d,r) 单位正交
        else:
            lam, V = precomputed
        self.V = V
        tot = float(lam.mean())
        self.lam = (1-alpha)*lam.t().squeeze(0) + alpha*tot
        self.lam_res = alpha*tot
    def __call__(self, zt, t):
        b = zt.shape[0]; x = zt.reshape(b,-1) - t[:,None]*self.mu
        c = x @ self.V
        return ((c*gain(self.lam[None], t[:,None])) @ self.V.t()
                + gain(torch.full_like(t,self.lam_res), t)[:,None]*(x - c@self.V.t()) + self.mu).reshape(zt.shape)

class GaussPatch:
    def __init__(self, T):
        X = T.reshape(-1, T.shape[-1]); self.mu = X.mean(0, keepdim=True)
        C = torch.cov((X-self.mu).t()); lam, V = torch.linalg.eigh(C)
        self.lam, self.V = lam.clamp_min(1e-6), V
    def __call__(self, zt, t):
        x = zt - t[:,None,None]*self.mu
        c = x @ self.V
        return (c*gain(self.lam[None,None], t[:,None,None])) @ self.V.t() + self.mu

iso = lambda zt,t: gain(torch.ones_like(t), t)[:,None,None]*zt
zero = lambda zt,t: torch.zeros_like(zt)
gp = GaussPatch(Tok_tr)
Xtr = Tok_tr.reshape(Tok_tr.shape[0], -1)
# Gram 只算一次，alpha 扫描复用 V/lam
Xc = Xtr - Xtr.mean(0, keepdim=True)
G = Xc @ Xc.t(); lam, U = torch.linalg.eigh(G)
lam = (lam.clamp_min(0) / (Xtr.shape[0]-1))[:, None]
keep = lam[:,0] > 1e-8*lam.max(); lam, U = lam[keep], U[:,keep]
Vpre = Xc.t() @ U / (lam*(Xtr.shape[0]-1)).sqrt().t()
lamv = lam.t().squeeze(0)
perm = torch.randperm(Xtr.shape[0], generator=torch.Generator().manual_seed(0)).to(dev)
fit, ho = perm[:2000], perm[2000:]
best = None
for a in [0.003,0.01,0.03,0.1,0.3]:
    gf = GaussFull(Xtr[fit], a, precomputed=(lamv, Vpre))
    lo = float(np.mean(per_t(gf, Tok_tr[ho])))
    log(f"[gauss-full] alpha={a} internal-holdout per-t {lo:.4f}")
    best = (a, lo) if best is None or lo < best[1] else best
gfull = GaussFull(Xtr, best[0], precomputed=(lamv, Vpre))
log("chosen alpha", best[0], "rank", int(lamv.numel()))

base = {}
for name, fn in [("zero(v=0)",zero),("gauss-iso",iso),("gauss-patch64",gp),("gauss-full",gfull)]:
    base[name] = {"protocol_val": protocol_val(lambda zt,t,s,m,fn=fn: fn(zt,t)),
                  "val_per_t": per_t(fn, Tok_va), "train_per_t": per_t(fn, Tok_sub)}
    log(f"[baseline] {name:14s} protocol-val={base[name]['protocol_val']:.4f}")
res = {"t_bins": T_BINS, "baselines": base, "gauss_full_alpha": best[0], "gauss_rank": int(lamv.numel())}

# ---------- 记忆化参照 ----------
Xva = Tok_va.reshape(Tok_va.shape[0], -1)
def nn(G):
    d = torch.cdist(G, Xtr)/math.sqrt(dim)
    return d.topk(2, largest=False).values
ref_d = nn(Xva); REF = float(ref_d[:,0].median())
res["mem_reference"] = {"real_val_to_train_nn_rms_median": REF,
                        "real_val_d1_over_d2_median": float((ref_d[:,0]/ref_d[:,1]).median())}
log("mem-ref real val->train NN RMS", round(REF,4))

@torch.no_grad()
def sample(m, emb, mask, seed, steps=40):
    g = torch.Generator(device=dev).manual_seed(seed)
    zz = torch.randn(emb.shape[0], 64, 64, device=dev, generator=g)
    for i in range(steps):
        zz = zz + fwd(m, zz, torch.full((emb.shape[0],), i/steps, device=dev), emb, mask)/steps
    return zz

def mem_block(m, emb, mask, paired):
    g0 = sample(m, emb, mask, 0).reshape(emb.shape[0],-1)
    g1 = sample(m, emb, mask, 1).reshape(emb.shape[0],-1)
    d = torch.cdist(g0, Xtr)/math.sqrt(dim)
    top = d.topk(2, largest=False)
    d1, d2, idx = top.values[:,0], top.values[:,1], top.indices[:,0]
    return {"nn_train_rms_median": float(d1.median()),
            "nn_over_real_ref": float(d1.median())/REF,
            "frac_near_copy": float((d1 < 0.5*REF).float().mean()),
            "frac_d1_over_d2_lt_half": float((d1/d2 < 0.5).float().mean()),
            "dist_to_paired_image": float(((g0-paired.reshape(paired.shape[0],-1)).norm(dim=1)/math.sqrt(dim)).median()),
            "seed_pair_rms": float(((g0-g1).norm(dim=1)/math.sqrt(dim)).median()),
            "gen_std": float(g0.std())}, idx

RUNS = ["pi_s0","pi_v2a_s1","pi_v2b_s0","dit_s0","mmdit_s0"]
for run in RUNS:
    arm, cfg, m = load(run); r = {"arm": arm, "width": cfg.width}
    r["protocol_val_80k"] = protocol_val(lambda zt,t,s,mm,m=m: fwd(m, zt, t, emb_va[s:s+mm], mask_va[s:s+mm]))
    r["val_per_t"] = per_t(lambda zt,t: fwd(m, zt, t, emb_va, mask_va), Tok_va)
    r["train_per_t"] = per_t(lambda zt,t: fwd(m, zt, t, emb_sub, mask_sub), Tok_sub)
    if hasattr(m, "geometry_bias"):
        b = m.geometry_bias()[0,0].float()
        sg = m.log_sigma.exp().mean(-1).clamp(0.05,2.0)
        r["geo"] = {"bias_scale": float(m.bias_scale), "sigma_min": float(sg.min()), "sigma_mean": float(sg.mean()),
                    "sigma_max": float(sg.max()), "bias_adjacent": float(b[0,1]), "bias_min": float(b.min()),
                    "attn_ratio_far_vs_self": math.exp(float(b.min()))}
        with torch.no_grad():
            if getattr(m, "mode", "pool") == "token_op":
                film,U,V = m.operator(emb_va.float(), mask_va)
            else:
                msk = mask_va[...,None].float(); pool = (emb_va.float()*msk).sum(1)/msk.sum(1).clamp_min(1.)
                film,U,V = m.operator(pool)
        g_ = 1+film[:,:,0].float(); prod = g_.prod(1)
        A = U.float()@V.float().transpose(-1,-2); sv = torch.linalg.matrix_norm(A, ord=2)
        r["operator"] = {"film_gain_min": float(g_.min()), "film_gain_max": float(g_.max()),
                         "film_scale_abs_mean": float(film[:,:,0].abs().mean()),
                         "film_scale_across_caption_relstd": float(film[:,:,0].std(0).mean()/film[:,:,0].abs().mean()),
                         "prod_gain_median": float(prod.median()), "prod_gain_p1": float(prod.quantile(.01)),
                         "prod_gain_p99": float(prod.quantile(.99)),
                         "lowrank_spectral_mean": float(sv.mean()),
                         "lowrank_across_caption_relstd": float(A.std(0).norm()/A.mean(0).norm())}
    r["mem_val"], _ = mem_block(m, emb_va, mask_va, Tok_va)
    r["mem_train"], idx = mem_block(m, emb_sub, mask_sub, Tok_sub)
    r["mem_train"]["frac_nn_is_paired"] = float((idx == torch.arange(230, device=dev)).float().mean())
    res[run] = r
    log(f"== {run} ({arm}) protocol-val@80k={r['protocol_val_80k']:.4f}")
    log("  val/t  ", [round(x,3) for x in r["val_per_t"]])
    log("  train/t", [round(x,3) for x in r["train_per_t"]])
    if "geo" in r: log("  geo", {k: round(v,3) for k,v in r["geo"].items()})
    if "operator" in r: log("  op ", {k: round(v,3) for k,v in r["operator"].items()})
    log("  mem[val]  ", {k: round(v,3) for k,v in r["mem_val"].items()})
    log("  mem[train]", {k: round(v,3) for k,v in r["mem_train"].items()})
    del m; torch.cuda.empty_cache()

json.dump(res, open(os.path.join(OUT,"diag_fast.json"),"w",encoding="utf-8"), ensure_ascii=False, indent=2)
log("saved diag_fast.json")
