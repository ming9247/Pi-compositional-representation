"""逐臂短诊断（单臂 <10s，无生成采样）：模块统计 + 分 t val/train loss。"""
from __future__ import annotations
import json, math, os, sys
import numpy as np
import torch
sys.path.insert(0, r"D:\Pi")
from pi.models.arms_v2 import ArmConfig, build_arm
from pi.models.latent_patch import patchify

run = sys.argv[1]
dev = torch.device("cuda")
D = r"D:\Pi\runs\real\guofeng2430"; OUT = r"D:\Pi\runs\_diag43"
man = json.load(open(D + r"\manifest.json", encoding="utf-8"))
L = torch.from_numpy(np.load(D + r"\latents.npy")).float()
cm = torch.tensor(man["latent_channel_mean"]).view(1,4,1,1); cs = torch.tensor(man["latent_channel_std"]).view(1,4,1,1)
Tok = patchify((L-cm)/cs); sp = json.load(open(D + r"\split.json"))
tr = torch.tensor(sp["train"]); va = torch.tensor(sp["val"])
z = np.load(D + r"\text_emb.npz"); EMB = torch.from_numpy(z["emb"]); MASK = torch.from_numpy(z["mask"])
Tok_va = Tok[va].to(dev); emb_va = EMB[va].to(dev); mask_va = MASK[va].to(dev)
sub = tr[:230]; Tok_sub = Tok[sub].to(dev); emb_sub = EMB[sub].to(dev); mask_sub = MASK[sub].to(dev)

ck = torch.load(rf"D:\Pi\runs\_full\{run}\model.pt", map_location="cpu", weights_only=False)
cfg = ArmConfig(**ck["cfg"]); m = build_arm(ck["args"]["arm"], cfg).to(dev).eval(); m.load_state_dict(ck["model"])

@torch.no_grad()
def fwd(model, zt,t,emb,mask,bs=128):
    out=[]
    for s in range(0,zt.shape[0],bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v=model(zt[s:s+bs],t[s:s+bs],emb[s:s+bs].float(),text_mask=mask[s:s+bs])
        out.append(v.float())
    return torch.cat(out)

TB=[0.05,0.15,0.25,0.35,0.45,0.55,0.65,0.75,0.85,0.95]
@torch.no_grad()
def per_t(z1, emb, mask, seed=777):
    g=torch.Generator(device=dev).manual_seed(seed); z0=torch.randn(z1.shape,device=dev,generator=g); out=[]
    for tv in TB:
        t=torch.full((z1.shape[0],),tv,device=dev); zt=(1-tv)*z0+tv*z1
        out.append(float(((fwd(m,zt,t,emb,mask)-(z1-z0))**2).mean()))
    return out

@torch.no_grad()
def protocol_val():
    g=torch.Generator(device=dev).manual_seed(20240101); tot=cnt=0.0
    for s in range(0,Tok_va.shape[0],64):
        z1=Tok_va[s:s+64]; n=z1.shape[0]; z0=torch.randn(z1.shape,device=dev,generator=g)
        t=torch.rand(m,device=dev,generator=g) if False else torch.rand(n,device=dev,generator=g)
        t=t.clamp(1e-3,1-1e-3); zt=(1-t[:,None,None])*z0+t[:,None,None]*z1
        tot+=float(((fwd(m,zt,t,emb_va[s:s+n],mask_va[s:s+n])-(z1-z0))**2).mean())*n; cnt+=n
    return tot/cnt

r={"arm":ck["args"]["arm"],"width":cfg.width,"protocol_val_80k":protocol_val(),
   "val_per_t":per_t(Tok_va,emb_va,mask_va),"train_per_t":per_t(Tok_sub,emb_sub,mask_sub)}
if hasattr(m,"geometry_bias"):
    b=m.geometry_bias()[0,0].float(); sg=m.log_sigma.exp().mean(-1).clamp(0.05,2.0)
    r["geo"]={"bias_scale":float(m.bias_scale),"sigma_min":float(sg.min()),"sigma_mean":float(sg.mean()),
              "sigma_max":float(sg.max()),"bias_adjacent":float(b[0,1]),"bias_min":float(b.min())}
    with torch.no_grad():
        if getattr(m,"mode","pool")=="token_op": film,U,V=m.operator(emb_va.float(),mask_va)
        else:
            msk=mask_va[...,None].float(); pool=(emb_va.float()*msk).sum(1)/msk.sum(1).clamp_min(1.)
            film,U,V=m.operator(pool)
    gg=1+film[:,:,0].float(); prod=gg.prod(1); A=U.float()@V.float().transpose(-1,-2)
    r["operator"]={"film_gain_min":float(gg.min()),"film_gain_max":float(gg.max()),
                   "film_abs_mean":float(film[:,:,0].abs().mean()),
                   "prod_gain_median":float(prod.median()),"prod_gain_p1":float(prod.quantile(.01)),
                   "lowrank_spectral_mean":float(torch.linalg.matrix_norm(A,ord=2).mean())}
os.makedirs(OUT,exist_ok=True)
json.dump(r,open(rf"{OUT}\arm_{run}.json","w",encoding="utf-8"),ensure_ascii=False,indent=2)
print(run,"ok",round(r["protocol_val_80k"],4))
