"""对【已训练】权重做网格对称性检验：π 是否能区分"上/下、左/右"？
指标：rel = ||f(P·x) − P·f(x)|| / ||f(x)||。≈0 表示该臂对网格旋转/翻转严格等变 ⇒ 没有绝对位置信息。
"""
from __future__ import annotations
import json, sys
import torch
sys.path.insert(0, r"D:\Pi")
from pi.models.arms_v2 import ArmConfig, build_arm
from pi.models.latent_patch import patchify

dev = torch.device("cuda")
D = r"D:\Pi\runs\real\guofeng2430"
man = json.load(open(D + r"\manifest.json", encoding="utf-8"))
L = torch.from_numpy(__import__("numpy").load(D + r"\latents.npy")).float()
cm = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1)
cs = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1)
Tok = patchify((L - cm) / cs)
z = __import__("numpy").load(D + r"\text_emb.npz")
emb = torch.from_numpy(z["emb"][:8]).to(dev); mask = torch.from_numpy(z["mask"][:8]).to(dev)
x = Tok[:8].to(dev); t = torch.full((8,), 0.5, device=dev)
g = 8
idx = torch.arange(64).view(g, g)
perm_rot = idx.t().flip(0).reshape(-1).to(dev)
perm_flip = idx.flip(1).reshape(-1).to(dev)

for run in ["pi_s0", "pi_v2a_s1", "pi_v2b_s0", "dit_s0", "mmdit_s0"]:
    ck = torch.load(rf"D:\Pi\runs\_full\{run}\model.pt", map_location="cpu", weights_only=False)
    m = build_arm(ck["args"]["arm"], ArmConfig(**ck["cfg"])).to(dev).eval()
    m.load_state_dict(ck["model"])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        y = m(x, t, emb, text_mask=mask).float()
        yr = m(x[:, perm_rot], t, emb, text_mask=mask).float()
        yf = m(x[:, perm_flip], t, emb, text_mask=mask).float()
    rel_r = float(((yr - y[:, perm_rot]).norm() / y.norm()))
    rel_f = float(((yf - y[:, perm_flip]).norm() / y.norm()))
    if hasattr(m, "log_sigma"):
        sg = m.log_sigma.exp().mean(-1).clamp(0.05, 2.0)
        extra = f" sigma[min/mean/max]={float(sg.min()):.3f}/{float(sg.mean()):.3f}/{float(sg.max()):.3f} bias_scale={float(m.bias_scale):.3f}"
    else:
        extra = ""
    print(f"{run:11s} rot90 rel={rel_r:.4f}  hflip rel={rel_f:.4f}  "
          f"{'<-- 几乎无位置信息' if max(rel_r, rel_f) < 0.02 else ''}{extra}")
    del m; torch.cuda.empty_cache()
