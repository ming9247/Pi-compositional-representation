import json, math, sys
import numpy as np, torch
sys.path.insert(0, r"D:\Pi")
from pi.models.latent_patch import patchify

D = r"D:\Pi\runs\real\guofeng2430"
man = json.load(open(D + r"\manifest.json", encoding="utf-8"))
L = torch.from_numpy(np.load(D + r"\latents.npy")).float()
cm = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1); cs = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1)
Tok = patchify((L - cm) / cs)
sp = json.load(open(D + r"\split.json")); tr = torch.tensor(sp["train"]); va = torch.tensor(sp["val"])
Tok_tr = Tok[tr]; Tok_va = Tok[va]
dev = "cuda"

def gain(lam, t): return (t * lam - (1 - t)) / (t * t * lam + (1 - t) ** 2)

class GP:
    def __init__(self, T):
        X = T.reshape(-1, T.shape[-1]); self.mu = X.mean(0, keepdim=True).to(dev)
        C = torch.cov((X - self.mu.cpu()).t()); lam, V = torch.linalg.eigh(C)
        self.lam, self.V = lam.clamp_min(1e-6).to(dev), V.to(dev)
    def __call__(self, zt, t):
        zt = zt.to(dev); t = t.to(dev)
        x = zt - t[:, None, None] * self.mu
        c = x @ self.V
        return (c * gain(self.lam[None, None], t[:, None, None])) @ self.V.t() + self.mu

gp = GP(Tok_tr)
g = torch.Generator(device=dev).manual_seed(777)
z1 = Tok_va.to(dev); z0 = torch.randn(z1.shape, device=dev, generator=g)
print("gauss-patch64 val per-t:", end=" ")
vals = []
for tv in [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]:
    t = torch.full((z1.shape[0],), tv, device=dev)
    zt = (1 - tv) * z0 + tv * z1
    vals.append(round(float(((gp(zt, t) - (z1 - z0)) ** 2).mean()), 3))
print(vals)

# 真正的"未见 val"参照：排除与 train 完全重复的图
import hashlib
h = [hashlib.md5(x.tobytes()).hexdigest() for x in np.load(D + r"\latents.npy")]
trh = {h[i] for i in sp["train"]}
novel = [i for i in sp["val"] if h[i] not in trh]
print(f"novel val imgs: {len(novel)} / {len(sp['val'])}")
Xtr = Tok_tr.reshape(Tok_tr.shape[0], -1).to(dev)
Xn = Tok[novel].reshape(len(novel), -1).to(dev)
d = torch.cdist(Xn, Xtr) / 4096 ** 0.5
print("novel val -> train NN latent RMS: median %.4f p10 %.4f p90 %.4f" % (
    float(d.min(1).values.median()), float(d.min(1).values.quantile(.1)), float(d.min(1).values.quantile(.9))))
# 真实"同 caption 不同图"的多样性（排除重复）
from collections import defaultdict
caps = json.load(open(D + r"\caps_v2.json", encoding="utf-8"))
groups = defaultdict(list)
for i in range(len(caps)):
    groups[caps[i]].append(i)
dd = []
X = Tok.reshape(len(Tok), -1)
for c, ids in groups.items():
    if len(ids) < 2: continue
    u = list({h[i]: i for i in ids}.values())   # 去重
    if len(u) < 2: continue
    Y = X[u]
    dist = torch.cdist(Y, Y) / 4096 ** 0.5
    iu = torch.triu_indices(len(u), len(u), offset=1)
    dd.append(dist[iu[0], iu[1]].median().item())
print("real within-caption (dedup) latent RMS: median %.4f  n_groups=%d" % (float(np.median(dd)), len(dd)))
