"""真实数据内部的"同 caption 多样性"参照：给定同一个 caption 的多张真实图，
它们在潜空间里的两两 RMS 距离是多少？——用于校准 docs/42 的 diversity（CLIP 余弦）口径。"""
from __future__ import annotations
import json, sys
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.models.latent_patch import patchify

D = r"D:\Pi\runs\real\guofeng2430"
man = json.load(open(D + r"\manifest.json", encoding="utf-8"))
L = torch.from_numpy(np.load(D + r"\latents.npy")).float()
cm = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1)
cs = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1)
Tok = patchify((L - cm) / cs).reshape(L.shape[0], -1)      # (2430, 4096)
caps = json.load(open(D + r"\caps_v2.json", encoding="utf-8"))
groups = defaultdict(list)
for i, c in enumerate(caps):
    groups[c].append(i)

dims = Tok.shape[1]
rows = []
for c, ids in groups.items():
    if len(ids) < 2:
        continue
    X = Tok[ids]
    d = torch.cdist(X, X) / dims ** 0.5
    iu = torch.triu_indices(len(ids), len(ids), offset=1)
    rows.append((len(ids), float(d[iu[0], iu[1]].median())))
rows.sort()
print(f"caption groups with >=2 images: {len(rows)}; covering {sum(r[0] for r in rows)} images")
w = np.array([r[0] for r in rows]); v = np.array([r[1] for r in rows])
print(f"within-caption pairwise latent RMS distance: median {np.median(v):.4f}, "
      f"p25 {np.percentile(v,25):.4f}, p75 {np.percentile(v,75):.4f}")
print(f"weighted by group size: {np.average(v, weights=w):.4f}")
# 跨 caption 的随机配对（作为上限参照）
g = torch.Generator().manual_seed(0)
a = torch.randint(0, 2430, (5000,), generator=g); b = torch.randint(0, 2430, (5000,), generator=g)
d = (Tok[a] - Tok[b]).norm(dim=1) / dims ** 0.5
print(f"random cross-caption pairwise latent RMS: median {float(d.median()):.4f}")
# 全局 scale
print(f"token std {float(Tok.std()):.4f}")
# 每组平均规模
print("largest groups:", [(len(ids), c[:60]) for c, ids in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:5]])
