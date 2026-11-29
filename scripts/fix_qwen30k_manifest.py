import json

import numpy as np

p = "runs/real/qwen30k/latents.npy"
L = np.load(p, mmap_mode="r")
N = L.shape[0]
C, H, W = L.shape[1], L.shape[2], L.shape[3]
s = np.zeros(C); ss = np.zeros(C); cnt = 0
for i in range(0, N, 2048):
    c = np.asarray(L[i:i + 2048], dtype=np.float64)
    s += c.sum(axis=(0, 2, 3)); ss += (c ** 2).sum(axis=(0, 2, 3)); cnt += c.shape[0]
denom = cnt * H * W
mean = s / denom
var = ss / denom - mean ** 2
std = np.sqrt(np.maximum(var, 0))
mp = "runs/real/qwen30k/manifest.json"
m = json.load(open(mp))
m["latent_channel_mean"] = [round(float(x), 6) for x in mean]
m["latent_channel_std"] = [round(float(x), 6) for x in std]
json.dump(m, open(mp, "w"), ensure_ascii=False, indent=2)
print("NEW mean", m["latent_channel_mean"])
print("NEW std ", m["latent_channel_std"])
rp = "runs/real/qwen30k/dedup_report.json"
r = json.load(open(rp))
r["channel_mean"] = m["latent_channel_mean"]
r["channel_std"] = m["latent_channel_std"]
json.dump(r, open(rp, "w"), ensure_ascii=False, indent=1)
print("dedup_report updated")
