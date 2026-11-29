"""解码 qwen15k 训练 latent（caps16 的 16 个索引）→ 训练集原图（VAE 重建，≈原图）。
用 ComfyUI python 运行（它有 diffusers + VAE）。输出 runs/m3b/cloud/compare/orig/cap{ci}.png。
"""
import sys, os, json
sys.path.insert(0, r"D:\Pi")
import numpy as np
import torch
from PIL import Image
from pi.models.vae_io import load_sd_vae

caps = json.load(open(r"D:\Pi\runs\m2\qb\caps16.json", encoding="utf-8"))
idx = caps["indices"]
Z = np.load(r"D:\Pi\runs\real\qwen15k\latents.npy")
out = r"D:\Pi\runs\m3b\cloud\compare\orig"
os.makedirs(out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
vae, sf = load_sd_vae(dev)
print("vae loaded, sf=", sf, "device=", dev, "Z=", Z.shape)

with torch.no_grad():
    for ci, gi in enumerate(idx):
        x = torch.from_numpy(np.asarray(Z[gi], dtype=np.float32)).unsqueeze(0).to(dev) / float(sf)
        img = vae.decode(x).sample.clamp(-1, 1)
        arr = ((img + 1) / 2).clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).cpu().numpy()[0]
        Image.fromarray(arr).save(os.path.join(out, f"cap{ci}.png"))
        print("cap", ci, "gi", gi, "saved", arr.shape)
print("DONE", out)
