"""把真实风格图编码成 VAE latent（冻结 VAE），供训练 π 用。

用法（必须用 ComfyUI 的 python，因为只有它装了 diffusers）：
    "D:\\ComfyUI-aki-v1.4\\ComfyUI-aki-v1.4\\python\\python.exe" D:\\Pi\\scripts\\prepare_real_latents.py ^
        --folder "D:\\图片\\古风" --n 500 --size 256 --out D:\\Pi\\runs\\real\\guofeng

产物：
    <out>/latents.npy   (N,4,H/8,W/8) float16
    <out>/manifest.json 路径、尺寸、scaling_factor、latent 通道均值/方差
    <out>/_recon.png    8 张原图 vs VAE 重建（肉眼验收 VAE 是否正常）
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pi.data.real_images import list_images, load_image_tensor
from pi.models.vae_io import load_sd_vae


def save_montage(orig, rec, path):
    """orig/rec: list of (3,H,W) in [-1,1] -> 竖排的 (原图 | 重建) 对比条。"""
    rows = [torch.cat([(a.clamp(-1, 1) + 1) / 2, (b.clamp(-1, 1) + 1) / 2], dim=2)
            for a, b in zip(orig, rec)]           # 每行 (3,H,2W)
    stack = torch.cat(rows, dim=1)               # (3, k*H, 2W)
    Image.fromarray((stack.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype("uint8")).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=r"D:\图片\古风")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default=r"D:\Pi\runs\real\guofeng")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)

    all_imgs = list_images(args.folder)
    if not all_imgs:
        raise SystemExit(f"no images under {args.folder}")
    n = min(args.n, len(all_imgs))
    imgs = random.sample(all_imgs, n)
    print(f"folder={args.folder}\nfound={len(all_imgs)} using={n} size={args.size}")

    vae, sf = load_sd_vae(dev)
    print(f"VAE loaded, scaling_factor={sf}")

    latents = []
    recon_pairs_x, recon_pairs_r = [], []
    recon_psnr = []
    with torch.no_grad():
        for i in range(0, n, args.batch):
            batch_paths = imgs[i:i + args.batch]
            x = torch.stack([load_image_tensor(p, args.size) for p in batch_paths]).to(dev)
            x = x * 2 - 1
            z = vae.encode(x).latent_dist.mode() * sf
            latents.append(z.to(torch.float16).cpu())
            if len(recon_pairs_x) < 8:
                rec = vae.decode(z / sf).sample.clamp(-1, 1)
                mse = torch.mean((rec - x) ** 2, dim=(1, 2, 3))
                recon_psnr += [float(10 * torch.log10(4.0 / mse).mean())]
                for j in range(min(8 - len(recon_pairs_x), x.shape[0])):
                    recon_pairs_x.append(x[j].cpu())
                    recon_pairs_r.append(rec[j].cpu())
            print(f"  encoded {min(i+args.batch, n)}/{n}", end="\r")
    print()

    L = torch.cat(latents, dim=0)  # (N,4,32,32) float16
    mean = L.float().mean(dim=(0, 2, 3))                 # (4,)
    std = L.float().std(dim=(0, 2, 3)).clamp_min(1e-4)   # (4,)
    np.save(os.path.join(args.out, "latents.npy"), L.numpy())

    manifest = {
        "folder": args.folder, "n": n, "size": args.size, "seed": args.seed,
        "scaling_factor": sf, "latent_shape": list(L.shape[1:]),
        "latent_channel_mean": mean.tolist(), "latent_channel_std": std.tolist(),
        "recon_psnr_mean": float(np.mean(recon_psnr)) if recon_psnr else None,
        "paths": imgs,
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    if recon_pairs_x:
        save_montage(recon_pairs_x, recon_pairs_r, os.path.join(args.out, "_recon.png"))
    print(f"saved latents {tuple(L.shape)} float16 -> {args.out}\\latents.npy")
    print(f"latent mean={mean.tolist()}  std={std.tolist()}")
    print(f"VAE recon PSNR(256) ≈ {manifest['recon_psnr_mean']:.2f} dB")


if __name__ == "__main__":
    main()
