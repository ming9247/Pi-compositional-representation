"""从训练好的 π 检查点采样并用冻结 VAE 解码出图。

用法（ComfyUI python，需要 diffusers 解码）：
    $CP D:\\Pi\\scripts\\sample_pi_real.py --ckpt D:\\Pi\\runs\\real\\guofeng\\pi\\pi.pt ^
        --n 16 --steps 30 --out D:\\Pi\\runs\\real\\guofeng\\pi\\samples
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
from PIL import Image

sys.path.insert(0, r"D:\Pi")
from pi.models.arms_v2 import ArmConfig, build_arm
from pi.models.latent_patch import unpatchify
from pi.models.vae_io import load_sd_vae


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=r"D:\Pi\runs\real\guofeng\pi\pi.pt")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ArmConfig(**ck["cfg"])
    model = build_arm("pi", cfg).to(dev).eval()
    model.load_state_dict(ck["model"])
    man = ck["data_manifest"]
    cmean = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1)
    cstd = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1)
    size = man["size"]
    outdir = args.out or os.path.join(os.path.dirname(args.ckpt), "samples")
    os.makedirs(outdir, exist_ok=True)
    print(f"ckpt steps={ck.get('steps_done')}  n={args.n}  euler_steps={args.steps}")

    vae, sf = load_sd_vae(str(dev))
    n = args.n
    null_text = torch.zeros(n, 1, cfg.text_dim, device=dev)
    z = torch.randn(n, cfg.n_tokens, cfg.token_dim, device=dev)
    with torch.no_grad():
        for i in range(args.steps):
            t = torch.full((n,), i / args.steps, device=dev)
            v = model(z, t, null_text)
            z = z + v / args.steps
        lat = unpatchify(z)                       # (n,4,32,32) 标准化空间
        lat_scaled = lat * cstd.to(dev) + cmean.to(dev)
        imgs = vae.decode(lat_scaled / sf).sample.clamp(-1, 1)
    imgs = ((imgs + 1) / 2).clamp(0, 1).cpu()

    # 4 列网格
    import math
    cols = min(4, n)
    rows = math.ceil(n / cols)
    H, W = imgs.shape[2], imgs.shape[3]
    grid = Image.new("RGB", (cols * W, rows * H))
    for i in range(n):
        im = Image.fromarray((imgs[i].permute(1, 2, 0).numpy() * 255).astype("uint8"))
        grid.paste(im, ((i % cols) * W, (i // cols) * H))
        im.save(os.path.join(outdir, f"sample_{i:02d}.png"))
    gp = os.path.join(outdir, "grid.png")
    grid.save(gp)
    print("saved", gp, grid.size)


if __name__ == "__main__":
    main()
