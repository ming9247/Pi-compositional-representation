"""Quick overfit sanity check for C2 / patch AE on 8 fixed 256² images."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.models.gaussian_tokenizer import GaussTokenConfig, GaussTokenizer, gradient_loss as gl_c2  # noqa: E402
from pi.models.patch_ae_256 import PatchAE256, PatchAE256Config, gradient_loss as gl_pa  # noqa: E402


def get_batch(arr, idx):
    x = np.ascontiguousarray(arr[idx])
    return torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255.0).cuda()


@torch.no_grad()
def psnr(model, x):
    model.eval()
    rec = model(x).float().clamp(0, 1)
    mse = ((rec - x) ** 2).mean(dim=(1, 2, 3))
    p = (-10 * torch.log10(mse.clamp_min(1e-12))).mean().item()
    model.train()
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", choices=["c2", "patchae"], required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dec-width", type=int, default=128)
    ap.add_argument("--dec-blocks", type=int, default=3)
    ap.add_argument("--splat-grid", type=int, default=64)
    ap.add_argument("--enc-width", type=int, default=64)
    args = ap.parse_args()

    arr = np.load(r"D:\Pi\runs\c2_go_no_go\images_256.npy", mmap_mode="r")
    idx = [1, 7, 8, 18, 26, 55, 63, 67]
    x = get_batch(arr, idx)
    if args.type == "c2":
        cfg = GaussTokenConfig(dec_width=args.dec_width, dec_blocks=args.dec_blocks,
                               splat_grid=args.splat_grid, enc_width=args.enc_width)
        model = GaussTokenizer(cfg).cuda()
        gl = gl_c2
    else:
        cfg = PatchAE256Config(latent_ch=64, width=48)
        model = PatchAE256(cfg).cuda()
        gl = gl_pa
    n = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"type={args.type} params={n:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    for step in range(1, args.steps + 1):
        rec = model(x)
        loss = F.l1_loss(rec, x) + 0.5 * gl(rec, x) + 0.5 * F.mse_loss(rec, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == 1:
            print(f"step {step} loss {loss.item():.4f} psnr {psnr(model, x):.2f}", flush=True)
    print("final psnr", psnr(model, x), flush=True)


if __name__ == "__main__":
    main()
