"""训练 T-Patch 卷积 AE（mo2 数据，8×8×10=640 维，64 token）。

超出 π 的唯一差别是**表征**：固定 8×8 网格 patch，而不是自适应函数基元。
损失：L1(全图) + 0.5·gradient（保清晰度）。产出 runs/tokenizer_patch_mo2/patch_ae.pt。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.models.patch_ae import PatchAE, PatchAEConfig, gradient_loss, psnr  # noqa: E402
from pi.utils.common import device, set_seed  # noqa: E402


def load_imgs(prep, prefix, split):
    imgs = np.load(os.path.join(prep, f"{prefix}_{split}_imgs.npy"))
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--prefix", type=str, default="mo2")
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\tokenizer_patch_mo2")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--latent_ch", type=int, default=10)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--grid_h", type=int, default=8)
    ap.add_argument("--grid_w", type=int, default=8)
    ap.add_argument("--res", type=int, default=64, help="输入图像分辨率（64/128/256）")
    ap.add_argument("--grad_w", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    os.makedirs(args.out, exist_ok=True)
    print(f"device = {dev}")

    xtr = load_imgs(args.prep, args.prefix, "train")
    xva = load_imgs(args.prep, args.prefix, "val")
    print(f"train {tuple(xtr.shape)} val {tuple(xva.shape)}")

    cfg = PatchAEConfig(image_size=args.res, latent_ch=args.latent_ch, width=args.width,
                        grid_h=args.grid_h, grid_w=args.grid_w)
    model = PatchAE(cfg).to(dev)
    nparam = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"PatchAE params = {nparam:.3f}M  latent_ch={args.latent_ch} n_tokens={model.n_tokens}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    N = xtr.shape[0]
    t0 = time.time()
    step = 0
    loss_acc = 0.0
    loss_n = 0
    while step < args.steps:
        perm = torch.randperm(N)
        for b0 in range(0, N - args.batch + 1, args.batch):
            if step >= args.steps:
                break
            xb = xtr[perm[b0:b0 + args.batch]].to(dev)
            rec = model(xb)
            loss = F.l1_loss(rec, xb) + args.grad_w * gradient_loss(rec, xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            step += 1
            loss_acc += float(loss.item()); loss_n += 1
            if step % 500 == 0 or step == 1:
                el = time.time() - t0
                print(f"step {step:6d}/{args.steps} loss {loss_acc/max(loss_n,1):.4f} "
                      f"{el:.0f}s ({step/el:.1f} it/s)")
                loss_acc = 0.0; loss_n = 0

    model.eval()
    with torch.no_grad():
        rec_va = model(xva.to(dev)).cpu()
    print(f"VAL recon PSNR = {psnr(rec_va, xva):.2f} dB  (π tokenizer 在 mo2 侧参考，见 docs/18)")

    # latent 归一化统计（token 空间，逐 channel）
    with torch.no_grad():
        Z = []
        for s in range(0, N, 128):
            Z.append(model.encode(xtr[s:s + 128].to(dev)).cpu())
        Z = torch.cat(Z, 0)                     # (N,64,10)
    mu = Z.mean(dim=(0, 1))                      # (10,)
    sd = Z.std(dim=(0, 1)).clamp_min(1e-4)       # (10,)
    print("latent mean", mu.numpy().round(3), "std", sd.numpy().round(3))

    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": step,
                "stats": (mu, sd), "val_psnr": psnr(rec_va, xva)}, os.path.join(args.out, "patch_ae.pt"))
    print("saved", os.path.join(args.out, "patch_ae.pt"))

    # recon 网格
    try:
        from PIL import Image
        rows = []
        for i in range(8):
            o = (xva[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            r = (rec_va[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            rows.append(np.concatenate([o, r], axis=1))
        Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(args.out, "recon_grid.png"))
        print("saved recon_grid.png")
    except Exception as e:
        print("grid 失败", e)


if __name__ == "__main__":
    main()
