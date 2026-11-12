"""训练 T-1D（TiTok 式）1D tokenizer（mo2 数据，64 token × latent_ch 维 = 640 潜维）。

接口与损失口径对齐 T-Patch 基线（scripts/train_patch_ae.py）：
  损失 = L1(全图) + grad_w · gradient_loss（保清晰度，grad_w 默认 0.5）。
产出 out/t1d_ae.pt：
  {"model":state_dict, "cfg":cfg.__dict__, "step":step, "stats":(mu,sd),
   "val_psnr":..., "kind":"t1d"}
其中 stats=(mu,sd) 为**训练集 encode 得到的 (N,64,latent_ch)** 在 (0,1) 维上的逐维均值/标准差
（各 latent_ch 维一个值），供生成器离线标准化。同时保存 recon_grid.png。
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
from pi.models.patch_ae import gradient_loss, psnr  # noqa: E402
from pi.models.t1d import T1DAE, T1DConfig  # noqa: E402
from pi.utils.common import device, set_seed  # noqa: E402


def load_imgs(prep, prefix, split):
    imgs = np.load(os.path.join(prep, f"{prefix}_{split}_imgs.npy"))
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--prefix", type=str, default="mo2")
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\tokenizer_t1d_mo2")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--latent_ch", type=int, default=10)
    ap.add_argument("--grid_h", type=int, default=8)
    ap.add_argument("--grid_w", type=int, default=8)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--grad_w", type=float, default=0.5)
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    os.makedirs(args.out, exist_ok=True)
    print(f"device = {dev}")

    xtr = load_imgs(args.prep, args.prefix, "train")
    xva = load_imgs(args.prep, args.prefix, "val")
    print(f"train {tuple(xtr.shape)} val {tuple(xva.shape)}")

    cfg = T1DConfig(grid_h=args.grid_h, grid_w=args.grid_w, latent_ch=args.latent_ch,
                    width=args.width)
    model = T1DAE(cfg).to(dev)
    nparam = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"T1DAE params = {nparam:.3f}M  latent_ch={args.latent_ch} n_tokens={model.n_tokens}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1))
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
    val_psnr = psnr(rec_va, xva)
    print(f"VAL recon PSNR = {val_psnr:.2f} dB")

    # latent 归一化统计（token 空间，逐 channel 10 个）——供生成器离线标准化
    with torch.no_grad():
        Z = []
        for s in range(0, N, 128):
            Z.append(model.encode(xtr[s:s + 128].to(dev)).cpu())
        Z = torch.cat(Z, 0)                       # (N, n_tokens, latent_ch)
    mu = Z.mean(dim=(0, 1))                        # (latent_ch,)
    sd = Z.std(dim=(0, 1)).clamp_min(1e-4)         # (latent_ch,)
    print("latent mean", mu.numpy().round(3), "std", sd.numpy().round(3))

    ckpt_path = os.path.join(args.out, "t1d_ae.pt")
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": step,
                "stats": (mu, sd), "val_psnr": val_psnr, "kind": "t1d"}, ckpt_path)
    print("saved", ckpt_path)

    # recon 网格
    try:
        from PIL import Image
        rows = []
        for i in range(min(8, xva.shape[0])):
            o = (xva[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            r = (rec_va[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            rows.append(np.concatenate([o, r], axis=1))
        Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(args.out, "recon_grid.png"))
        print("saved recon_grid.png")
    except Exception as e:
        print("grid 失败", e)


if __name__ == "__main__":
    main()
