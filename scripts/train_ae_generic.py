"""通用 AE 训练脚本：kind ∈ {patch, wide32, tvae, t1d}。

- patch/wide32/t1d：损失 L1(全图) + grad_w·gradient；
- tvae：额外 + beta·KL（SD-VAE 式），并用后验均值编码做 stats。
保存 ckpt（含 kind / cfg / stats / val_psnr）到 out/<kind>_ae.pt，并出 recon_grid.png。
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
from pi.models.ae_registry import build_ae  # noqa: E402
from pi.models.patch_ae import gradient_loss, psnr  # noqa: E402
from pi.utils.common import device, set_seed  # noqa: E402


def load_imgs(prep, prefix, split):
    imgs = np.load(os.path.join(prep, f"{prefix}_{split}_imgs.npy"))
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", type=str, default="wide32", choices=["patch", "wide32", "tvae", "t1d"])
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--prefix", type=str, default="mo2")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--latent_ch", type=int, default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--grid_h", type=int, default=None)
    ap.add_argument("--grid_w", type=int, default=None)
    ap.add_argument("--grad_w", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1e-3, help="KL 权重（仅 tvae）")
    ap.add_argument("--res", type=int, default=64, help="输入图像分辨率（64/128/256）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    os.makedirs(args.out, exist_ok=True)
    print(f"device={dev} kind={args.kind}")

    xtr = load_imgs(args.prep, args.prefix, "train")
    xva = load_imgs(args.prep, args.prefix, "val")
    print(f"train {tuple(xtr.shape)} val {tuple(xva.shape)}")

    # 默认配置
    defaults = {
        "patch": dict(latent_ch=10, width=64, grid_h=8, grid_w=8),
        "wide32": dict(latent_ch=20, width=96, grid_h=4, grid_w=8),
        "tvae": dict(latent_ch=10, width=64, grid_h=8, grid_w=8),
        "t1d": dict(latent_ch=10, width=64, grid_h=8, grid_w=8),
    }[args.kind]
    cfgd = {"image_size": args.res, "in_ch": 3,
            "latent_ch": args.latent_ch or defaults["latent_ch"],
            "width": args.width or defaults["width"],
            "grid_h": args.grid_h or defaults["grid_h"],
            "grid_w": args.grid_w or defaults["grid_w"]}
    model = build_ae(args.kind, cfgd).to(dev)
    nparam = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{args.kind} params = {nparam:.3f}M  n_tokens={model.n_tokens}"
          f"  latent_ch={cfgd['latent_ch']}  cfg={cfgd}")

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
            if args.kind == "tvae":
                rec, mu_t, lv_t = model(xb)
                kl = 0.5 * (lv_t.exp() + mu_t * mu_t - 1.0 - lv_t).flatten(1).sum(1).mean()
                loss = F.l1_loss(rec, xb) + args.grad_w * gradient_loss(rec, xb) + args.beta * kl
            else:
                rec = model(xb)
                loss = F.l1_loss(rec, xb) + args.grad_w * gradient_loss(rec, xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            loss_acc += float(loss.item())
            loss_n += 1
            if step % 500 == 0 or step == 1:
                el = time.time() - t0
                extra = ""
                if args.kind == "tvae":
                    extra = f" kl={float(kl.item()):.1f}"
                print(f"step {step:6d}/{args.steps} loss {loss_acc/max(loss_n,1):.4f}{extra} "
                      f"{el:.0f}s ({step/el:.1f} it/s)", flush=True)
                loss_acc = 0.0
                loss_n = 0

    model.eval()
    with torch.no_grad():
        rec_va = model.decode(model.encode(xva.to(dev))).cpu()
    vpsnr = psnr(rec_va, xva)
    print(f"VAL recon PSNR = {vpsnr:.2f} dB")

    # 逐维 stats（用确定性 encode = mu）
    with torch.no_grad():
        Z = []
        for s in range(0, N, 128):
            Z.append(model.encode(xtr[s:s + 128].to(dev)).cpu())
        Z = torch.cat(Z, 0)
    mu = Z.mean(dim=(0, 1))
    sd = Z.std(dim=(0, 1)).clamp_min(1e-4)
    print("latent mean", mu.numpy().round(3), "std", sd.numpy().round(3))

    torch.save({"model": model.state_dict(), "cfg": cfgd, "step": step,
                "stats": (mu, sd), "val_psnr": vpsnr, "kind": args.kind},
               os.path.join(args.out, f"{args.kind}_ae.pt"))
    print("saved", os.path.join(args.out, f"{args.kind}_ae.pt"))

    try:
        from PIL import Image
        rows = []
        for i in range(min(8, len(xva))):
            o = (xva[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            r = (rec_va[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            rows.append(np.concatenate([o, r], axis=1))
        Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(args.out, "recon_grid.png"))
        print("saved recon_grid.png")
    except Exception as e:
        print("grid 失败", e)


if __name__ == "__main__":
    main()
