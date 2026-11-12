"""为 docs/29 C1/C2 训练 π 的 T-Func tokenizer（按任务重训，结构与 train_tokenizer_mo 一致）。

差异仅数据来源：C1/C2 的 prepared 图像（{prefix}_train_imgs.npy），无需文本/标签。
保留物体加权 L1（背景大灰面 → 防止 tokenizer 坍塌到输出均值）与硬门槛（std / ΔPSNR）。

用法::
    & $py scripts\\train_tokenizer_v4.py --prefix c1 --out runs/tokenizer_c1
    & $py scripts\\train_tokenizer_v4.py --prefix c2 --out runs/tokenizer_c2
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import background_map  # noqa: E402
from pi.models.func_tokenizer import (  # noqa: E402
    FuncConfig, FuncTokenizer, gradient_loss, sample_patch_coords,
)
from pi.utils.common import EMA, device, save_ckpt, set_seed  # noqa: E402


class ImgDS(torch.utils.data.Dataset):
    def __init__(self, imgs):
        self.imgs = np.asarray(imgs, dtype=np.uint8)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        x = torch.from_numpy(self.imgs[i]).permute(2, 0, 1).float() / 255.0
        return x, torch.zeros(1, dtype=torch.long), torch.ones(1, dtype=torch.bool), \
            torch.zeros(1, dtype=torch.long)


def coords_grid_flat(n, device):
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, n, device=device),
                            torch.linspace(-1, 1, n, device=device), indexing="ij")
    return torch.stack([xs, ys], dim=-1).reshape(-1, 2)


@torch.no_grad()
def evaluate(model, loader, device, ks=(4, 8, 16, 24, 32)):
    model.eval()
    grid = coords_grid_flat(model.cfg.image_size, device)
    out = {}
    for k in ks:
        tot_mse = tot_n = 0.0
        for x, *_ in loader:
            x = x.to(device)
            rgb, _, _ = model(x, xy=grid[None].expand(x.shape[0], -1, -1), k=k)
            rgb = rgb.reshape(-1, model.cfg.image_size, model.cfg.image_size, 3)
            mse = F.mse_loss(rgb, x.permute(0, 2, 3, 1))
            tot_mse += mse.item() * x.shape[0]
            tot_n += x.shape[0]
        mse = tot_mse / tot_n
        out[k] = (mse, 10 * math.log10(1.0 / max(mse, 1e-12)))
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--k_max", type=int, default=32)
    ap.add_argument("--k_min", type=int, default=4)
    ap.add_argument("--k_lo", type=int, default=20)
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--rate_lambda", type=float, default=0.002)
    ap.add_argument("--grad_lambda", type=float, default=1.0)
    ap.add_argument("--obj_weight", type=float, default=15.0)
    ap.add_argument("--gate_min_std", type=float, default=0.05)
    ap.add_argument("--gate_min_dpsnr", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--prefix", type=str, default="c1")
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\tokenizer_c1")
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    print(f"device={dev} seed={args.seed} prefix={args.prefix} obj_weight={args.obj_weight}")

    tr_i = np.load(os.path.join(args.prep, f"{args.prefix}_train_imgs.npy"))
    va_i = np.load(os.path.join(args.prep, f"{args.prefix}_val_imgs.npy"))
    ds = ImgDS(tr_i); va = ImgDS(va_i)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True)
    val = torch.utils.data.DataLoader(va, batch_size=args.batch, shuffle=False)
    print(f"train images={len(ds)} val images={len(va)}")

    fcfg = FuncConfig(image_size=64, n_slots=args.k_max, width=args.width,
                      feat_dim=16, k_min=args.k_min)
    model = FuncTokenizer(fcfg).to(dev)
    print(f"tokenizer params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01,
                            fused=(dev.type == "cuda"))
    ema = EMA(model, decay=0.999)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    step = 0; t0 = time.time()
    bg_t = torch.from_numpy(background_map(64)).to(dev)
    while step < args.steps:
        for x, *_ in dl:
            if step >= args.steps:
                break
            x = x.to(dev, non_blocking=True)
            b = x.shape[0]
            k = int(torch.randint(args.k_lo, args.k_max + 1, (1,)).item())
            xy = coords_grid_flat(64, dev)[None].expand(b, -1, -1)
            target = x.permute(0, 2, 3, 1).reshape(b, -1, 3)
            patch_shape = (b, 64, 64, 3)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                rgb, prim, _ = model(x, xy=xy, k=k)
                rgb_f = rgb.float().reshape(*patch_shape)
                tgt_f = target.float().reshape(*patch_shape)
                if args.obj_weight > 0:
                    dev_map = (tgt_f - bg_t[None]).abs().max(-1, keepdim=True).values
                    w = 1.0 + args.obj_weight * dev_map
                    l1 = (w * (rgb_f - tgt_f).abs()).mean() / w.mean()
                else:
                    l1 = F.l1_loss(rgb_f, tgt_f)
                loss = l1 + args.grad_lambda * gradient_loss(rgb_f, tgt_f) \
                    + args.rate_lambda * (k / args.k_max)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            ema.update(model); sched.step()
            step += 1
            if step % 200 == 0 or step == 1:
                el = time.time() - t0
                print(f"step {step:5d}/{args.steps} k={k:2d} loss {loss.item():.4f} "
                      f"{el:.0f}s ({step/el:.2f} it/s)", flush=True)

    ema.store(model); ema.copy_to(model)
    res = evaluate(model, val, dev)
    print("== rate-distortion (EMA)")
    for k, (m, p) in res.items():
        print(f"  K={k:3d} MSE {m:.6f} PSNR {p:6.2f}")
    ema.restore(model)

    # 硬门槛（对将要保存的 raw 权重）
    model.eval()
    grid = coords_grid_flat(64, dev)
    std_acc, n_acc, psnr_k = 0.0, 0, {}
    with torch.no_grad():
        for k in (4, 32):
            tot_mse, tot = 0.0, 0
            for xv, *_ in val:
                xv = xv.to(dev)
                rg, _, _ = model(xv, xy=grid[None].expand(xv.shape[0], -1, -1), k=k)
                rg = rg.reshape(-1, 64, 64, 3)
                tgtv = xv.permute(0, 2, 3, 1)
                if k == 32:
                    std_acc += rg.std(dim=(1, 2, 3)).sum().item(); n_acc += rg.shape[0]
                tot_mse += F.mse_loss(rg, tgtv, reduction="sum").item(); tot += rg.numel()
            psnr_k[k] = 10 * math.log10(1.0 / max(tot_mse / max(tot, 1), 1e-12))
    mean_std = std_acc / max(n_acc, 1)
    dpsnr = psnr_k[32] - psnr_k[4]
    gate_ok = (mean_std > args.gate_min_std) and (dpsnr > args.gate_min_dpsnr)
    print(f"gate: std(K32)={mean_std:.4f} (> {args.gate_min_std})  "
          f"PSNR K4={psnr_k[4]:.2f} K32={psnr_k[32]:.2f} Δ={dpsnr:.2f} (> {args.gate_min_dpsnr})  "
          f"=> {'PASS' if gate_ok else 'FAIL'}")

    os.makedirs(args.out, exist_ok=True)
    save_ckpt(os.path.join(args.out, "tokenizer.pt"), model, step=step,
              extra={"cfg": fcfg.__dict__, "args": vars(args), "rd": res,
                     "gate": {"mean_std": mean_std, "psnr_k4": psnr_k[4],
                              "psnr_k32": psnr_k[32], "dpsnr": dpsnr, "pass": bool(gate_ok)}})
    print("saved", os.path.join(args.out, "tokenizer.pt"))

    from PIL import Image
    x, *_ = next(iter(val)); x = x.to(dev)
    with torch.no_grad():
        rgb, _, _ = model(x, xy=grid[None].expand(x.shape[0], -1, -1), k=args.k_max)
    rgb = rgb.clamp(0, 1).reshape(-1, 64, 64, 3).cpu().numpy()
    rows = [np.concatenate([x[i].permute(1, 2, 0).cpu().numpy(), rgb[i]], axis=1)
            for i in range(min(8, rgb.shape[0]))]
    Image.fromarray((np.concatenate(rows, 0) * 255).astype(np.uint8)).save(
        os.path.join(args.out, "recon_grid.png"))
    print("saved recon_grid.png")


if __name__ == "__main__":
    main()
