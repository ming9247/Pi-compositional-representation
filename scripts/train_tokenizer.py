"""训练 T-Func 函数基元 tokenizer（π 的离散化表示）。

要点
----
· 随机坐标子集上算 L1 + 梯度损失（保边缘），避免全图前向的显存开销
· 嵌套 dropout：每步随机 K ∈ [k_min, K_max]，只有前 K 个基元参与解码
  → 学到"粗→细"的槽位层级，推理时可按内容自适应截断
· 码率惩罚 λ_rate · E[K]，让模型倾向于用更少的基元
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import ShapesConfig, ShapesSubset
from pi.models.func_tokenizer import (
    FuncConfig, FuncTokenizer, gradient_loss, sample_patch_coords,
)
from pi.utils.common import EMA, device, save_ckpt, set_seed


def coords_grid(n, device):
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, n, device=device),
        torch.linspace(-1, 1, n, device=device),
        indexing="ij",
    )
    return torch.stack([xs, ys], dim=-1)  # (n,n,2)


def coords_grid_flat(n, device):
    """展平成 (n*n, 2)，便于与像素展平顺序对齐。"""
    return coords_grid(n, device).reshape(-1, 2)


@torch.no_grad()
def evaluate(model, loader, device, ks=(4, 8, 16, 24, 32)):
    model.eval()
    grid = coords_grid_flat(model.cfg.image_size, device)
    out = {}
    for k in ks:
        tot_mse = tot_n = 0.0
        for x, _, _, _ in loader:
            x = x.to(device)
            rgb, _, _ = model(x, xy=grid[None].expand(x.shape[0], -1, -1), k=k)
            rgb = rgb.reshape(-1, model.cfg.image_size, model.cfg.image_size, 3)
            mse = F.mse_loss(rgb, x.permute(0, 2, 3, 1))
            tot_mse += mse.item() * x.shape[0]
            tot_n += x.shape[0]
        mse = tot_mse / tot_n
        psnr = 10 * torch.log10(torch.tensor(1.0 / max(mse, 1e-12))).item()
        out[k] = (mse, psnr)
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool_seed", type=int, default=-1,
                    help="数据池代号（= ShapesConfig.seed）。默认与 --seed 相同。"
                         "做数据量归因时把 --seed 固定成初始化种子、只用 --pool_seed 换池子，"
                         "这样两臂的模型初始化/随机流完全一致，唯一差别是数据。")
    ap.add_argument("--preset", type=str, default="",
                    help="A 类留出实验：预置 h5 行号池的 .npy 路径（如 runs/heldout/"
                         "train_idx_38400_holdout.npy）。给定后跳过随机抽取，直接用该池训练。")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--k_max", type=int, default=32)
    ap.add_argument("--k_min", type=int, default=4)
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--ncoord", type=int, default=1024, help="patch 模式下每步采样的坐标数")
    ap.add_argument("--patch", type=int, default=8, help="patch 模式下随机 patch 的边长")
    ap.add_argument("--mode", type=str, default="full", choices=["full", "patch"],
                    help="full=整图坐标训练（推荐，64x64 无显存压力）；patch=随机连续块")
    ap.add_argument("--k_lo", type=int, default=16, help="嵌套 dropout 的 K 下限")
    ap.add_argument("--rate_lambda", type=float, default=0.002)
    ap.add_argument("--grad_lambda", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\tokenizer")
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    pool_seed = args.seed if args.pool_seed < 0 else args.pool_seed
    print(f"device = {dev}  init_seed = {args.seed}  pool_seed = {pool_seed}")

    cfg = ShapesConfig(subset_size=args.n, seed=pool_seed)
    if args.preset:
        import numpy as _np
        cfg.preset_indices = _np.load(args.preset)
        print(f"[preset] 使用预置数据池 {args.preset}（{len(cfg.preset_indices)} 行）")
    ds = ShapesSubset(cfg, train=True, split="train")
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True,
                                     num_workers=0, persistent_workers=False)
    val = torch.utils.data.DataLoader(ShapesSubset(cfg, train=False, split="val"), batch_size=args.batch,
                                      shuffle=False, num_workers=0)
    print(f"train images = {len(ds)}  val images = {len(val.dataset)}")

    fcfg = FuncConfig(image_size=cfg.image_size, n_slots=args.k_max,
                      width=args.width, feat_dim=16, k_min=args.k_min)
    model = FuncTokenizer(fcfg).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"tokenizer params = {n_par/1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=(dev.type == "cuda"))
    ema = EMA(model, decay=0.999)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    step = 0
    t0 = time.time()
    hist = []
    while step < args.steps:
        for x, _, _, _ in dl:
            if step >= args.steps:
                break
            x = x.to(dev, non_blocking=True)
            b = x.shape[0]
            k = int(torch.randint(args.k_lo, args.k_max + 1, (1,)).item())

            if args.mode == "full":
                # 整图坐标：64x64 = 4096 点，batch 32 时完全放得下
                xy = coords_grid_flat(cfg.image_size, dev)[None].expand(b, -1, -1)
                target = x.permute(0, 2, 3, 1).reshape(b, -1, 3)
                patch_shape = (b, cfg.image_size, cfg.image_size, 3)
            else:
                n_patches = max(1, args.ncoord // (args.patch * args.patch))
                idx, xy_all = sample_patch_coords(cfg.image_size, n_patches, args.patch, dev)
                xy = xy_all[None].expand(b, -1, -1)
                target = x.reshape(b, -1, 3)[:, idx]
                patch_shape = (b, n_patches, args.patch, args.patch, 3)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                rgb, prim, _ = model(x, xy=xy, k=k)
                rgb_f = rgb.float().reshape(*patch_shape)
                tgt_f = target.float().reshape(*patch_shape)
                loss = F.l1_loss(rgb_f, tgt_f)
                loss = loss + args.grad_lambda * gradient_loss(rgb_f, tgt_f)
                loss = loss + args.rate_lambda * (k / args.k_max)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            sched.step()
            step += 1

            if step % 100 == 0 or step == 1:
                el = time.time() - t0
                print(f"step {step:5d}/{args.steps}  k={k:2d}  loss {loss.item():.4f}  "
                      f"{el:.0f}s  ({step/el:.2f} it/s)")
                hist.append({"step": step, "loss": float(loss.item()), "k": k})

    ema.store(model); ema.copy_to(model)
    print("\n== 率失真（重建 PSNR vs 基元数）==  EMA 权重")
    res = evaluate(model, val, dev)
    for k, (mse, psnr) in res.items():
        print(f"  K={k:3d}  MSE {mse:.6f}  PSNR {psnr:6.2f} dB")
    ema.restore(model)

    os.makedirs(args.out, exist_ok=True)
    save_ckpt(os.path.join(args.out, "tokenizer.pt"), model, step=step,
              extra={"cfg": fcfg.__dict__, "args": vars(args), "rd": res})

    # 存一份重建网格图
    import numpy as np
    from PIL import Image
    model.eval()
    x, _, _, _ = next(iter(val))
    x = x.to(dev)
    g = coords_grid_flat(cfg.image_size, dev)
    with torch.no_grad():
        rgb, _, _ = model(x, xy=g[None].expand(x.shape[0], -1, -1), k=args.k_max)
    rgb = rgb.clamp(0, 1).reshape(-1, cfg.image_size, cfg.image_size, 3).cpu().numpy()
    rows = []
    for i in range(min(8, rgb.shape[0])):
        pair = np.concatenate([x[i].permute(1, 2, 0).cpu().numpy(), rgb[i]], axis=1)
        rows.append(pair)
    grid_img = (np.concatenate(rows, axis=0) * 255).astype(np.uint8)
    Image.fromarray(grid_img).save(os.path.join(args.out, "recon_grid.png"))
    print("saved", os.path.join(args.out, "recon_grid.png"))


if __name__ == "__main__":
    main()
