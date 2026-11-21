"""多物体绑定任务：训练 T-Func tokenizer（6000 步，mode full，K=32）。

与 scripts/train_tokenizer.py 相同的架构/损失骨架（在 64×64 上已足够），差别：
  · 数据换成 MultiObjectDataset（data/prepared/mo_*.npy）
  · 词表换成 build_mo_vocab()
  · **物体加权 L1**（--obj_weight）：多物体场景背景是大面积均匀灰，标准 L1 会让
    tokenizer 坍塌到“输出均值”（per-image std≈0，K 扫描 PSNR 全等于均值基线）。
    这里对偏离背景的像素加权（weight = 1 + obj_weight·|x − bg_local|），是**数据侧的
    类别不平衡重加权**，不属于架构改动。
  · 末尾**硬门槛**：要求 per-image decode std(K32)>gate_min_std 且 PSNR(K32)−PSNR(K4)
    >gate_min_dpsnr；否则打印 FAIL 并写进 ckpt，说明表征仍坍塌，不应往下训 gen。

产出 runs/tokenizer_mo/tokenizer.pt（含 cfg/args/rd/gate/vocab）。

用法::

    & $py scripts\\train_tokenizer_mo.py --steps 6000 --batch 32 --lr 8e-4 --obj_weight 15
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
from pi.data.multiobject import (  # noqa: E402
    MultiObjectDataset, background_map, build_mo_vocab,
)
from pi.models.func_tokenizer import (  # noqa: E402
    FuncConfig, FuncTokenizer, gradient_loss, sample_patch_coords,
)
from pi.utils.common import EMA, device, save_ckpt, set_seed  # noqa: E402

PREP = r"D:\Pi\data\prepared"


def coords_grid_flat(n, device):
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, n, device=device),
        torch.linspace(-1, 1, n, device=device),
        indexing="ij",
    )
    return torch.stack([xs, ys], dim=-1).reshape(-1, 2)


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


def load_split(prep, prefix="mo"):
    tr_i = np.load(os.path.join(prep, f"{prefix}_train_imgs.npy"))
    tr_l = np.load(os.path.join(prep, f"{prefix}_train_labels.npy"))
    va_i = np.load(os.path.join(prep, f"{prefix}_val_imgs.npy"))
    va_l = np.load(os.path.join(prep, f"{prefix}_val_labels.npy"))
    return tr_i, tr_l, va_i, va_l


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--k_max", type=int, default=32)
    ap.add_argument("--k_min", type=int, default=4)
    ap.add_argument("--k_lo", type=int, default=20, help="嵌套 dropout 的 K 下限")
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--coord_bands", type=int, default=8, help="Fourier 坐标频带数")
    ap.add_argument("--max_freq", type=float, default=8.0, help="Fourier 坐标最高频率（归一化坐标）")
    ap.add_argument("--mode", type=str, default="full", choices=["full", "patch"])
    ap.add_argument("--ncoord", type=int, default=1024)
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--rate_lambda", type=float, default=0.002)
    ap.add_argument("--grad_lambda", type=float, default=1.0)
    ap.add_argument("--obj_weight", type=float, default=15.0,
                    help="物体加权强度：weight = 1 + obj_weight·|x−bg|，缓解大面积均匀背景"
                         "导致的'输出均值'坍塌（标准类别不平衡重加权，不改架构）")
    ap.add_argument("--gate_min_std", type=float, default=0.05,
                    help="硬门槛：val 每图解码 std 平均值下限")
    ap.add_argument("--gate_min_dpsnr", type=float, default=3.0,
                    help="硬门槛：PSNR(K32) − PSNR(K4) 下限（须随 K 明确提升）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--res", type=int, default=64, help="输入图像分辨率（64/128/256）")
    ap.add_argument("--prep", type=str, default=PREP)
    ap.add_argument("--prefix", type=str, default="mo", help="数据文件名前缀（mo / mo2）")
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\tokenizer_mo")
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    print(f"device = {dev}  seed = {args.seed}  mode = {args.mode}  obj_weight = {args.obj_weight}")

    tr_i, tr_l, va_i, va_l = load_split(args.prep, args.prefix)
    vocab = build_mo_vocab()
    ds = MultiObjectDataset(tr_i, tr_l, vocab, omit_prob=0.0, train=True, seed=args.seed)
    va = MultiObjectDataset(va_i, va_l, vocab, omit_prob=0.0, train=False, seed=args.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True,
                                     num_workers=0)
    val = torch.utils.data.DataLoader(va, batch_size=args.batch, shuffle=False, num_workers=0)
    print(f"train images = {len(ds)}  val images = {len(va)}")

    fcfg = FuncConfig(image_size=args.res, n_slots=args.k_max, width=args.width,
                      feat_dim=16, k_min=args.k_min,
                      coord_bands=args.coord_bands, max_freq=args.max_freq)
    model = FuncTokenizer(fcfg).to(dev)
    print(f"tokenizer params = {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01,
                            fused=(dev.type == "cuda"))
    ema = EMA(model, decay=0.999)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    step = 0
    t0 = time.time()
    hist = []
    bg_t = torch.from_numpy(background_map(args.res)).to(dev)          # (res,res,3) 共享背景
    while step < args.steps:
        for x, _, _, _ in dl:
            if step >= args.steps:
                break
            x = x.to(dev, non_blocking=True)
            b = x.shape[0]
            k = int(torch.randint(args.k_lo, args.k_max + 1, (1,)).item())

            if args.mode == "full":
                xy = coords_grid_flat(args.res, dev)[None].expand(b, -1, -1)
                target = x.permute(0, 2, 3, 1).reshape(b, -1, 3)
                patch_shape = (b, args.res, args.res, 3)
            else:
                n_patches = max(1, args.ncoord // (args.patch * args.patch))
                idx, xy_all = sample_patch_coords(args.res, n_patches, args.patch, dev)
                xy = xy_all[None].expand(b, -1, -1)
                target = x.reshape(b, -1, 3)[:, idx]
                patch_shape = (b, n_patches, args.patch, args.patch, 3)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                rgb, prim, _ = model(x, xy=xy, k=k)
                rgb_f = rgb.float().reshape(*patch_shape)
                tgt_f = target.float().reshape(*patch_shape)
                if args.mode == "full" and args.obj_weight > 0:
                    dev_map = (tgt_f - bg_t[None]).abs().max(-1, keepdim=True).values  # (b,H,W,1)
                    w = 1.0 + args.obj_weight * dev_map
                    l1 = (w * (rgb_f - tgt_f).abs()).mean() / w.mean()
                else:
                    l1 = F.l1_loss(rgb_f, tgt_f)
                loss = l1 + args.grad_lambda * gradient_loss(rgb_f, tgt_f)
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

    # ---- 硬门槛：per-image 解码 std + PSNR 必须随 K 提升（对**将要保存的 raw 权重**评估）----
    import math as _math
    model.eval()
    grid = coords_grid_flat(args.res, dev)
    std_acc, n_acc, psnr_k = 0.0, 0, {}
    with torch.no_grad():
        for k in (4, 32):
            tot_mse, tot = 0.0, 0
            for xv, _, _, _ in val:
                xv = xv.to(dev)
                rg, _, _ = model(xv, xy=grid[None].expand(xv.shape[0], -1, -1), k=k)
                rg = rg.reshape(-1, args.res, args.res, 3)
                tgtv = xv.permute(0, 2, 3, 1)
                if k == 32:
                    std_acc += rg.std(dim=(1, 2, 3)).sum().item()
                    n_acc += rg.shape[0]
                tot_mse += F.mse_loss(rg, tgtv, reduction="sum").item()
                tot += rg.numel()
            psnr_k[k] = 10 * _math.log10(1.0 / max(tot_mse / max(tot, 1), 1e-12))
    mean_std = std_acc / max(n_acc, 1)
    dpsnr = psnr_k[32] - psnr_k[4]
    gate_ok = (mean_std > args.gate_min_std) and (dpsnr > args.gate_min_dpsnr)
    print("\n== 硬门槛（tokenizer 是否真的重建物体，而非输出均值）==")
    print(f"  per-image decode std (K32) = {mean_std:.4f}  (门槛 > {args.gate_min_std})")
    print(f"  PSNR K4={psnr_k[4]:.2f}  K32={psnr_k[32]:.2f}  Δ(K32-K4)={dpsnr:.2f} dB  "
          f"(门槛 > {args.gate_min_dpsnr})")
    print(f"  => GATE {'PASS' if gate_ok else 'FAIL（tokenizer 仍坍塌，不要往下训 gen）'}")

    os.makedirs(args.out, exist_ok=True)
    save_ckpt(os.path.join(args.out, "tokenizer.pt"), model, step=step,
              extra={"cfg": fcfg.__dict__, "args": vars(args), "rd": res,
                     "vocab": vocab.itos,
                     "gate": {"mean_std": mean_std, "psnr_k4": psnr_k[4],
                              "psnr_k32": psnr_k[32], "dpsnr": dpsnr, "pass": bool(gate_ok)}})

    # 重建网格图（左=输入，右=重建）
    from PIL import Image
    model.eval()
    x, _, _, _ = next(iter(val))
    x = x.to(dev)
    g = coords_grid_flat(args.res, dev)
    with torch.no_grad():
        rgb, _, _ = model(x, xy=g[None].expand(x.shape[0], -1, -1), k=args.k_max)
    rgb = rgb.clamp(0, 1).reshape(-1, args.res, args.res, 3).cpu().numpy()
    rows = []
    for i in range(min(8, rgb.shape[0])):
        pair = np.concatenate([x[i].permute(1, 2, 0).cpu().numpy(), rgb[i]], axis=1)
        rows.append(pair)
    grid_img = (np.concatenate(rows, axis=0) * 255).astype(np.uint8)
    Image.fromarray(grid_img).save(os.path.join(args.out, "recon_grid.png"))
    print("saved", os.path.join(args.out, "recon_grid.png"))


if __name__ == "__main__":
    main()
