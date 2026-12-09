"""A1/A2/A3 因子化 tokenizer 训练脚本（docs/65 §5.2 T2）。

用法::

    & $py scripts\\train_tokenizer_factorized.py --kind a1 --out runs\\factorization\\tokenizers
    & $py scripts\\train_tokenizer_factorized.py --kind a2 --out runs\\factorization\\tokenizers
    & $py scripts\\train_tokenizer_factorized.py --kind a3 --shape_input mask --out runs\\factorization\\tokenizers

数据：`data/prepared/{prefix}_train_imgs.npy` / `{prefix}_val_imgs.npy`（uint8 NHWC）；
tokenizer 训练只用图像，不读文本/label。

损失：
  · A1：物体加权 L1 + gradient_loss + rate_lambda（与 A0 train_tokenizer_mo 相同）
  · A2：BCE(mask)+Dice(mask)+color L1(仅前景)+全图 L1+gradient
  · A3：shape BCE+Dice + color L1(仅前景)+全图 L1+gradient+β·KL（β=1e-6，shape VAE）
全部 gradient clip 1.0。

评估：训练结束用 EMA(0.999) 权重在 val 上算 PSNR（A2/A3 用合成图），A2/A3 额外打印
mask IoU；保存 `<out>/<kind>_ae.pt`（含 model/cfg/step/stats/val_psnr/kind/shape_input/gate）
与 `recon_grid.png`（8 行，左原图右重建）。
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
from pi.models.factorized_tokenizer import (  # noqa: E402
    TOTAL_LATENT,
    FuncTokenizerStrongDecoder,
    HybridConfig,
    HybridFactorizedTokenizer,
    PiFactorCBConfig,
    PiFactorizedTokenizer,
    PiFactorizedTokenizerCB,
    StrongFuncConfig,
    coords_grid,
    foreground_mask,
)
from pi.models.func_tokenizer import FuncConfig, gradient_loss  # noqa: E402
from pi.utils.common import EMA, device, set_seed  # noqa: E402

PREP = r"D:\Pi\data\prepared"


def _bool(s):
    if isinstance(s, bool):
        return s
    return str(s).strip().lower() in ("1", "true", "yes", "y", "on")


# --------------------------------------------------------------------------
# 数据 / 指标
# --------------------------------------------------------------------------
def load_imgs(prep: str, prefix: str, split: str) -> torch.Tensor:
    path = os.path.join(prep, f"{prefix}_{split}_imgs.npy")
    imgs = np.load(path)
    if imgs.ndim != 4 or imgs.shape[-1] != 3:
        raise ValueError(f"{path} 期望 uint8 NHWC，得到 {imgs.shape}")
    return torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0


def dice_loss(prob: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    p = prob.flatten(1)
    t = target.flatten(1)
    inter = (p * t).sum(1)
    denom = p.sum(1) + t.sum(1)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def iou_per_image(prob: torch.Tensor, target: torch.Tensor, thr: float = 0.5) -> torch.Tensor:
    p = (prob > thr).flatten(1)
    t = (target > 0.5).flatten(1)
    inter = (p & t).sum(1).float()
    union = (p | t).sum(1).float()
    return inter / union.clamp_min(1.0)


def mask_iou(prob: torch.Tensor, target: torch.Tensor, reduction: str = "mean"):
    v = iou_per_image(prob, target)
    if reduction == "sum":
        return v.sum()
    return v.mean()


# --------------------------------------------------------------------------
# 模型构建
# --------------------------------------------------------------------------
def build_model(args):
    if args.kind == "a1":
        cfg = StrongFuncConfig(
            image_size=args.res, n_slots=32, width=args.width, depth=4, feat_dim=16,
            coord_bands=args.coord_bands, max_freq=args.max_freq, k_min=4,
            dec_width=args.dec_width, dec_layers=5, refiner_ch=32,
        )
        model = FuncTokenizerStrongDecoder(cfg)
        return model, dict(cfg.__dict__)
    if args.kind == "a2":
        cfg = FuncConfig(
            image_size=args.res, n_slots=32, width=args.width, depth=4, feat_dim=16,
            coord_bands=args.coord_bands, max_freq=args.max_freq, k_min=4,
        )
        model = PiFactorizedTokenizer(cfg)
        return model, dict(cfg.__dict__)
    if args.kind == "a2cb":
        # shape encoder 用 mask(+edge) 做 color-blind 输入；color encoder 吃 RGB。
        # 两支共享 anchors/attn_bias 空间先验，保证 slot k 对应同一区域。
        cfg = PiFactorCBConfig(
            image_size=args.res, n_slots=int(args.n_slots), width=args.width, depth=4, feat_dim=8,
            coord_bands=args.coord_bands, max_freq=args.max_freq, k_min=4,
            shape_in_ch=int(args.shape_in_ch), color_in_ch=3,
            mask_thr=args.mask_thr, use_edge=bool(args.use_edge),
            shape_source=args.shape_source,
        )
        model = PiFactorizedTokenizerCB(cfg)
        return model, dict(cfg.__dict__)
    if args.kind == "a3":
        shape_in_ch = 2 if (args.shape_input == "mask" and args.mask_edge) else 1
        color_in_ch = 4 if args.shape_input == "mask" else 3
        cfg = HybridConfig(
            image_size=args.res, in_ch=3, shape_input=args.shape_input,
            shape_in_ch=shape_in_ch, color_in_ch=color_in_ch,
            shape_dim=512, shape_grid=8, shape_ch=8,
            color_dim=128, color_gh=4, color_gw=4, color_ch=8,
            shape_width=args.a3_shape_width, color_width=args.a3_color_width,
            mask_thr=args.mask_thr,
        )
        model = HybridFactorizedTokenizer(cfg)
        return model, dict(cfg.__dict__)
    raise ValueError(f"未知 kind: {args.kind}")


# --------------------------------------------------------------------------
# 训练中的一个 batch 的前向 + loss
# --------------------------------------------------------------------------
def batch_loss(model, xb, args, bg_t, grid, dev):
    """返回 (loss, log_info)。log_info 里放 mask IoU 等诊断量。"""
    b = xb.shape[0]
    info = {}
    if args.kind == "a1":
        k = int(torch.randint(args.k_lo, args.k_max + 1, (1,)).item())
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            rgb, _prim, _attn = model(xb, xy=grid[None].expand(b, -1, -1), k=k)
            rec = rgb.float().reshape(b, args.res, args.res, 3).permute(0, 3, 1, 2)
        dev_map = (xb - bg_t).abs().max(dim=1, keepdim=True).values
        w = 1.0 + args.obj_weight * dev_map
        l1 = ((rec - xb).abs() * w).mean() / w.mean()
        loss = (l1
                + args.grad_lambda * gradient_loss(rec.permute(0, 2, 3, 1),
                                                   xb.permute(0, 2, 3, 1))
                + args.rate_lambda * (k / args.k_max))
        info["k"] = k
        info["l1"] = float(l1.item())
        return loss, info

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        rec, aux = model(xb)
    rec = rec.float()
    aux = {key: (val.float() if torch.is_tensor(val) else val) for key, val in aux.items()}
    tgt_mask = foreground_mask(xb, bg_t, thr=args.mask_thr)

    s = aux["s"].clamp(1e-4, 1.0 - 1e-4)
    bce = F.binary_cross_entropy(s, tgt_mask)
    dice = dice_loss(s, tgt_mask)
    color_l1 = ((aux["c"] - xb).abs() * tgt_mask).sum() / (tgt_mask.sum() * 3.0 + 1e-8)
    full_l1 = F.l1_loss(rec, xb)
    grad = gradient_loss(rec.permute(0, 2, 3, 1), xb.permute(0, 2, 3, 1))
    loss = bce + dice + color_l1 + full_l1 + args.grad_lambda * grad
    info["mask_iou"] = float(mask_iou(s, tgt_mask).item())
    info["bce"] = float(bce.item())
    info["dice"] = float(dice.item())
    info["color_l1"] = float(color_l1.item())

    if args.kind == "a3":
        mu = aux["shape_mu"]
        lv = aux["shape_logvar"]
        kl = 0.5 * (lv.exp() + mu * mu - 1.0 - lv).sum(1).mean()
        loss = loss + args.beta * kl
        info["kl"] = float(kl.item())
    return loss, info


# --------------------------------------------------------------------------
# 评估（EMA 权重）
# --------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, imgs, args, dev, bg_t):
    model.eval()
    n = len(imgs)
    batch = max(1, args.batch // 2)
    tot_mse, tot_num = 0.0, 0
    std_sum, std_n = 0.0, 0
    iou_sum, iou_n = 0.0, 0
    for s in range(0, n, batch):
        xb = imgs[s:s + batch].to(dev)
        rec = model.decode(model.encode(xb)).clamp(0, 1)
        tot_mse += F.mse_loss(rec, xb, reduction="sum").item()
        tot_num += rec.numel()
        std_sum += rec.std(dim=(1, 2, 3)).sum().item()
        std_n += rec.shape[0]
        if args.kind in ("a2", "a2cb", "a3"):
            m = model.predict_mask(xb)
            iou_sum += float(mask_iou(m, foreground_mask(xb, bg_t, thr=args.mask_thr),
                                      reduction="sum").item())
            iou_n += rec.shape[0]
    mse = tot_mse / max(tot_num, 1)
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
    return {
        "psnr": float(psnr),
        "mean_std": float(std_sum / max(std_n, 1)),
        "mask_iou": float(iou_sum / max(iou_n, 1)) if iou_n else None,
    }


@torch.no_grad()
def compute_stats(model, imgs, dev, batch: int = 64):
    Z = []
    for s in range(0, len(imgs), batch):
        Z.append(model.encode(imgs[s:s + batch].to(dev)).float().cpu())
    Z = torch.cat(Z, 0)                       # (N,T,C)
    mu = Z.mean(dim=(0, 1))
    sd = Z.std(dim=(0, 1)).clamp_min(1e-4)
    return mu, sd


@torch.no_grad()
def save_recon_grid(model, imgs, path, dev, n: int = 8):
    from PIL import Image
    n = min(n, len(imgs))
    xb = imgs[:n].to(dev)
    rec = model.decode(model.encode(xb)).clamp(0, 1).cpu()
    rows = []
    for i in range(n):
        o = (imgs[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        r = (rec[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        rows.append(np.concatenate([o, r], axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", type=str, required=True,
                    choices=["a1", "a2", "a2cb", "a3"])
    ap.add_argument("--shape_input", type=str, default="raw",
                    choices=["raw", "norm", "mask"],
                    help="A3 的 shape 分支输入（a1/a2 忽略；a2cb 固定用 mask）")
    ap.add_argument("--mask_edge", action="store_true",
                    help="A3 且 shape_input=mask 时，叠加 edge 成 2 通道输入")
    ap.add_argument("--shape_in_ch", type=int, default=None, choices=[1, 2],
                    help="A2-CB shape encoder 输入通道：2=mask+edge（默认），1=mask。"
                         "若显式给定，会相应设定 use_edge")
    ap.add_argument("--use_edge", type=_bool, default=True,
                    help="A2-CB 是否在 mask 上叠加 edge（默认 True，即 shape_in_ch=2）")
    ap.add_argument("--shape_source", type=str, default="mask",
                    choices=["mask", "lum", "lumnorm", "leaky"],
                    help="A2-CB shape 分支输入来源消融：mask(oracle)/lum/lumnorm/leaky")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=16, help="A3 也可 16")
    ap.add_argument("--lr", type=float, default=None,
                    help="默认 a1/a2=8e-4，a3=1e-3")
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\factorization\tokenizers")
    ap.add_argument("--prefix", type=str, default="mo2_128")
    ap.add_argument("--prep", type=str, default=PREP)
    ap.add_argument("--seed", type=int, default=0)
    # 容量 / 损失超参（一般不用改）
    ap.add_argument("--width", type=int, default=192, help="A1/A2 encoder 宽度")
    ap.add_argument("--dec_width", type=int, default=384, help="A1 decoder 宽度")
    ap.add_argument("--n_slots", type=int, default=32, help="A2-CB 槽位数（32/48/64）")
    ap.add_argument("--coord_bands", type=int, default=12,
                    help="A1/A2 Fourier 坐标频带数（A0 128² 正式配置=12）")
    ap.add_argument("--max_freq", type=float, default=16.0,
                    help="A1/A2 Fourier 最高频率（A0 128² 正式配置=16）")
    ap.add_argument("--a3_shape_width", type=int, default=32)
    ap.add_argument("--a3_color_width", type=int, default=32)
    ap.add_argument("--obj_weight", type=float, default=15.0, help="A1 物体加权强度")
    ap.add_argument("--grad_lambda", type=float, default=1.0)
    ap.add_argument("--rate_lambda", type=float, default=0.002, help="A1 rate 项")
    ap.add_argument("--beta", type=float, default=1e-6, help="A3 shape KL 权重")
    ap.add_argument("--mask_thr", type=float, default=0.06,
                    help="由 |x-bg| 推导前景 mask 的阈值")
    ap.add_argument("--k_max", type=int, default=32)
    ap.add_argument("--k_lo", type=int, default=20, help="A1 嵌套 dropout 的 K 下限")
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--train_limit", type=int, default=0, help="仅调试用：限制训练图数")
    ap.add_argument("--val_limit", type=int, default=0, help="仅调试用：限制验证图数")
    args = ap.parse_args()

    # A2-CB: --shape_in_ch 显式给定时以其为准；否则由 --use_edge 决定。
    # 默认值：use_edge=True -> shape_in_ch=2（mask+edge）。
    if args.shape_in_ch is not None:
        args.use_edge = (args.shape_in_ch == 2)
    if args.kind == "a2cb":
        args.shape_in_ch = 2 if bool(args.use_edge) else 1

    if args.lr is None:
        args.lr = 1e-3 if args.kind == "a3" else 8e-4

    set_seed(args.seed)
    dev = device()
    os.makedirs(args.out, exist_ok=True)
    shape_input_disp = ("mask+edge" if (args.kind == "a2cb" and args.use_edge)
                        else ("mask" if args.kind == "a2cb" else args.shape_input))
    print(f"device={dev}  kind={args.kind}  shape_input={shape_input_disp}  "
          f"res={args.res}  steps={args.steps}  batch={args.batch}  lr={args.lr:g}")

    xtr = load_imgs(args.prep, args.prefix, "train")
    xva = load_imgs(args.prep, args.prefix, "val")
    if args.train_limit:
        xtr = xtr[:args.train_limit]
    if args.val_limit:
        xva = xva[:args.val_limit]
    print(f"train {tuple(xtr.shape)}  val {tuple(xva.shape)}")

    model, cfgd = build_model(args)
    model = model.to(dev)
    nparam = sum(p.numel() for p in model.parameters()) / 1e6
    total_latent = int(model.n_tokens * model.latent_ch)
    if args.kind == "a2cb":
        assert total_latent in (640, 960, 1280), f"A2-CB 总 latent 应为 640/960/1280，得到 {total_latent}"
    else:
        assert total_latent == TOTAL_LATENT, f"总 latent 必须=640，得到 {total_latent}"
        if hasattr(model, "total_latent"):
            assert int(model.total_latent) == TOTAL_LATENT
    print(f"{args.kind} params = {nparam:.3f}M  n_tokens={model.n_tokens}  "
          f"latent_ch={model.latent_ch}  total_latent={total_latent}")
    print(f"cfg = {cfgd}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01,
                            fused=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1))
    ema = EMA(model, decay=0.999)

    bg_t = torch.from_numpy(background_map(args.res)).permute(2, 0, 1)[None].to(dev)
    grid = coords_grid(args.res, dev) if args.kind == "a1" else None

    n_train = len(xtr)
    step = 0
    t0 = time.time()
    loss_acc, loss_n = 0.0, 0
    info_acc: dict[str, float] = {}
    loss_finite = True
    model.train()
    while step < args.steps:
        perm = torch.randperm(n_train)
        for b0 in range(0, n_train - args.batch + 1, args.batch):
            if step >= args.steps:
                break
            xb = xtr[perm[b0:b0 + args.batch]].to(dev, non_blocking=True)
            loss, info = batch_loss(model, xb, args, bg_t, grid, dev)
            if not torch.isfinite(loss):
                loss_finite = False
                raise RuntimeError(f"step {step + 1} loss 非有限: {loss.item()}")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(model)
            step += 1

            loss_acc += float(loss.item())
            loss_n += 1
            for key, val in info.items():
                info_acc[key] = info_acc.get(key, 0.0) + float(val)
            if step % args.log_every == 0 or step == 1:
                el = time.time() - t0
                msg = (f"step {step:6d}/{args.steps}  loss {loss_acc / max(loss_n, 1):.4f}")
                for key in ("l1", "bce", "dice", "color_l1", "kl"):
                    if key in info_acc:
                        msg += f"  {key} {info_acc[key] / max(loss_n, 1):.4f}"
                if "mask_iou" in info_acc:
                    msg += f"  maskIoU {info_acc['mask_iou'] / max(loss_n, 1):.4f}"
                if "k" in info_acc:
                    msg += f"  k={int(round(info_acc['k'] / max(loss_n, 1)))}"
                msg += f"  {el:.0f}s ({step / max(el, 1e-9):.2f} it/s)"
                print(msg, flush=True)
                loss_acc, loss_n = 0.0, 0
                info_acc = {}

    # ---- EMA 权重评估 ----
    ema.store(model)
    ema.copy_to(model)
    ev = evaluate(model, xva, args, dev, bg_t)
    print(f"\n== EMA(0.999) val ==  PSNR={ev['psnr']:.2f} dB  "
          f"recon_std={ev['mean_std']:.4f}"
          + (f"  maskIoU={ev['mask_iou']:.4f}" if ev["mask_iou"] is not None else ""))

    torch.cuda.empty_cache()
    try:
        mu_s, sd_s = compute_stats(model, xtr, dev, batch=max(1, args.batch))
    except Exception as e:  # 大分辨率下 stats 可能 OOM；降级但不丢 checkpoint
        print("compute_stats failed -> fallback stats:", e)
        torch.cuda.empty_cache()
        mu_s, sd_s = torch.zeros(model.latent_ch), torch.ones(model.latent_ch)
    print("latent stats: mean", np.round(mu_s.numpy(), 3), "sd", np.round(sd_s.numpy(), 3))

    gate = {
        "latent_dim": total_latent,
        "latent_ok": total_latent in (640, 960, 1280),
        "n_tokens": int(model.n_tokens),
        "latent_ch": int(model.latent_ch),
        "params_m": float(nparam),
        "val_psnr": float(ev["psnr"]),
        "recon_std": float(ev["mean_std"]),
        "mask_iou": (None if ev["mask_iou"] is None else float(ev["mask_iou"])),
        "loss_finite": bool(loss_finite),
    }
    gate["pass"] = bool(
        gate["latent_ok"] and gate["loss_finite"]
        and gate["recon_std"] > 0.02
        and (args.kind == "a1" or (gate["mask_iou"] is not None and gate["mask_iou"] > 0.30))
    )

    ckpt_path = os.path.join(args.out, f"{args.kind}_ae.pt")
    torch.save({
        "model": model.state_dict(),
        "cfg": cfgd,
        "step": int(step),
        "stats": (mu_s, sd_s),
        "val_psnr": float(ev["psnr"]),
        "kind": args.kind,
        "shape_input": ("mask" if args.kind == "a2cb" else
                        (args.shape_input if args.kind == "a3" else "n/a")),
        "shape_source": (args.shape_source if args.kind == "a2cb" else None),
        "gate": gate,
    }, ckpt_path)
    print("saved", ckpt_path)
    print("gate", gate)

    save_recon_grid(model, xva, os.path.join(args.out, "recon_grid.png"), dev)
    print("saved", os.path.join(args.out, "recon_grid.png"))
    ema.restore(model)


if __name__ == "__main__":
    main()
