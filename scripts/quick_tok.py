"""快速迭代：训练 tokenizer 一小段，直接看 PSNR 是否随 K 单调上升。

这是判断架构是否"真的在用基元"的关键指标：
  · 好的 tokenizer：PSNR(K=4) < PSNR(K=16) < PSNR(K=32)
  · 塌掉的 tokenizer：PSNR 与 K 无关（解码器忽略基元）
"""

import argparse
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import ShapesConfig, ShapesSubset
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer, gradient_loss, sample_patch_coords
from pi.utils.common import device, set_seed


def grid_flat(n, dev):
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, n, device=dev),
                            torch.linspace(-1, 1, n, device=dev), indexing="ij")
    return torch.stack([xs, ys], dim=-1).reshape(-1, 2)


@torch.no_grad()
def psnr_curve(tok, dl, dev, ks=(4, 8, 16, 32)):
    tok.eval()
    g = grid_flat(64, dev)
    out = {}
    for k in ks:
        se = n = 0.0
        for x, _, _, _ in dl:
            x = x.to(dev)
            rgb, _, _ = tok(x, xy=g[None].expand(x.shape[0], -1, -1), k=k)
            rgb = rgb.reshape(-1, 64, 64, 3)
            se += F.mse_loss(rgb, x.permute(0, 2, 3, 1), reduction="sum").item()
            n += x.numel()
        mse = se / n
        out[k] = 10 * torch.log10(torch.tensor(1.0 / max(mse, 1e-12))).item()
    tok.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--prior_width", type=float, default=0.20)
    ap.add_argument("--comp_temp", type=float, default=0.05)
    ap.add_argument("--comp_power", type=float, default=2.0)
    ap.add_argument("--coord_bands", type=int, default=10)
    ap.add_argument("--max_freq", type=float, default=8.0)
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--n_patches", type=int, default=16)
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--tag", type=str, default="run")
    args = ap.parse_args()

    set_seed(0)
    dev = device()
    cfg = ShapesConfig(subset_size=100, seed=0)
    ds = ShapesSubset(cfg, train=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True, drop_last=True)
    val = torch.utils.data.DataLoader(ShapesSubset(cfg, train=False), batch_size=32)

    fcfg = FuncConfig(image_size=64, n_slots=32, width=args.width, feat_dim=16, k_min=4,
                      prior_width=args.prior_width, comp_temp=args.comp_temp,
                      comp_power=args.comp_power, coord_bands=args.coord_bands,
                      max_freq=args.max_freq)
    tok = FuncTokenizer(fcfg).to(dev)
    opt = torch.optim.AdamW(tok.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    it = iter(dl)
    for step in range(args.steps):
        try:
            x, _, _, _ = next(it)
        except StopIteration:
            it = iter(dl)
            x, _, _, _ = next(it)
        x = x.to(dev)
        b = x.shape[0]
        k = int(torch.randint(4, 33, (1,)).item())
        idx, xy = sample_patch_coords(64, args.n_patches, args.patch, dev)
        xy = xy[None].expand(b, -1, -1)
        target = x.reshape(b, -1, 3)[:, idx]
        rgb, prim, attn = tok(x, xy=xy, k=k)
        np_ = args.n_patches
        rp = rgb.float().reshape(b, np_, args.patch, args.patch, 3)
        tp = target.float().reshape(b, np_, args.patch, args.patch, 3)
        loss = F.l1_loss(rp, tp) + gradient_loss(rp, tp)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tok.parameters(), 1.0)
        opt.step(); sched.step()
        if (step + 1) % 500 == 0:
            print(f"  step {step+1} loss {loss.item():.4f}")

    mu, sigma, h, gate = tok.encode(next(iter(val))[0].to(dev))
    curve = psnr_curve(tok, val, dev)
    print(f"\n[{args.tag}] PSNR: " + "  ".join(f"K={k}:{v:.2f}" for k, v in curve.items()))
    print(f"  gain K32-K4 = {curve[32]-curve[4]:+.2f} dB   sigma mean={sigma.mean().item():.3f}")
    print(f"  mu spread: [{mu.min().item():.2f}, {mu.max().item():.2f}]")
    return curve


if __name__ == "__main__":
    main()
