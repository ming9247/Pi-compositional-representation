"""消融：找出 100 张图上训练失败的原因。

对比：
  A 全图 + 固定 K=32 + lr 1e-3
  B 全图 + 随机 K（嵌套 dropout）+ lr 1e-3
  C 随机 patch + 固定 K=32 + lr 3e-4   （当前默认配方）
"""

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
    tok.eval(); g = grid_flat(64, dev); out = {}
    for k in ks:
        se = n = 0.0
        for x, _, _, _ in dl:
            x = x.to(dev)
            rgb, _, _ = tok(x, xy=g[None].expand(x.shape[0], -1, -1), k=k)
            rgb = rgb.reshape(-1, 64, 64, 3)
            se += F.mse_loss(rgb, x.permute(0, 2, 3, 1), reduction="sum").item(); n += x.numel()
        out[k] = 10 * torch.log10(torch.tensor(1.0 / max(se / n, 1e-12))).item()
    tok.train(); return out


def run(tag, steps=1500, lr=1e-3, mode="full", k_fixed=32, n_patches=16, patch=8, width=192):
    set_seed(0); dev = device()
    cfg = ShapesConfig(subset_size=100, seed=0)
    dl = torch.utils.data.DataLoader(ShapesSubset(cfg, train=True), batch_size=32,
                                     shuffle=True, drop_last=True)
    val = torch.utils.data.DataLoader(ShapesSubset(cfg, train=False), batch_size=32)
    fcfg = FuncConfig(image_size=64, n_slots=32, width=width, feat_dim=16, k_min=4)
    tok = FuncTokenizer(fcfg).to(dev)
    opt = torch.optim.AdamW(tok.parameters(), lr=lr, fused=True)
    g_full = grid_flat(64, dev)[None]
    it = iter(dl)
    for step in range(steps):
        try:
            x, _, _, _ = next(it)
        except StopIteration:
            it = iter(dl); x, _, _, _ = next(it)
        x = x.to(dev); b = x.shape[0]
        k = k_fixed if mode == "full_fixed" else int(torch.randint(4, 33, (1,)).item())
        if mode == "patch":
            idx, xy = sample_patch_coords(64, n_patches, patch, dev)
            xy = xy[None].expand(b, -1, -1)
            tgt = x.reshape(b, -1, 3)[:, idx]
            np_ = n_patches
            shape = (b, np_, patch, patch, 3)
        else:
            xy = g_full.expand(b, -1, -1)
            tgt = x.permute(0, 2, 3, 1).reshape(b, -1, 3)
            np_ = 8
            shape = (b, 64, 64, 3)
        rgb, _, _ = tok(x, xy=xy, k=k)
        rp = rgb.float().reshape(*shape); tp = tgt.float().reshape(*shape)
        loss = F.l1_loss(rp, tp) + gradient_loss(rp, tp)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(tok.parameters(), 1.0); opt.step()

    curve = psnr_curve(tok, val, dev)
    print(f"[{tag}] " + "  ".join(f"K={k}:{v:.1f}" for k, v in curve.items()) +
          f"   gain={curve[32]-curve[4]:+.2f}")


if __name__ == "__main__":
    run("A full/fixedK32/lr1e-3", mode="full_fixed", lr=1e-3)
    run("B full/randomK/lr1e-3", mode="full_rand", lr=1e-3)
    run("C patch/fixedK32/lr3e-4", mode="patch", lr=3e-4)
    run("D patch/fixedK32/lr1e-3", mode="patch", lr=1e-3)
