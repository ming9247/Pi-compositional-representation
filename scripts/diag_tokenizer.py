"""诊断 tokenizer 为什么塌成常数输出。"""

import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import ShapesConfig, ShapesSubset
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer, sample_patch_coords
from pi.utils.common import device, set_seed


def run(tag, steps=600, lr=3e-4, batch=32, patch=8, n_patches=16, use_prior=True,
        fixed_sigma=None, coord_bands=8, max_freq=8.0, width=192):
    set_seed(0)
    dev = device()
    cfg = ShapesConfig(subset_size=100, seed=0)
    ds = ShapesSubset(cfg, train=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, drop_last=True)

    fcfg = FuncConfig(image_size=64, n_slots=32, width=width, feat_dim=16,
                      k_min=4, coord_bands=coord_bands, max_freq=max_freq)
    tok = FuncTokenizer(fcfg).to(dev)
    opt = torch.optim.AdamW(tok.parameters(), lr=lr, fused=True)

    for step in range(steps):
        x, _, _, _ = next(iter(dl))
        x = x.to(dev)
        b = x.shape[0]
        k = 24
        idx, xy = sample_patch_coords(64, n_patches, patch, dev)
        xy = xy[None].expand(b, -1, -1)
        target = x.reshape(b, -1, 3)[:, idx]

        rgb, prim, attn = tok(x, xy=xy, k=k)
        loss = F.l1_loss(rgb.float(), target)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step == steps - 1:
            mu, sigma, h = prim[0], prim[1], prim[2]
            ent = -(attn.float().clamp_min(1e-9) * attn.float().clamp_min(1e-9).log()).sum(-1).mean()
            print(f"\n[{tag}]")
            print(f"  loss          {loss.item():.4f}")
            print(f"  attn entropy  {ent.item():.3f}  (max {math.log(32):.3f})")
            print(f"  attn max wt   {attn.float().max(-1).values.mean().item():.3f}")
            print(f"  sigma mean    {sigma.mean().item():.4f}  min {sigma.min().item():.5f} max {sigma.max().item():.4f}")
            print(f"  mu range      [{mu.min().item():.3f}, {mu.max().item():.3f}]")
            print(f"  h std         {h.std().item():.4f}")
            print(f"  rgb std       {rgb.float().std().item():.4f}  mean {rgb.float().mean().item():.4f}")
            print(f"  tgt std       {target.float().std().item():.4f}")
            # 定位先验的量级
            d2 = ((xy[:, :, None, :] - mu[:, None, :, :]) ** 2).sum(-1)
            s2 = (sigma[:, None, :, :] ** 2).sum(-1).clamp_min(1e-6)
            prior = d2 / (2 * s2)
            print(f"  prior d2/(2s2): min {prior.min().item():.2f} max {prior.max().item():.2f} mean {prior.mean().item():.2f}")


import math

if __name__ == "__main__":
    run("baseline")
    run("wider coord (bands=16, maxfreq=4)", coord_bands=16, max_freq=4.0)
    run("more slots (64)", steps=600)
