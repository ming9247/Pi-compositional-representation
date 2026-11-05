"""决定性测试：能不能过拟合 1 张图？

如果 1 张图都拟合不到 PSNR>25dB，说明结构有 bug；
如果能，说明是优化/容量/数据的问题。
"""

import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import ShapesConfig, ShapesSubset
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer, gradient_loss
from pi.utils.common import device, set_seed


def grid_flat(n, dev):
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, n, device=dev),
                            torch.linspace(-1, 1, n, device=dev), indexing="ij")
    return torch.stack([xs, ys], dim=-1).reshape(-1, 2)


def main():
    set_seed(0)
    dev = device()
    cfg = ShapesConfig(subset_size=100, seed=0)
    ds = ShapesSubset(cfg, train=True)
    x = ds[0][0][None].to(dev)                      # 单张图 (1,3,64,64)
    print("image std", x.std().item())

    for k in (32,):
        fcfg = FuncConfig(image_size=64, n_slots=k, width=192, feat_dim=16, k_min=4)
        tok = FuncTokenizer(fcfg).to(dev)
        opt = torch.optim.AdamW(tok.parameters(), lr=1e-3, fused=True)
        g = grid_flat(64, dev)[None]
        tgt = x.permute(0, 2, 3, 1).reshape(1, -1, 3)

        for step in range(1200):
            rgb, prim, attn = tok(x, xy=g, k=k)
            loss = F.l1_loss(rgb.float(), tgt) + gradient_loss(
                rgb.float().reshape(1, 64, 64, 3), tgt.reshape(1, 64, 64, 3))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (step + 1) % 200 == 0:
                mse = F.mse_loss(rgb.float(), tgt).item()
                psnr = 10 * torch.log10(torch.tensor(1 / mse)).item()
                print(f"  K={k} step {step+1:4d}  L1 {loss.item():.4f}  PSNR {psnr:.2f} dB")

        # 每层贡献检查
        with torch.no_grad():
            mu, sigma, h, gate = tok.encode(x)
            print(f"  sigma mean {sigma.mean().item():.4f}")
            print(f"  h std {h.std().item():.4f}")
            print(f"  gate std {gate.std().item():.4f}")


if __name__ == "__main__":
    main()
