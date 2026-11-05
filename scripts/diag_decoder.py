"""解码器诊断：输出是否真的依赖基元？"""

import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import ShapesConfig, ShapesSubset
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer, sample_patch_coords
from pi.utils.common import device, set_seed


def grid_flat(n, dev):
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, n, device=dev),
                            torch.linspace(-1, 1, n, device=dev), indexing="ij")
    return torch.stack([xs, ys], dim=-1).reshape(-1, 2)


def main():
    set_seed(0)
    dev = device()
    cfg = ShapesConfig(subset_size=100, seed=0)
    dl = torch.utils.data.DataLoader(ShapesSubset(cfg, train=True), batch_size=16,
                                     shuffle=True, drop_last=True)
    fcfg = FuncConfig(image_size=64, n_slots=32, width=192, feat_dim=16, k_min=4)
    tok = FuncTokenizer(fcfg).to(dev)
    opt = torch.optim.AdamW(tok.parameters(), lr=3e-4, fused=True)
    it = iter(dl)
    for step in range(800):
        try:
            x, _, _, _ = next(it)
        except StopIteration:
            it = iter(dl); x, _, _, _ = next(it)
        x = x.to(dev); b = x.shape[0]
        idx, xy = sample_patch_coords(64, 16, 8, dev)
        xy = xy[None].expand(b, -1, -1)
        rgb, _, _ = tok(x, xy=xy, k=24)
        loss = F.l1_loss(rgb.float(), x.reshape(b, -1, 3)[:, idx])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

    x, _, _, _ = next(it); x = x.to(dev)
    g = grid_flat(64, dev)[None].expand(x.shape[0], -1, -1)
    with torch.no_grad():
        mu, sigma, h, gate = tok.encode(x)
        rgb, attn = tok.decode((mu, sigma, h), g)
        rgb = rgb.reshape(-1, 64, 64, 3)

        print(f"target  : std {x.permute(0,2,3,1).std().item():.4f}  per-image spatial std {x.permute(0,2,3,1).std((1,2)).mean().item():.4f}")
        print(f"decoded : std {rgb.std().item():.4f}  per-image spatial std {rgb.std((1,2)).mean().item():.4f}")
        ent = -(attn.clamp_min(1e-9).log() * attn).sum(-1)
        print(f"decoder attn entropy: {ent.mean().item():.3f} (max {torch.log(torch.tensor(32.0)).item():.3f})")
        print(f"decoder attn max weight: {attn.max(-1).values.mean().item():.3f}")
        print(f"sigma range [{sigma.min().item():.3f}, {sigma.max().item():.3f}]")

        # 关键测试：把 h 在不同基元间打乱，输出会变吗？
        perm = torch.randperm(h.shape[1], device=dev)
        rgb2, _ = tok.decode((mu, sigma, h[:, perm]), g)
        rgb2 = rgb2.reshape(-1, 64, 64, 3)
        d = (rgb - rgb2).abs().mean().item()
        print(f"shuffle h across primitives -> |Δrgb| = {d:.6f}   (若≈0 则解码器忽略基元)")

        # 另一个测试：把 mu 全局平移，输出会变吗？
        rgb3, _ = tok.decode((mu * 0 + 0.5, sigma, h), g)
        d3 = (rgb - rgb3.reshape(-1, 64, 64, 3)).abs().mean().item()
        print(f"collapse mu to center     -> |Δrgb| = {d3:.6f}")

        # 最近基元距离统计
        near = ((g[:, :, None, :] - mu[:, None, :, :]) ** 2).sum(-1).min(-1).values.sqrt()
        print(f"distance to nearest primitive: mean {near.mean().item():.3f} max {near.max().item():.3f}")
        # 每个点的注意力赢家是否与最近基元一致
        win = attn.argmax(-1)
        nn = ((g[:, :, None, :] - mu[:, None, :, :]) ** 2).sum(-1).argmin(-1)
        print(f"attn winner == nearest primitive: {(win==nn).float().mean().item()*100:.1f}%")


if __name__ == "__main__":
    main()
