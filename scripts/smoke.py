"""代码自检：不依赖数据集，只验证各模块的形状、梯度流和数值稳定性。

在跑任何训练之前先跑这个，避免把时间浪费在 shape bug 上。
"""

from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer, gradient_loss, sample_patch_coords
from pi.models.dit import DiTConfig, MMDiTMicro
from pi.models.text_encoder import TextEncoder
from pi.data.shapes3d import build_default_vocab, render_text


def check(name, cond, extra=""):
    print(f"  [{'OK ' if cond else 'FAIL'}] {name} {extra}")
    return cond


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ok = True
    print(f"device = {dev}")

    # ---------- tokenizer ----------
    print("\n== FuncTokenizer ==")
    cfg = FuncConfig(image_size=64, n_slots=32, width=192, feat_dim=16, k_min=4)
    tok = FuncTokenizer(cfg).to(dev)
    n_par = sum(p.numel() for p in tok.parameters())
    print(f"  params = {n_par/1e6:.2f}M")
    x = torch.rand(4, 3, 64, 64, device=dev)

    mu, sigma, h, gate = tok.encode(x)
    ok &= check("encode shapes", mu.shape == (4, 32, 2) and sigma.shape == (4, 32, 2)
                and h.shape == (4, 32, 16) and gate.shape == (4, 32), f"{tuple(mu.shape)}")

    n_patches, patch = 16, 8
    idx, xy = sample_patch_coords(64, n_patches, patch, dev)
    ok &= check("patch idx/xy shapes", idx.shape == (n_patches * patch * patch,)
                and xy.shape == (n_patches * patch * patch, 2), f"{tuple(idx.shape)} {tuple(xy.shape)}")
    xb = x[0].reshape(-1, 3)[idx]
    xy_ok = torch.allclose(xy[:, 0], (idx % 64) / 63 * 2 - 1, atol=1e-4) and \
        torch.allclose(xy[:, 1], torch.div(idx, 64, rounding_mode="floor") / 63 * 2 - 1, atol=1e-4)
    ok &= check("patch coords match pixel indices", xy_ok)

    rgb, prim, attn = tok(x, xy=xy[None].expand(4, -1, -1), k=12)
    ok &= check("decode shape", rgb.shape == (4, n_patches * patch * patch, 3), f"{tuple(rgb.shape)}")
    ok &= check("rgb in [0,1]", bool(rgb.min() >= 0) and bool(rgb.max() <= 1))

    # 注意力是否真的在用局部性先验：最近基元的平均权重应高于均匀水平 1/K
    # （随机初始化时只要求略高；训练后的局部性会在率失真评估里体现）
    d = torch.norm(xy[None, :, None, :] - mu[:, None, :, :], dim=-1)
    near = d.argmin(-1)
    w_near = torch.gather(attn, 2, near[:, :, None]).squeeze(-1)
    ok &= check("attention favours nearest primitive",
                float(w_near.mean()) > 1.15 / mu.shape[1],
                f"w_near={float(w_near.mean()):.4f} vs uniform {1.0/mu.shape[1]:.4f}")

    loss = F.l1_loss(rgb, xb[None].expand(4, -1, -1)) + gradient_loss(
        rgb.reshape(4, n_patches, patch, patch, 3), xb.reshape(1, n_patches, patch, patch, 3).expand(4, -1, -1, -1, -1))
    loss.backward()
    gnorm = sum((p.grad.norm() ** 2 for p in tok.parameters() if p.grad is not None)) ** 0.5
    ok &= check("tokenizer grads flow", gnorm > 0, f"|g|={float(gnorm):.3f}")

    # ---------- DiT ----------
    print("\n== MMDiTMicro ==")
    vocab = build_default_vocab()
    dcfg = DiTConfig(width=256, depth=8, heads=4, n_slots=32, prim_dim=20,
                     text_len=24, text_width=192, text_depth=3, vocab_size=len(vocab))
    tenc = TextEncoder(len(vocab), max_len=24, width=192, depth=3, heads=4)
    model = MMDiTMicro(dcfg, tenc).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"  params = {n_par/1e6:.2f}M  (vocab {len(vocab)})")

    ids, mask = [], []
    for f in [{"floor_hue": 0, "wall_hue": 3, "object_hue": 7, "scale": 4, "shape": 1, "orientation": 6}] * 4:
        i, m = vocab.encode(render_text(f))
        ids.append(i); mask.append(m)
    ids = torch.tensor(ids, device=dev); mask = torch.tensor(mask, device=dev)

    z1 = torch.randn(4, 32, 20, device=dev)
    z0 = torch.randn_like(z1)
    t = torch.rand(4, device=dev)
    zt = (1 - t[:, None, None]) * z0 + t[:, None, None] * z1
    v = model(zt, t, ids, mask)
    ok &= check("velocity shape", v.shape == z1.shape, f"{tuple(v.shape)}")
    loss = F.mse_loss(v, z1 - z0)
    loss.backward()
    gnorm = sum((p.grad.norm() ** 2 for p in model.parameters() if p.grad is not None)) ** 0.5
    ok &= check("generator grads flow", gnorm > 0, f"|g|={float(gnorm):.3f}")
    ok &= check("loss finite", torch.isfinite(loss).item(), f"{loss.item():.4f}")

    # adaLN-Zero 初始化：初始预测应该接近 0
    with torch.no_grad():
        v0 = model(zt, t, ids, mask)
    ok &= check("adaLN-Zero starts near zero", float(v0.abs().max()) < 1e-2, f"max={float(v0.abs().max()):.2e}")

    # 多条件求交
    with torch.no_grad():
        e1 = model.text_encoder(ids, mask)
        e2 = model.text_encoder(ids, mask)
        vm = model.forward_multi(zt, t, [e1, e2], [1.0, 1.0])
    ok &= check("forward_multi runs", vm.shape == z1.shape)

    # 文本编码器对不同文本应给出不同嵌入
    txt_a = "a medium red cube on a blue floor"
    txt_b = "a small green sphere on a yellow floor"
    ia, _ = vocab.encode(txt_a); ib, _ = vocab.encode(txt_b)
    ea = tenc(torch.tensor([ia], device=dev)); eb = tenc(torch.tensor([ib], device=dev))
    ok &= check("different text -> different embedding", float((ea - eb).abs().max()) > 1e-4)

    print("\nRESULT:", "ALL PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
