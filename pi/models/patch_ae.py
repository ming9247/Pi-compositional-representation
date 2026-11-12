"""T-Patch 主流基线：卷积自编码器（下采样 → 固定网格 token）。

支持两种网格（总潜维恒 640，与 π 的 32 基元×20 维对齐）：
  · grid (8,8) + latent_ch=10 → 64 token × 10 维（docs/24 B2 原设定）
  · grid (4,8) + latent_ch=20 → 32 token × 20 维（**与 π 同 token 数/同每 token 维**的控制组）

⚠️ (8,8) 的 `encoder`/`decoder` 模块与索引和首版**完全一致**，保证已训 patch_ae.pt 严格加载。
(4,8) 在编码器末尾加一个 8×8→4×8 非对称步幅卷积；解码器前加对应反卷积；其余同构。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PatchAEConfig:
    image_size: int = 64
    in_ch: int = 3
    latent_ch: int = 10
    width: int = 64
    grid_h: int = 8
    grid_w: int = 8


def _gn(c):
    g = 8 if c % 8 == 0 else 1
    return nn.GroupNorm(g, c)


class PatchAE(nn.Module):
    def __init__(self, cfg: PatchAEConfig):
        super().__init__()
        self.cfg = cfg
        self.gh = int(cfg.grid_h)
        self.gw = int(cfg.grid_w)
        w = cfg.width
        c = cfg.latent_ch

        enc = [
            nn.Conv2d(cfg.in_ch, w, 4, 2, 1), _gn(w), nn.SiLU(),      # 64->32
            nn.Conv2d(w, w * 2, 4, 2, 1), _gn(w * 2), nn.SiLU(),      # 32->16
            nn.Conv2d(w * 2, w * 4, 4, 2, 1), _gn(w * 4), nn.SiLU(),  # 16->8
        ]
        if (self.gh, self.gw) == (8, 8):
            enc.append(nn.Conv2d(w * 4, c, 3, 1, 1))
        elif (self.gh, self.gw) == (4, 8):
            enc.append(nn.Conv2d(w * 4, c, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1)))  # 8x8->4x8
        else:
            raise ValueError(f"不支持的 grid {(self.gh, self.gw)}（仅 8x8 / 4x8）")
        self.encoder = nn.Sequential(*enc)

        dec = []
        if (self.gh, self.gw) == (4, 8):
            dec += [nn.ConvTranspose2d(c, c, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1)),
                    _gn(c), nn.SiLU()]                                 # 4x8->8x8
        dec += [
            nn.ConvTranspose2d(c, w * 4, 4, 2, 1), _gn(w * 4), nn.SiLU(),   # 8->16
            nn.ConvTranspose2d(w * 4, w * 2, 4, 2, 1), _gn(w * 2), nn.SiLU(),  # 16->32
            nn.ConvTranspose2d(w * 2, w, 4, 2, 1), _gn(w), nn.SiLU(),        # 32->64
            nn.Conv2d(w, cfg.in_ch, 3, 1, 1),
        ]
        self.decoder = nn.Sequential(*dec)

    @property
    def n_tokens(self) -> int:
        return self.gh * self.gw

    def encode_map(self, x):
        return self.encoder(x)                     # (B,c,gh,gw)

    def encode(self, x):
        z = self.encode_map(x)
        return z.flatten(2).transpose(1, 2)        # (B, gh*gw, c) 行优先

    def decode(self, tokens):
        b, n, c = tokens.shape
        z = tokens.transpose(1, 2).reshape(b, c, self.gh, self.gw)
        return torch.sigmoid(self.decoder(z))

    def forward(self, x):
        return self.decode(self.encode(x))


def gradient_loss(pred, target):
    def g(t):
        return t[..., :, 1:] - t[..., :, :-1], t[..., 1:, :] - t[..., :-1, :]
    px, py = g(pred)
    tx, ty = g(target)
    return (px - tx).abs().mean() + (py - ty).abs().mean()


def psnr(pred, target):
    mse = F.mse_loss(pred, target).item()
    return 10.0 * torch.log10(torch.tensor(1.0 / max(mse, 1e-12))).item()
