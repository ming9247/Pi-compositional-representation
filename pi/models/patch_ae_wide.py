"""改进版 32-token 卷积 AE：目标是把"反规范 counter 形状"的 roundtrip 保真从 0.30 拉高到 ≈0.95。

与 pi/models/patch_ae.py 的区别（关键：**解码器只能从 latent token 解码，不使用任何 encoder skip**，
否则生成阶段拿不到 skip，就不是"纯生成器隔离"了）：
  · 潜变量仍是 32 token × 20 维 = 640（grid 4×8，与 π 同 token 数/同每 token 维）；
  · 编码器 64→32→16→8（width 可调），再 8×8→4×8×20；
  · 解码器从 4×8×20 出发：反卷积回 8×8 → 若干残差块 → nearest-upsample+conv 三次升到 64；
  · 更宽（默认 width=96）、更多解码容量 + 残差块，用 L1+0.5·gradient 训练，目标 PSNR≈45dB+、形状保真≈0.95。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PatchAEWideConfig:
    image_size: int = 64
    in_ch: int = 3
    latent_ch: int = 20
    width: int = 96
    grid_h: int = 4
    grid_w: int = 8


def _gn(c: int) -> nn.GroupNorm:
    g = 8 if c % 8 == 0 else 1
    return nn.GroupNorm(g, c)


class _ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.n1 = _gn(c)
        self.c1 = nn.Conv2d(c, c, 3, 1, 1)
        self.n2 = _gn(c)
        self.c2 = nn.Conv2d(c, c, 3, 1, 1)

    def forward(self, x):
        h = F.silu(self.n1(x))
        h = self.c1(h)
        h = F.silu(self.n2(h))
        h = self.c2(h)
        return x + h


class PatchAEWide(nn.Module):
    def __init__(self, cfg: PatchAEWideConfig):
        super().__init__()
        self.cfg = cfg
        self.gh = int(cfg.grid_h)
        self.gw = int(cfg.grid_w)
        w = int(cfg.width)
        c = int(cfg.latent_ch)

        # 编码器：64 -> 32 -> 16 -> 8
        self.enc = nn.Sequential(
            nn.Conv2d(cfg.in_ch, w, 4, 2, 1), _gn(w), nn.SiLU(),        # 64->32
            nn.Conv2d(w, w * 2, 4, 2, 1), _gn(w * 2), nn.SiLU(),        # 32->16
            nn.Conv2d(w * 2, w * 4, 4, 2, 1), _gn(w * 4), nn.SiLU(),    # 16->8
        )
        # 8x8 -> 4x8 潜变量（32 token × latent_ch）
        self.to_lat = nn.Conv2d(w * 4, c, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1))

        # 解码器（仅 latent）：4x8 -> 8x8
        self.from_lat = nn.ConvTranspose2d(c, w * 4, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1))
        self.mid = nn.Sequential(_ResBlock(w * 4), _ResBlock(w * 4))
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(w * 4, w * 2, 3, 1, 1),
            _gn(w * 2), nn.SiLU(), _ResBlock(w * 2),
        )  # 8->16
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(w * 2, w, 3, 1, 1),
            _gn(w), nn.SiLU(), _ResBlock(w),
        )  # 16->32
        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(w, w, 3, 1, 1),
            _gn(w), nn.SiLU(),
        )  # 32->64
        self.out = nn.Conv2d(w, cfg.in_ch, 3, 1, 1)

    @property
    def n_tokens(self) -> int:
        return self.gh * self.gw

    def encode_map(self, x):
        return self.to_lat(self.enc(x))            # (B,c,gh,gw)

    def encode(self, x):
        z = self.encode_map(x)
        return z.flatten(2).transpose(1, 2)        # (B,gh*gw,c)

    def decode(self, tokens):
        b, n, c = tokens.shape
        z = tokens.transpose(1, 2).reshape(b, c, self.gh, self.gw)
        h = F.silu(self.from_lat(z))
        h = self.mid(h)
        h = self.up1(h)
        h = self.up2(h)
        h = self.up3(h)
        return torch.sigmoid(self.out(h))

    def forward(self, x):
        return self.decode(self.encode(x))
