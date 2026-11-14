"""docs/49 C2 Go/No-Go 的 patch AE 基线：256² 图像，8×8 token 网格。

与 pi/models/patch_ae.py、patch_ae_wide.py 同一风格，但面向 256² 输入：
  · 编码器：256→128→64→32→16→8，每级 stride-2 conv + GroupNorm + SiLU + 残差块；
    末端 3×3 conv 投到 latent_ch 通道 —— 输出即 (B,64,latent_ch) token。
  · 解码器：只从 8×8 latent 特征图出发（token reshape），先 ResBlock，再经 5 级
    nearest 2× 上采样 8→16→32→64→128→256，最后 3×3 conv → sigmoid RGB。
    **不使用任何 encoder skip**（生成阶段拿不到 skip，保证纯 latent 解码）。
  · 潜维 = 8×8×latent_ch；主配置 latent_ch=64 → 4096 维（与 C2 K×d=256×16 同预算）。

用法：
    from pi.models.patch_ae_256 import PatchAE256, PatchAE256Config
    model = PatchAE256(PatchAE256Config(latent_ch=64, width=64))
    z = model.encode(x)                 # (B,64,latent_ch)
    rec = model.decode(z)               # (B,3,256,256) ∈ [0,1]
    rec = model(x)                      # 等价于 decode(encode(x))
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PatchAE256Config:
    image_size: int = 256
    in_ch: int = 3
    latent_ch: int = 64          # 16 / 32 / 64（RD 曲线的 1024/2048/4096 维）
    width: int = 64              # base channel，每级 ×2，最深 4×width
    grid_h: int = 8
    grid_w: int = 8
    enc_blocks: int = 1          # 每级 stride-2 conv 后的残差块数
    dec_blocks: int = 1          # 每个上采样级 / 瓶颈的残差块数


def _gn(c: int) -> nn.GroupNorm:
    g = 8 if c % 8 == 0 else 1
    return nn.GroupNorm(g, c)


class _ResBlock(nn.Module):
    """GroupNorm → SiLU → Conv3×3 → GroupNorm → SiLU → Conv3×3 + 残差。"""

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


class PatchAE256(nn.Module):
    def __init__(self, cfg: PatchAE256Config):
        super().__init__()
        self.cfg = cfg
        self.gh = int(cfg.grid_h)
        self.gw = int(cfg.grid_w)
        w = int(cfg.width)
        c = int(cfg.latent_ch)

        if cfg.image_size != self.gh * 32 or cfg.image_size != self.gw * 32:
            raise ValueError(
                f"image_size={cfg.image_size} 与 grid={(self.gh, self.gw)} 不匹配"
                f"（需要每 token 32×32 px，即 image_size=32*grid）"
            )

        # ---------------- Encoder: 256 -> 128 -> 64 -> 32 -> 16 -> 8 ----------------
        enc_chans = [w, w * 2, w * 4, w * 4, w * 4]
        self.enc_stages = nn.ModuleList()
        cin = int(cfg.in_ch)
        for co in enc_chans:
            blocks = [_ResBlock(co) for _ in range(int(cfg.enc_blocks))]
            self.enc_stages.append(
                nn.Sequential(
                    nn.Conv2d(cin, co, 4, 2, 1),   # stride-2 下采样
                    _gn(co), nn.SiLU(),
                    *blocks,
                )
            )
            cin = co
        # 末端 1×1/3×3 conv 投到 latent_ch（线性输出，不接激活，便于生成器建模）
        self.to_lat = nn.Conv2d(cin, c, 3, 1, 1)

        # ---------------- Decoder: 8 -> 16 -> 32 -> 64 -> 128 -> 256 ----------------
        # 只接受 latent token；没有任何 encoder skip / skip connection 输入。
        dec_chans = [w * 4, w * 2, w * 2, w, w, w]
        self.from_lat = nn.Conv2d(c, dec_chans[0], 3, 1, 1)
        self.mid = nn.Sequential(*[_ResBlock(dec_chans[0]) for _ in range(int(cfg.dec_blocks))])
        self.dec_stages = nn.ModuleList()
        cin = dec_chans[0]
        for co in dec_chans[1:]:
            self.dec_stages.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(cin, co, 3, 1, 1),
                    _gn(co), nn.SiLU(),
                    *[_ResBlock(co) for _ in range(int(cfg.dec_blocks))],
                )
            )
            cin = co
        self.out = nn.Conv2d(dec_chans[-1], int(cfg.in_ch), 3, 1, 1)

    # ------------------------------------------------------------------ helpers
    @property
    def n_tokens(self) -> int:
        return self.gh * self.gw

    @property
    def latent_dim(self) -> int:
        return self.n_tokens * int(self.cfg.latent_ch)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_map(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for stage in self.enc_stages:
            h = stage(h)
        return self.to_lat(h)                      # (B,latent_ch,gh,gw)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode_map(x)
        return z.flatten(2).transpose(1, 2)        # (B, gh*gw, latent_ch)，行优先

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        b, n, c = tokens.shape
        if n != self.n_tokens:
            raise ValueError(f"decode: tokens 数 {n} != n_tokens {self.n_tokens}")
        z = tokens.transpose(1, 2).reshape(b, c, self.gh, self.gw)
        h = self.from_lat(z)
        h = self.mid(h)
        for stage in self.dec_stages:
            h = stage(h)                           # 8→16→32→64→128→256
        return torch.sigmoid(self.out(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """与 pi/models/patch_ae.py 中的定义完全一致：相邻像素差分 L1。"""
    def g(t):
        return t[..., :, 1:] - t[..., :, :-1], t[..., 1:, :] - t[..., :-1, :]

    px, py = g(pred)
    tx, ty = g(target)
    return (px - tx).abs().mean() + (py - ty).abs().mean()


@torch.no_grad()
def psnr_batch(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(pred, target).item()
    return 10.0 * torch.log10(torch.tensor(1.0 / max(mse, 1e-12))).item()
