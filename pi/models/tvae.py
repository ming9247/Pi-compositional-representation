"""T-VAE 主流基线：与 T-Patch 同结构的卷积 AE + KL 正则（SD-VAE 式）。

- 编码器下采样 64→32→16→8（width 可调），输出 mu / logvar 两张 8×8×latent_ch 图；
- 重参数化采样 z=mu+eps*std；解码器与 T-Patch 同构（反卷积 8→16→32→64）；
- 潜变量口径与 T-Patch 主基线一致：64 token × 10 维 = 640。
- 生成阶段用**后验均值 mu**（确定性 encode）作为表征，逐维标准化后训练 MMDiT；
  decode 只用 token（不用 encoder 中间特征），保证"纯生成器隔离"。

接口与 PatchAE 完全一致：encode(x)->(B,64,10)（返回 mu），decode(tokens)->(B,3,64,64)，
另提供 encode_dist(x)->(mu,logvar)（均为 (B,64,10)）供训练时算 KL。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TVAEConfig:
    image_size: int = 64
    in_ch: int = 3
    latent_ch: int = 10
    width: int = 64
    grid_h: int = 8
    grid_w: int = 8


def _gn(c: int) -> nn.GroupNorm:
    g = 8 if c % 8 == 0 else 1
    return nn.GroupNorm(g, c)


def _downsample_steps(image_size: int, latent_size: int = 8) -> int:
    if image_size < latent_size or image_size % latent_size != 0:
        raise ValueError(f"image_size={image_size} 不能被 latent_size={latent_size} 整除")
    ratio = image_size // latent_size
    if ratio & (ratio - 1):
        raise ValueError(f"image_size/latent_size={ratio} 必须是 2 的幂")
    return int(ratio.bit_length() - 1)


class TVAE(nn.Module):
    def __init__(self, cfg: TVAEConfig):
        super().__init__()
        self.cfg = cfg
        self.gh = int(cfg.grid_h)
        self.gw = int(cfg.grid_w)
        w = int(cfg.width)
        c = int(cfg.latent_ch)
        if (self.gh, self.gw) != (8, 8):
            raise ValueError("TVAE 目前只支持 8x8 latent grid")

        if cfg.image_size == 64:
            enc = [
                nn.Conv2d(cfg.in_ch, w, 4, 2, 1), _gn(w), nn.SiLU(),        # 64->32
                nn.Conv2d(w, w * 2, 4, 2, 1), _gn(w * 2), nn.SiLU(),        # 32->16
                nn.Conv2d(w * 2, w * 4, 4, 2, 1), _gn(w * 4), nn.SiLU(),    # 16->8
            ]
            cur = w * 4
            dec_channels = [w * 4, w * 2, w]
        else:
            n_down = _downsample_steps(cfg.image_size, 8)
            enc = []
            prev = cfg.in_ch
            for i in range(n_down):
                out = min(w * (2 ** i), w * 4)
                enc += [nn.Conv2d(prev, out, 4, 2, 1), _gn(out), nn.SiLU()]
                prev = out
            cur = prev
            dec_channels = [w * 4, w * 2] + [w] * max(1, n_down - 2)
        self.enc = nn.Sequential(*enc)
        self.head_mu = nn.Conv2d(cur, c, 3, 1, 1)
        self.head_logvar = nn.Conv2d(cur, c, 3, 1, 1)

        dec = []
        cur = c
        for outc in dec_channels:
            dec += [nn.ConvTranspose2d(cur, outc, 4, 2, 1), _gn(outc), nn.SiLU()]
            cur = outc
        dec += [nn.Conv2d(cur, cfg.in_ch, 3, 1, 1)]
        self.dec = nn.Sequential(*dec)

    @property
    def n_tokens(self) -> int:
        return self.gh * self.gw

    def _dist(self, x):
        h = self.enc(x)
        mu = self.head_mu(h)
        logvar = self.head_logvar(h).clamp(-8.0, 8.0)
        return mu, logvar

    def encode_map(self, x):
        return self._dist(x)[0]

    def encode(self, x):
        mu, _ = self._dist(x)
        return mu.flatten(2).transpose(1, 2)          # (B,64,10) = posterior mean

    def encode_dist(self, x):
        mu, logvar = self._dist(x)
        return (mu.flatten(2).transpose(1, 2), logvar.flatten(2).transpose(1, 2))

    def decode(self, tokens):
        b, n, c = tokens.shape
        z = tokens.transpose(1, 2).reshape(b, c, self.gh, self.gw)
        return torch.sigmoid(self.dec(z))

    def forward(self, x):
        """返回 (recon, mu_tokens, logvar_tokens)，供训练脚本算 L1+grad+β·KL。"""
        mu, logvar = self._dist(x)
        mu_t = mu.flatten(2).transpose(1, 2)
        lv_t = logvar.flatten(2).transpose(1, 2)
        eps = torch.randn_like(mu)
        z = mu + eps * torch.exp(0.5 * logvar)
        rec = self.decode(z.flatten(2).transpose(1, 2))
        return rec, mu_t, lv_t
