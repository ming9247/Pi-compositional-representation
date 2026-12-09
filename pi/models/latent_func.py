"""方向二 PoC：VAE 潜空间连续函数基元 tokenizer（LatentFunc）与刚性 patch-AE 基线。

目标（重建门）：两者都把 (B,4,32,32) 的 VAE latent 压到**总 640 维**的 token，
再重建回 (B,4,32,32)，比较**潜空间重建上限**。这是"连续基元 vs 刚性网格"的
最干净 apples-to-apples（对应项目里 T-Patch 8×8×10=640 vs π 32×20=640 的思路）。

· LatentFuncTokenizer：FuncEncoder 竞争式双 softmax 从 latent 抽 K=32 个基元
  (μ2 + σ2 + h16 = 20) = 640；LatentFuncDecoder 用 Fourier 坐标 + 马氏局部性
  attention 在 32×32 查询网格上重建 4 通道 latent（线性输出，不经过 VAE）。
· PatchLatentAE：conv encoder 把 4×32×32 → 8×8×10=640，conv decoder 重建。

两者接口一致：
    forward(x_norm) -> (x_hat_norm, aux)
    encode(x_norm)  -> tokens (B, n_tokens, latent_ch)
    decode(tokens)  -> x_hat_norm (B,4,32,32)
x_norm 为按 manifest 通道均值/方差标准化后的 VAE latent（与 train_v2_fast 的 z1 同口径）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# 坐标编码
# --------------------------------------------------------------------------
class FourierCoords(nn.Module):
    def __init__(self, num_bands: int = 8, max_freq: float = 8.0, out_dim: int = 64):
        super().__init__()
        self.register_buffer("freqs", 2.0 ** torch.linspace(0.0, math.log2(max_freq), num_bands))
        self.proj = nn.Linear(num_bands * 4 + 2, out_dim)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        ang = xy[..., None, :] * self.freqs[None, None, :, None] * math.pi  # (B,Q,F,2)
        feat = torch.cat([ang.sin().flatten(-2), ang.cos().flatten(-2)], dim=-1)  # (B,Q,4F)
        feat = torch.cat([xy, feat], dim=-1)
        return self.proj(feat)


# --------------------------------------------------------------------------
# LatentFunc 编码器（latent 4ch -> K 个基元 μ,σ,h）
# --------------------------------------------------------------------------
@dataclass
class LatentFuncConfig:
    res: int = 32
    in_ch: int = 4
    width: int = 96
    depth: int = 3
    n_slots: int = 32
    feat_dim: int = 16
    coord_bands: int = 8
    max_freq: float = 8.0
    prior_width: float = 0.25
    comp_temp: float = 0.05
    comp_power: float = 2.0
    stem_div: int = 4          # 4 -> G=8x8; 2 -> G=16x16（μ 定位更细）
    sigma_min: float = 0.05
    sigma_max: float = 0.6


def _gn(c: int) -> nn.GroupNorm:
    g = 8 if c % 8 == 0 else 1
    return nn.GroupNorm(g, c)


class ConvStem4(nn.Module):
    """下采样 stem：div=4 -> 8x8(G=64)；div=2 -> 16x16(G=256)。"""

    def __init__(self, in_ch: int, w: int, div: int = 4):
        super().__init__()
        if div not in (2, 4):
            raise ValueError("stem_div 只支持 2/4")
        n_stride = 1 if div == 2 else 2
        layers = [nn.Conv2d(in_ch, w // 2, 3, 1, 1), nn.SiLU(),
                  nn.Conv2d(w // 2, w, 3, 2, 1), nn.SiLU()]
        for _ in range(n_stride - 1):
            layers += [nn.Conv2d(w, w, 3, 2, 1), nn.SiLU()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class EncBlock(nn.Module):
    """残差 + 轻量空间/通道混合（1x1 conv 代替 attention）。"""

    def __init__(self, w: int):
        super().__init__()
        self.n1 = _gn(w)
        self.qkv = nn.Conv2d(w, w * 3, 1)
        self.proj = nn.Conv2d(w, w, 1)
        self.n2 = _gn(w)
        self.mlp = nn.Sequential(nn.Conv2d(w, w * 2, 1), nn.SiLU(), nn.Conv2d(w * 2, w, 1))

    def forward(self, x):
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=1)
        b, c, hh, ww = h.shape
        qf = q.flatten(2).transpose(1, 2)      # (B,G,C)
        kf = k.flatten(2)                      # (B,C,G)
        attn = torch.softmax(qf @ kf / math.sqrt(c), dim=-1)
        vf = v.flatten(2).transpose(1, 2)      # (B,G,C)
        h2 = (attn @ vf).transpose(1, 2).reshape(b, c, hh, ww)
        x = x + self.proj(h2)
        x = x + self.mlp(self.n2(x))
        return x


class LatentFuncEncoder(nn.Module):
    """latent -> (μ, σ, h, gate)，竞争式双 softmax（同 func_tokenizer 的配方）。"""

    def __init__(self, cfg: LatentFuncConfig):
        super().__init__()
        self.cfg = cfg
        w = cfg.width
        self.stem = ConvStem4(cfg.in_ch, w, div=cfg.stem_div)
        self.blocks = nn.ModuleList([EncBlock(w) for _ in range(cfg.depth)])
        self.norm = _gn(w)
        g = cfg.res // cfg.stem_div
        self.g = g
        self.register_buffer("grid", self._grid(g))               # (G,2)
        self.slots = nn.Parameter(torch.randn(cfg.n_slots, w) * 0.5)
        n_cols = min(g, int(np.ceil(np.sqrt(cfg.n_slots))))
        n_rows = int(np.ceil(cfg.n_slots / n_cols))
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, n_rows),
                                torch.linspace(-1, 1, n_cols), indexing="ij")
        anchors = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)[:cfg.n_slots]
        self.register_buffer("anchors", anchors)
        d2 = ((self.grid[:, None, :] - anchors[None, :, :]) ** 2).sum(-1)  # (G,K)
        self.attn_bias = nn.Parameter(-(d2 / (2 * cfg.prior_width ** 2)).T.contiguous())  # (K,G)
        self.to_feat = nn.Linear(w, cfg.feat_dim)
        self.to_pos = nn.Linear(w, 2)
        self.to_gate = nn.Linear(w, 1)

    @staticmethod
    def _grid(g: int) -> torch.Tensor:
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, g), torch.linspace(-1, 1, g), indexing="xy")
        return torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)

    def forward(self, x):
        b = x.shape[0]
        cfg = self.cfg
        f = self.stem(x)
        for blk in self.blocks:
            f = blk(f)
        f = self.norm(f).flatten(2).transpose(1, 2)     # (B,G,W)
        q = self.slots[None].expand(b, -1, -1)          # (B,K,W)
        logits = torch.einsum("bkw,bgw->bkg", q, f) / math.sqrt(f.shape[-1])
        logits = logits + self.attn_bias[None]
        a_space = torch.softmax(logits, dim=-1)                    # 空间归一化
        a_comp = torch.softmax(a_space / cfg.comp_temp, dim=1)     # 基元竞争
        a_comp = a_comp ** cfg.comp_power
        attn = a_comp / a_comp.sum(-1, keepdim=True).clamp_min(1e-8)
        grid = self.grid[None].expand(b, -1, -1)
        mu = torch.einsum("bkg,bgd->bkd", attn, grid)
        diff = grid[:, None, :, :] - mu[:, :, None, :]
        var = torch.einsum("bkg,bkgd->bkd", attn, diff ** 2)
        sigma = (var + 1e-6).clamp_min(1e-6).sqrt()
        feat = torch.einsum("bkg,bgw->bkw", attn, f)
        h = self.to_feat(feat)
        gate = self.to_gate(feat).squeeze(-1)
        delta = torch.tanh(self.to_pos(feat)) * 0.25
        mu = (mu + delta).clamp(-1.2, 1.2)
        log_s = torch.log(sigma.clamp_min(1e-3)) + self.to_pos(feat) * 0.1
        sigma = log_s.exp().clamp(cfg.sigma_min, cfg.sigma_max)
        return mu, sigma, h, gate


class LatentFuncDecoder(nn.Module):
    """(μ,σ,h) -> 32x32x4 latent：Fourier 坐标 + 马氏局部性 attention，线性输出。"""

    def __init__(self, cfg: LatentFuncConfig):
        super().__init__()
        w = cfg.width
        self.coords = FourierCoords(cfg.coord_bands, cfg.max_freq, out_dim=w)
        self.q_proj = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w))
        self.k_proj = nn.Linear(cfg.feat_dim, w)
        self.v_proj = nn.Linear(cfg.feat_dim, w)
        self.out = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, cfg.in_ch))

    def forward(self, mu, sigma, h, xy, valid=None):
        q = self.q_proj(self.coords(xy))
        kk = self.k_proj(h)
        vv = self.v_proj(h)
        logits = torch.einsum("bqw,bkw->bqk", q, kk) / math.sqrt(q.shape[-1])
        diff = xy[:, :, None, :] - mu[:, None, :, :]
        maha = ((diff / sigma[:, None, :, :].clamp_min(1e-3)) ** 2).sum(-1)
        logits = logits - 0.5 * maha
        if valid is not None:
            logits = logits.masked_fill(~valid[:, None, :], -1e4)
        attn = torch.softmax(logits, dim=-1)
        out = torch.einsum("bqk,bkw->bqw", attn, vv)
        return self.out(out), attn


class LatentFuncTokenizer(nn.Module):
    def __init__(self, cfg: LatentFuncConfig):
        super().__init__()
        self.cfg = cfg
        print(f"[LatentFunc] total_latent = {cfg.n_slots*(4+cfg.feat_dim)} "
              f"(n_slots={cfg.n_slots}, feat_dim={cfg.feat_dim})", flush=True)
        self.encoder = LatentFuncEncoder(cfg)
        self.decoder = LatentFuncDecoder(cfg)
        n = cfg.res
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing="ij")
        self.register_buffer("xy", torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)[None])

    @property
    def n_tokens(self):
        return int(self.cfg.n_slots)

    @property
    def latent_ch(self):
        return 4 + int(self.cfg.feat_dim)

    def encode(self, x):
        mu, sigma, h, _g = self.encoder(x)
        return torch.cat([mu, sigma, h], dim=-1)

    def decode(self, tokens):
        b = tokens.shape[0]
        mu, sigma, h = tokens[..., :2], tokens[..., 2:4], tokens[..., 4:]
        xy = self.xy.expand(b, -1, -1)
        out, _ = self.decoder(mu, sigma, h, xy)
        n = self.cfg.res
        return out.transpose(1, 2).reshape(b, self.cfg.in_ch, n, n)

    def forward(self, x):
        mu, sigma, h, gate = self.encoder(x)
        b = x.shape[0]
        xy = self.xy.expand(b, -1, -1)
        out, attn = self.decoder(mu, sigma, h, xy)
        n = self.cfg.res
        xhat = out.transpose(1, 2).reshape(b, self.cfg.in_ch, n, n)
        aux = {"mu": mu, "sigma": sigma, "h": h, "gate": gate, "attn": attn}
        return xhat, aux


# --------------------------------------------------------------------------
# 刚性 patch-AE 基线（8x8x10 = 640，T-Patch 风格）
# --------------------------------------------------------------------------
@dataclass
class PatchAECfg:
    res: int = 32
    in_ch: int = 4
    width: int = 48
    latent_ch: int = 10   # 8x8x10 = 640
    grid: int = 8


class PatchLatentAE(nn.Module):
    """conv encoder 4x32x32 -> 8x8x10=640；conv decoder 重建 4x32x32（刚性网格）。"""

    def __init__(self, cfg: PatchAECfg):
        super().__init__()
        self.cfg = cfg
        w = cfg.width
        assert cfg.grid * cfg.grid * cfg.latent_ch == 640
        self.enc = nn.Sequential(
            nn.Conv2d(cfg.in_ch, w, 4, 2, 1), _gn(w), nn.SiLU(),        # 16
            nn.Conv2d(w, w * 2, 4, 2, 1), _gn(w * 2), nn.SiLU(),         # 8
            nn.Conv2d(w * 2, cfg.latent_ch, 3, 1, 1),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(cfg.latent_ch, w * 2, 4, 2, 1), _gn(w * 2), nn.SiLU(),  # 16
            nn.ConvTranspose2d(w * 2, w, 4, 2, 1), _gn(w), nn.SiLU(),                   # 32
            nn.Conv2d(w, cfg.in_ch, 3, 1, 1),
        )

    @property
    def n_tokens(self):
        return int(self.cfg.grid * self.cfg.grid)

    @property
    def latent_ch(self):
        return int(self.cfg.latent_ch)

    def encode(self, x):
        b = x.shape[0]
        z = self.enc(x)                                   # (B,10,8,8)
        return z.reshape(b, self.cfg.latent_ch, -1).transpose(1, 2)  # (B,64,10)

    def decode(self, tokens):
        b = tokens.shape[0]
        g = self.cfg.grid
        z = tokens.transpose(1, 2).reshape(b, self.cfg.latent_ch, g, g)
        return self.dec(z)

    def forward(self, x):
        return self.decode(self.encode(x)), {}


def count_params(m):
    return sum(p.numel() for p in m.parameters())
