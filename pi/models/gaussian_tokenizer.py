"""T-Func v2: Gaussian primitive tokenizer for 256×256 images (C2 reconstruction-only).

Image -> K primitives {mu, sigma, alpha, h}; differentiable 2D Gaussian splatting to a
feature map; convolutional decoder -> RGB. No encoder skip, no VAE prior.

This is the C2 candidate of docs/43 §6 / docs/49: a *function-primitive* representation
at a fixed content-dimension budget K×d.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class GaussTokenConfig:
    image_size: int = 256
    in_ch: int = 3
    n_primitives: int = 256       # K
    feat_dim: int = 11            # h dim (content); total d = feat_dim + 5
    enc_width: int = 64           # base channels of conv stem
    enc_grid: int = 16            # encoder feature-map resolution (16 or 32)
    enc_blocks: int = 2           # residual blocks at enc_grid
    splat_grid: int = 16          # R (feature map resolution before decoder)
    dec_width: int = 128
    dec_blocks: int = 2
    prior_width: float = 0.12     # anchor prior width (normalized coords)
    comp_temp: float = 0.10       # competition softmax temperature
    sigma_min: float = 0.015
    sigma_max: float = 0.50

    @property
    def latent_dim(self) -> int:
        return int(self.n_primitives) * (int(self.feat_dim) + 5)

    @property
    def content_dim(self) -> int:
        return int(self.n_primitives) * int(self.feat_dim)

    @property
    def geom_dim(self) -> int:
        return int(self.n_primitives) * 5      # mu(2)+sigma(2)+alpha(1)


def _gn(c: int) -> nn.GroupNorm:
    g = 8 if c % 8 == 0 else 1
    return nn.GroupNorm(g, c)


def _grid_coords(g: int) -> torch.Tensor:
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, g), torch.linspace(-1, 1, g), indexing="xy"
    )
    return torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)   # (g*g,2) x=col,y=row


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


# ---------------------------------------------------------------------------
# Encoder: image -> K slots -> primitives
# ---------------------------------------------------------------------------
class PrimitiveEncoder(nn.Module):
    def __init__(self, cfg: GaussTokenConfig):
        super().__init__()
        self.cfg = cfg
        w = cfg.enc_width
        # dynamic stride-2 stem: image 256 -> enc_grid (16 => 4 levels, 32 => 3 levels)
        n_levels = int(round(math.log2(cfg.image_size // cfg.enc_grid)))
        chans = []
        cin, cout = cfg.in_ch, w
        for _ in range(n_levels):
            chans.append(cout)
            cin, cout = cout, min(cout * 2, w * 4)
        stem = []
        cin = cfg.in_ch
        for co in chans:
            stem += [nn.Conv2d(cin, co, 4, 2, 1), _gn(co), nn.SiLU()]
            cin = co
        self.stem = nn.Sequential(*stem)
        c = chans[-1]
        self.blocks = nn.ModuleList([_ResBlock(c) for _ in range(cfg.enc_blocks)])
        self.norm = _gn(c)
        self.slots = nn.Parameter(torch.randn(cfg.n_primitives, c) * 0.5)

        g = cfg.enc_grid
        self.g = g
        anchors_all = _grid_coords(g)                                  # (G,2)
        # pick K anchors spread over the g*g grid (for K<=G*g)
        if cfg.n_primitives <= anchors_all.shape[0]:
            idx = torch.linspace(0, anchors_all.shape[0] - 1, cfg.n_primitives).round().long()
            anchors = anchors_all[idx]
        else:
            anchors = anchors_all[torch.randint(0, anchors_all.shape[0], (cfg.n_primitives,))]
        self.register_buffer("anchors", anchors)                       # (K,2)
        d2 = ((anchors_all[:, None, :] - anchors[None, :, :]) ** 2).sum(-1)   # (G,K)
        bias = -(d2 / (2 * cfg.prior_width ** 2)).T.contiguous()       # (K,G)
        self.attn_bias = nn.Parameter(bias)
        self.to_pos = nn.Linear(c, 2)
        self.to_scale = nn.Linear(c, 2)
        self.to_feat = nn.Sequential(nn.Linear(c, c), nn.SiLU(), nn.Linear(c, cfg.feat_dim))
        self.to_alpha = nn.Linear(c, 1)
        # geometry is anchored: each slot owns one grid cell; sigma learns its own scale.
        self.log_sigma = nn.Parameter(torch.full((cfg.n_primitives, 2), math.log(0.08)))

    def forward(self, x):
        b = x.shape[0]
        cfg = self.cfg
        f = self.stem(x)
        for blk in self.blocks:
            f = blk(f)
        f = self.norm(f)
        f = f.flatten(2).transpose(1, 2)                               # (B,G,C)
        q = self.slots[None].expand(b, -1, -1)                         # (B,K,C)
        logits = torch.einsum("bkc,bgc->bkg", q, f) / (f.shape[-1] ** 0.5)
        logits = logits + self.attn_bias[None]
        a_space = torch.softmax(logits, dim=-1)                        # per-slot over space
        a_comp = torch.softmax(a_space / cfg.comp_temp, dim=1)         # competition over slots
        attn = a_comp / a_comp.sum(-1, keepdim=True).clamp_min(1e-8)   # per-space over slots
        feat = torch.einsum("bkg,bgc->bkc", attn, f)                   # (B,K,C)
        h = self.to_feat(feat)
        alpha = torch.sigmoid(self.to_alpha(feat).squeeze(-1) + 2.0)   # ~0.88 init
        # anchored geometry: mu = anchor + small bounded refinement; sigma = learned per-slot
        mu = self.anchors[None] + torch.tanh(self.to_pos(feat)) * 0.06
        sigma = torch.exp(self.log_sigma[None] + torch.tanh(self.to_scale(feat)) * 0.3)
        sigma = sigma.clamp(cfg.sigma_min, cfg.sigma_max)
        return mu, sigma, h, alpha


# ---------------------------------------------------------------------------
# Decoder: primitives -> splatted feature map -> RGB
# ---------------------------------------------------------------------------
class PrimitiveDecoder(nn.Module):
    def __init__(self, cfg: GaussTokenConfig):
        super().__init__()
        self.cfg = cfg
        dw = cfg.dec_width
        d = cfg.feat_dim
        R = cfg.splat_grid
        self.in_conv = nn.Sequential(nn.Conv2d(d + 1, dw, 3, 1, 1), _gn(dw), nn.SiLU())
        self.blocks = nn.ModuleList([_ResBlock(dw) for _ in range(cfg.dec_blocks)])
        # R -> 2R -> 4R -> ... -> image_size
        ups = []
        c = dw
        cur = R
        while cur * 2 <= cfg.image_size:
            nxt = c if cur * 2 < cfg.image_size else max(c // 2, 32)
            ups.append(nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(c, nxt, 3, 1, 1), _gn(nxt), nn.SiLU(),
                _ResBlock(nxt),
            ))
            c = nxt
            cur *= 2
        self.ups = nn.Sequential(*ups)
        self.out = nn.Sequential(nn.Conv2d(c, 32, 3, 1, 1), nn.SiLU(), nn.Conv2d(32, cfg.in_ch, 3, 1, 1))

    def splat(self, mu, sigma, h, alpha):
        """mu/sigma (B,K,2), h (B,K,d), alpha (B,K) -> (B,d+1,R,R)."""
        cfg = self.cfg
        b, k, _ = mu.shape
        R = cfg.splat_grid
        grid = _grid_coords(R).to(mu.device)                            # (P,2)
        P = grid.shape[0]
        out = mu.new_zeros(b, P, h.shape[-1])
        denom = mu.new_zeros(b, P)
        # chunk over pixels to bound memory (P*K can be large)
        chunk = max(256, min(P, 2048))
        for s in range(0, P, chunk):
            g = grid[s:s + chunk]                                       # (p,2)
            dx = (g[None, :, None, 0] - mu[:, None, :, 0]) / sigma[:, None, :, 0].clamp_min(1e-4)
            dy = (g[None, :, None, 1] - mu[:, None, :, 1]) / sigma[:, None, :, 1].clamp_min(1e-4)
            w = torch.exp(-0.5 * (dx * dx + dy * dy)) * alpha[:, None, :]   # (B,p,K)
            den = w.sum(-1) + 1e-6
            out[:, s:s + chunk] = torch.einsum("bpk,bkd->bpd", w, h) / den[..., None]
            denom[:, s:s + chunk] = den
        dens = torch.log1p(denom).reshape(b, 1, R, R)                   # (B,1,R,R)
        feat = out.transpose(1, 2).reshape(b, -1, R, R)
        return torch.cat([feat, dens], dim=1)

    def forward(self, mu, sigma, h, alpha):
        z = self.splat(mu, sigma, h, alpha)
        z = self.in_conv(z)
        for blk in self.blocks:
            z = blk(z)
        z = self.ups(z)
        return torch.sigmoid(self.out(z))


class GaussTokenizer(nn.Module):
    def __init__(self, cfg: GaussTokenConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = PrimitiveEncoder(cfg)
        self.decoder = PrimitiveDecoder(cfg)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, prims):
        mu, sigma, h, alpha = prims
        return self.decoder(mu, sigma, h, alpha)

    def forward(self, x):
        return self.decode(self.encode(x))


def gradient_loss(pred, target):
    def g(t):
        return t[..., :, 1:] - t[..., :, :-1], t[..., 1:, :] - t[..., :-1, :]
    px, py = g(pred)
    tx, ty = g(target)
    return (px - tx).abs().mean() + (py - ty).abs().mean()


@torch.no_grad()
def psnr_batch(pred, target):
    mse = F.mse_loss(pred, target).item()
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))
