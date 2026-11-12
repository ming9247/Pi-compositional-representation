"""T-1D 主流基线：TiTok 式 1D tokenizer（卷积 patch 编码 → 64 个可学习 query 交叉注意力压缩）。

容量口径与 T-Patch 主基线一致：64 token × latent_ch(=10) 维 = 640 潜维。
接口与 :class:`pi.models.patch_ae.PatchAE` **完全兼容**：
  · ``encode(x) -> (B, n_tokens, latent_ch)``   （n_tokens = grid_h*grid_w = 64，定长 1D token）
  · ``decode(tokens) -> (B, 3, H, W)``            （内部 sigmoid，值域 [0,1]）
  · ``forward(x) == decode(encode(x))``

结构（TiTok 式）：
  卷积 stem 64→32→16→8（通道 w / 2w / 4w）展平成 64 个 patch token
  → 2 层 TransformerEncoder(d_model=4w, heads=4) 做全局建模
  → num_queries(=64) 个可学习 query 做 Perceiver 式交叉注意力 → 线性投影到 latent_ch
  解码：Linear(latent_ch→4w) + 可学习位置嵌入 → 2 层 TransformerDecoder(self-attn)
  → reshape 8×8×4w → 对称 ConvTranspose 8→16→32→64（通道 4w→2w→w[→w]）+ conv3x3→3。
潜维很小（latent_ch=10），Transformer 只在 64 个 token 上跑，显存友好。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class T1DConfig:
    grid_h: int = 8
    grid_w: int = 8
    latent_ch: int = 10
    width: int = 64            # stem 基础通道；d_model = 4*width = 256
    image_size: int = 64
    in_ch: int = 3
    n_layers: int = 2          # encoder / decoder 各 2 层
    n_heads: int = 4


def _gn(c):
    g = 8 if c % 8 == 0 else 1
    return nn.GroupNorm(g, c)


class T1DAE(nn.Module):
    def __init__(self, cfg: T1DConfig):
        super().__init__()
        self.cfg = cfg
        self.gh = int(cfg.grid_h)
        self.gw = int(cfg.grid_w)
        self.n_tokens = self.gh * self.gw          # 64
        self.latent_ch = int(cfg.latent_ch)
        w = int(cfg.width)
        d = w * 4                                   # d_model = 256
        if cfg.in_ch != 3:
            raise ValueError("T1D 目前按 RGB 设计（in_ch=3）")
        if cfg.image_size != 64:
            raise ValueError("T1D stem 假定输入 64×64（用 3 次 stride2 下采样到 8×8）")

        # ---- 卷积 stem：64 -> 32 -> 16 -> 8 ----
        self.stem = nn.Sequential(
            nn.Conv2d(cfg.in_ch, w, 4, 2, 1), _gn(w), nn.SiLU(),        # 64->32
            nn.Conv2d(w, w * 2, 4, 2, 1), _gn(w * 2), nn.SiLU(),        # 32->16
            nn.Conv2d(w * 2, w * 4, 4, 2, 1), _gn(w * 4), nn.SiLU(),    # 16->8
        )
        n_patch = (cfg.image_size // 8) ** 2         # 8*8 = 64 个 patch token

        # ---- 编码器全局建模 ----
        self.patch_pos = nn.Parameter(torch.zeros(1, n_patch, d))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.n_heads, dim_feedforward=d * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers)
        self.enc_norm = nn.LayerNorm(d)

        # ---- Perceiver 式可学习 query 交叉注意力压缩 ----
        self.queries = nn.Parameter(torch.randn(1, self.n_tokens, d) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=0.0, batch_first=True)
        self.cross_norm_q = nn.LayerNorm(d)
        self.cross_norm_kv = nn.LayerNorm(d)
        cross_ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d))
        self.cross_ff = cross_ff
        self.to_latent = nn.Linear(d, self.latent_ch)   # (B,64,d) -> (B,64,latent_ch)

        # ---- 解码器 ----
        self.from_latent = nn.Linear(self.latent_ch, d)
        self.dec_pos = nn.Parameter(torch.zeros(1, self.n_tokens, d))
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d, nhead=cfg.n_heads, dim_feedforward=d * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.decoder_tf = nn.TransformerDecoder(dec_layer, num_layers=cfg.n_layers)

        # 8×8 → 16 → 32 → 64，通道 4w → 2w → w → w
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(w * 4, w * 2, 4, 2, 1), _gn(w * 2), nn.SiLU(),   # 8->16
            nn.ConvTranspose2d(w * 2, w, 4, 2, 1), _gn(w), nn.SiLU(),          # 16->32
            nn.ConvTranspose2d(w, w, 4, 2, 1), _gn(w), nn.SiLU(),              # 32->64
            nn.Conv2d(w, cfg.in_ch, 3, 1, 1),                                  # ->3
        )

    # ------------------------------------------------------------------
    @property
    def n_patches(self) -> int:
        return self.cfg.image_size // 8 * (self.cfg.image_size // 8)

    def encode(self, x):
        """x: (B,3,64,64) in [0,1] -> tokens (B, n_tokens, latent_ch)."""
        b = x.shape[0]
        h = self.stem(x)                                    # (B,d,8,8)
        t = h.flatten(2).transpose(1, 2)                    # (B,64,d)
        t = t + self.patch_pos
        t = self.enc_norm(self.encoder(t))                  # (B,64,d)
        q = self.queries.expand(b, -1, -1)                  # (B,64,d)
        kv = self.cross_norm_kv(t)
        a, _ = self.cross_attn(self.cross_norm_q(q), kv, kv)  # (B,64,d)
        q = q + a
        q = q + self.cross_ff(q)
        return self.to_latent(q)                            # (B,64,latent_ch)

    def decode(self, tokens):
        """tokens: (B, n_tokens, latent_ch) -> (B,3,64,64) in [0,1]."""
        b, n, c = tokens.shape
        if n != self.n_tokens:
            raise ValueError(f"decode 期望 {self.n_tokens} 个 token，实得 {n}")
        d = self.from_latent(tokens)                        # (B,64,d)
        d = d + self.dec_pos
        # self-attn：以自身作为 memory 走 TransformerDecoder
        d = self.decoder_tf(d, d)                           # (B,64,d)
        z = d.transpose(1, 2).reshape(b, -1, self.gh, self.gw)   # (B,d,8,8)
        return torch.sigmoid(self.dec_conv(z))

    def forward(self, x):
        return self.decode(self.encode(x))
