"""MMDiT-Micro：把"图像函数 π 的基元集合"当成 token 序列来生成。

序列 = [文本 token ; 基元 token]
基元 token = (μ_k, σ_k, h_k) 拼成的向量，经线性投影后进入 Transformer。
槽位身份（不是内容）通过可学习的槽位嵌入注入，这样模型不会从位置编码里
偷看到几何信息——几何本身也是被生成的对象。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DiTConfig:
    width: int = 256
    depth: int = 8
    heads: int = 4
    mlp_ratio: float = 4.0
    n_slots: int = 32          # K_max
    prim_dim: int = 20         # μ(2) + σ(2) + h(16)
    text_len: int = 24
    text_width: int = 192
    text_depth: int = 3
    vocab_size: int = 256
    # 可选 dropout（仅作用于 Block 内 attn / mlp 的输出）。
    # 默认 0.0 → F.dropout(p=0) 原样返回，**严格等价旧行为**，旧 ckpt 仍可加载。
    dropout: float = 0.0


def modulate(x, shift, scale):
    """x: (B,N,W)，shift/scale: (B,W) → 广播到序列维。"""
    return x * (1 + scale[:, None]) + shift[:, None]


class TimestepEmbedder(nn.Module):
    def __init__(self, width: int, freq_dim: int = 128):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, width), nn.SiLU(), nn.Linear(width, width))

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t):
        return self.mlp(self.timestep_embedding(t, self.freq_dim))


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, n, self.h, c // self.h).transpose(1, 2)
        k = k.view(b, n, self.h, c // self.h).transpose(1, 2)
        v = v.view(b, n, self.h, c // self.h).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class Block(nn.Module):
    """adaLN-Zero + 联合注意力（文本与基元 token 在同一序列里）。"""

    def __init__(self, cfg: DiTConfig):
        super().__init__()
        w = cfg.width
        self.n1 = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(w, cfg.heads)
        self.n2 = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        h = int(w * cfg.mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(w, h), nn.GELU(approximate="tanh"), nn.Linear(h, w))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(w, 6 * w))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)
        # getattr 兜底：兼容任何缺 dropout 字段的旧 cfg 对象（默认 0.0）
        self.dropout = float(getattr(cfg, "dropout", 0.0))

    def forward(self, x, c):
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        a = self.attn(modulate(self.n1(x), s1, sc1))
        a = F.dropout(a, p=self.dropout, training=self.training)
        x = x + g1[:, None] * a
        m = self.mlp(modulate(self.n2(x), s2, sc2))
        m = F.dropout(m, p=self.dropout, training=self.training)
        x = x + g2[:, None] * m
        return x


class MMDiTMicro(nn.Module):
    def __init__(self, cfg: DiTConfig, text_encoder=None):
        super().__init__()
        self.cfg = cfg
        self.text_encoder = text_encoder
        self.in_proj = nn.Linear(cfg.prim_dim, cfg.width)
        self.slot_emb = nn.Parameter(torch.randn(cfg.n_slots, cfg.width) * 0.02)
        self.text_proj = nn.Linear(cfg.text_width, cfg.width)
        self.t_embed = TimestepEmbedder(cfg.width)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.depth)])
        self.norm_out = nn.LayerNorm(cfg.width, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(cfg.width, 2 * cfg.width))
        self.out = nn.Linear(cfg.width, cfg.prim_dim)
        nn.init.zeros_(self.ada_out[1].weight)
        nn.init.zeros_(self.ada_out[1].bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z, t, text_ids=None, text_mask=None, text_emb=None):
        """z: (B, K, prim_dim)  t: (B,)  text_ids: (B, L)

        返回速度场 v: (B, K, prim_dim)
        """
        if text_emb is None:
            text_emb = self.text_encoder(text_ids, text_mask)
        te = self.text_proj(text_emb)                       # (B,L,W)

        k = z.shape[1]
        x = self.in_proj(z) + self.slot_emb[None, :k]      # (B,K,W)
        x = torch.cat([te, x], dim=1)                       # (B,L+K,W)

        c = self.t_embed(t)                                 # (B,W)
        for blk in self.blocks:
            x = blk(x, c)
        s, sc = self.ada_out(c).chunk(2, dim=-1)
        x = modulate(self.norm_out(x), s, sc)
        v = self.out(x[:, te.shape[1]:])                    # 只取基元部分
        return v

    def forward_multi(self, z, t, cond_embs, weights=None):
        """多条件求交（Composable Diffusion 风格）：速度场按权重线性相加。

        cond_embs: list of (B,L,W) 文本嵌入
        """
        if weights is None:
            weights = [1.0] * len(cond_embs)
        v = None
        for emb, w in zip(cond_embs, weights):
            vi = self.forward(z, t, text_emb=emb) * w
            v = vi if v is None else v + vi
        return v
