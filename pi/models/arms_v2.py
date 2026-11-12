"""v2 三臂生成骨干：DiT / MMDiT / π，统一在 VAE 潜空间 patch token 上做流匹配。

背景（见 docs/07_π架构v2规格书.md）
---------------------------------
v2 设定：**冻结共享 VAE 解码器 + 冻结共享文本编码器**，只换生成骨干，
在 500 张真实写真上比较"骨架"优劣。所有臂的输入输出都是同一潜空间：

    x: (B, N, token_dim)   潜 token（VAE patch），N=64、token_dim=64（256² 图，8× 下采样，patch=4）
    text_emb: (B, L, text_dim)  冻结 CLIP 文本嵌入（B, L, 768）
    t: (B,)

三臂
----
- DiTBackbone   : 自注意力 + **对文本的交叉注意力**（PixArt 式），最普通的强基线。
- MMDiTBackbone : 文本 token 与图像 token **联合注意力**（沿用 pi/models/dit.py 的 Block）。
- PiBackbone    : 在 DiT 骨架上加三处"承重原创"——
     ① 几何感知注意力：自注意力 logit 上加  −½·‖μ_i−μ_j‖²/(σ_i²+σ_j²) 的局部性偏置；
     ② 文本=算子：文本池化 → 每层 FiLM(scale/shift) + 共享低秩变换 A(c)=UVᵀ，作用于 token；
     ③ 共享概念隶属头 g_c：池化特征 → C 个概念概率，供课程加权 / 对比 / 可训练求交共用。

所有臂接口一致：forward(x, t, text_emb, text_mask=None, return_aux=False) -> v 或 (v, aux)。
这样训练脚本可以完全复用，唯一变量就是 `arm`。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from pi.models.dit import Block as _JointBlock, TimestepEmbedder, modulate


# ----------------------------------------------------------------------------
# 配置
# ----------------------------------------------------------------------------
@dataclass
class ArmConfig:
    n_tokens: int = 64          # 潜 token 数（8×8）
    token_dim: int = 64         # 每个 token 的维度（VAE patch 4×4×4）
    text_dim: int = 768         # 冻结文本编码器输出宽度（CLIP-L/14）
    text_len: int = 16          # 文本 token 数（冒烟用小值；真实用 77）
    width: int = 256
    depth: int = 6
    heads: int = 4
    mlp_ratio: float = 4.0
    n_concepts: int = 8         # g_c 的概念数
    rank: int = 8               # 文本算子的低秩秩
    op_hidden: int = 256        # 算子头瓶颈宽度
    dropout: float = 0.0

    def __post_init__(self):
        # 保证 width 能被 heads 整除（否则 reshape 报错；param-match 搜出的宽度尤其需要）
        if self.width % self.heads != 0:
            for h in range(self.heads, 0, -1):
                if self.width % h == 0:
                    self.heads = h
                    break


# ----------------------------------------------------------------------------
# 基础组件
# ----------------------------------------------------------------------------
class SelfAttn(nn.Module):
    """多头自注意力，可选加性偏置 bias（几何局部性），shape 可广播到 (B,heads,N,N)。"""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)

    def forward(self, x, bias: torch.Tensor | None = None):
        b, n, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, n, self.h, c // self.h).transpose(1, 2)
        k = k.view(b, n, self.h, c // self.h).transpose(1, 2)
        v = v.view(b, n, self.h, c // self.h).transpose(1, 2)
        mask = None if bias is None else bias.to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class CrossAttn(nn.Module):
    """多头交叉注意力：query 来自 x，key/value 来自 context（文本 token）。"""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.h = heads
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, width * 2)
        self.proj = nn.Linear(width, width)

    def forward(self, x, ctx):
        b, n, c = x.shape
        m = ctx.shape[1]
        q = self.q(x).view(b, n, self.h, c // self.h).transpose(1, 2)
        k, v = self.kv(ctx).chunk(2, dim=-1)
        k = k.view(b, m, self.h, c // self.h).transpose(1, 2)
        v = v.view(b, m, self.h, c // self.h).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


def _grid_coords(n: int) -> torch.Tensor:
    """给 N 个 token 生成近似 2D 坐标（假设 N 是完全平方，否则退回一条线）。"""
    g = int(round(math.sqrt(n)))
    if g * g == n:
        ys, xs = torch.meshgrid(
            torch.linspace(-1, 1, g), torch.linspace(-1, 1, g), indexing="ij"
        )
        return torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)  # (N,2)
    return torch.stack([torch.linspace(-1, 1, n), torch.zeros(n)], dim=-1)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return x.mean(dim=1)
    m = mask[..., None].to(x.dtype)
    return (x * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)


# ----------------------------------------------------------------------------
# 臂 1：DiT（自注意力 + 文本交叉注意力）
# ----------------------------------------------------------------------------
class DiTBlock(nn.Module):
    def __init__(self, cfg: ArmConfig):
        super().__init__()
        w = cfg.width
        self.n1 = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        self.self_attn = SelfAttn(w, cfg.heads)
        self.nx = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        self.cross_attn = CrossAttn(w, cfg.heads)
        self.n2 = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        h = int(w * cfg.mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(w, h), nn.GELU(approximate="tanh"), nn.Linear(h, w))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(w, 6 * w))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)
        self.dropout = float(getattr(cfg, "dropout", 0.0))

    def forward(self, x, c, ctx):
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        a = self.self_attn(modulate(self.n1(x), s1, sc1))
        x = x + g1[:, None] * F.dropout(a, p=self.dropout, training=self.training)
        x = x + self.cross_attn(self.nx(x), ctx)
        m = self.mlp(modulate(self.n2(x), s2, sc2))
        x = x + g2[:, None] * F.dropout(m, p=self.dropout, training=self.training)
        return x


class DiTBackbone(nn.Module):
    def __init__(self, cfg: ArmConfig):
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.token_dim, cfg.width)
        self.pos = nn.Parameter(torch.randn(1, cfg.n_tokens, cfg.width) * 0.02)
        self.text_proj = nn.Linear(cfg.text_dim, cfg.width)
        self.t_embed = TimestepEmbedder(cfg.width)
        self.blocks = nn.ModuleList([DiTBlock(cfg) for _ in range(cfg.depth)])
        self.norm_out = nn.LayerNorm(cfg.width, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(cfg.width, 2 * cfg.width))
        self.out = nn.Linear(cfg.width, cfg.token_dim)
        nn.init.zeros_(self.ada_out[1].weight); nn.init.zeros_(self.ada_out[1].bias)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, t, text_emb, text_mask=None, return_aux=False):
        ctx = self.text_proj(text_emb)
        h = self.in_proj(x) + self.pos
        c = self.t_embed(t)
        for blk in self.blocks:
            h = blk(h, c, ctx)
        s, sc = self.ada_out(c).chunk(2, dim=-1)
        v = self.out(modulate(self.norm_out(h), s, sc))
        return (v, {}) if return_aux else v


# ----------------------------------------------------------------------------
# 臂 2：MMDiT（文本 + 图像 token 联合注意力）
# ----------------------------------------------------------------------------
class MMDiTBackbone(nn.Module):
    def __init__(self, cfg: ArmConfig):
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.token_dim, cfg.width)
        self.pos = nn.Parameter(torch.randn(1, cfg.n_tokens, cfg.width) * 0.02)
        self.text_proj = nn.Linear(cfg.text_dim, cfg.width)
        self.t_embed = TimestepEmbedder(cfg.width)
        self.blocks = nn.ModuleList([_JointBlock(_block_cfg(cfg)) for _ in range(cfg.depth)])
        self.norm_out = nn.LayerNorm(cfg.width, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(cfg.width, 2 * cfg.width))
        self.out = nn.Linear(cfg.width, cfg.token_dim)
        nn.init.zeros_(self.ada_out[1].weight); nn.init.zeros_(self.ada_out[1].bias)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, t, text_emb, text_mask=None, return_aux=False):
        te = self.text_proj(text_emb)                 # (B,L,W)
        h = self.in_proj(x) + self.pos                # (B,N,W)
        h = torch.cat([te, h], dim=1)                 # (B,L+N,W)
        c = self.t_embed(t)
        for blk in self.blocks:
            h = blk(h, c)
        s, sc = self.ada_out(c).chunk(2, dim=-1)
        h = modulate(self.norm_out(h), s, sc)
        v = self.out(h[:, te.shape[1]:])              # 只取图像 token 部分
        return (v, {}) if return_aux else v


def _block_cfg(cfg: ArmConfig):
    """把 ArmConfig 适配成 pi.models.dit.DiTConfig（只为复用其 Block）。"""
    from pi.models.dit import DiTConfig
    return DiTConfig(width=cfg.width, depth=cfg.depth, heads=cfg.heads,
                     mlp_ratio=cfg.mlp_ratio, n_slots=cfg.n_tokens,
                     prim_dim=cfg.token_dim, text_len=cfg.text_len,
                     text_width=cfg.text_dim, text_depth=1, vocab_size=1,
                     dropout=cfg.dropout)


# ----------------------------------------------------------------------------
# 臂 3：π（几何注意力 + 文本算子 + 共享概念头 g_c）
# ----------------------------------------------------------------------------
class OperatorHead(nn.Module):
    """文本 → 算子。输出：每层 FiLM(scale,shift) + 共享低秩变换 A(c)=U Vᵀ。"""

    def __init__(self, cfg: ArmConfig):
        super().__init__()
        self.cfg = cfg
        d, r, L = cfg.width, cfg.rank, cfg.depth
        self.net = nn.Sequential(nn.Linear(cfg.text_dim, cfg.op_hidden), nn.SiLU())
        self.film = nn.Linear(cfg.op_hidden, L * 2 * d)
        self.lowrank = nn.Linear(cfg.op_hidden, 2 * d * r)   # 共享 U,V
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        # 注意：低秩算子 A(c)=U Vᵀ 若把 U、V 都初始化为 0，则 ∂L/∂U、∂L/∂V 恒为 0（双线性死锁，
        # 永远不会学习）。必须打破对称：小随机初始化，delta 仍很小、初始近似恒等。
        nn.init.normal_(self.lowrank.weight, std=0.02)
        nn.init.zeros_(self.lowrank.bias)

    def forward(self, text_pool):
        h = self.net(text_pool)
        b = h.shape[0]
        d, r, L = self.cfg.width, self.cfg.rank, self.cfg.depth
        film = self.film(h).view(b, L, 2, d)             # 每层 (scale,shift)
        uv = self.lowrank(h).view(b, 2, d, r)            # U(d,r), V(d,r)
        return film, uv[:, 0], uv[:, 1]


class ConceptHead(nn.Module):
    """共享概念隶属头 g_c(π)：池化 token → C 个概念概率（用于加权/对比/求交）。"""

    def __init__(self, width: int, n_concepts: int):
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.fc = nn.Linear(width, n_concepts)

    def forward(self, tokens):
        return torch.sigmoid(self.fc(self.norm(tokens.mean(dim=1))))  # (B,C)


class PiBlock(nn.Module):
    def __init__(self, cfg: ArmConfig):
        super().__init__()
        w = cfg.width
        self.n1 = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        self.self_attn = SelfAttn(w, cfg.heads)          # ① 加几何偏置
        self.n2 = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        h = int(w * cfg.mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(w, h), nn.GELU(approximate="tanh"), nn.Linear(h, w))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(w, 6 * w))
        nn.init.zeros_(self.ada[1].weight); nn.init.zeros_(self.ada[1].bias)
        self.dropout = float(getattr(cfg, "dropout", 0.0))

    def forward(self, x, c, bias, film_ss, U, V):
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        a = self.self_attn(modulate(self.n1(x), s1, sc1), bias=bias)   # ① 几何感知
        x = x + g1[:, None] * F.dropout(a, p=self.dropout, training=self.training)
        # ② 文本=算子：FiLM + 共享低秩变换
        scale, shift = film_ss[:, 0], film_ss[:, 1]
        x = x * (1 + scale[:, None]) + shift[:, None]
        x = x + (x @ U) @ V.transpose(-1, -2)
        m = self.mlp(modulate(self.n2(x), s2, sc2))
        x = x + g2[:, None] * F.dropout(m, p=self.dropout, training=self.training)
        return x


class PiBackbone(nn.Module):
    def __init__(self, cfg: ArmConfig):
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.token_dim, cfg.width)
        self.register_buffer("coords", _grid_coords(cfg.n_tokens)[None], persistent=False)  # (1,N,2)
        # 初始 σ 取较大值、并给偏置一个小的可学习缩放，避免初始化时局部性过强（曾致注意力锁死最近邻）
        self.log_sigma = nn.Parameter(torch.full((cfg.n_tokens, 2), math.log(0.5)))
        self.bias_scale = nn.Parameter(torch.tensor(0.1))
        self.text_proj = nn.Linear(cfg.text_dim, cfg.width)
        self.t_embed = TimestepEmbedder(cfg.width)
        self.operator = OperatorHead(cfg)
        self.blocks = nn.ModuleList([PiBlock(cfg) for _ in range(cfg.depth)])
        self.norm_out = nn.LayerNorm(cfg.width, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(cfg.width, 2 * cfg.width))
        self.out = nn.Linear(cfg.width, cfg.token_dim)
        self.concept = ConceptHead(cfg.width, cfg.n_concepts)
        nn.init.zeros_(self.ada_out[1].weight); nn.init.zeros_(self.ada_out[1].bias)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def geometry_bias(self) -> torch.Tensor:
        """①  −½·‖μ_i−μ_j‖² / (σ_i²+σ_j²)  →  (1,1,N,N)。"""
        mu = self.coords                               # (1,N,2)
        d2 = ((mu[:, :, None, :] - mu[:, None, :, :]) ** 2).sum(-1)   # (1,N,N)
        sig = self.log_sigma.exp().mean(-1).clamp(0.05, 2.0)          # (N,)
        denom = (sig[:, None] ** 2 + sig[None, :] ** 2).clamp_min(1e-3)  # (N,N)
        bias = -0.5 * d2 / denom[None]                 # (1,N,N)
        return (bias * self.bias_scale)[:, None]        # (1,1,N,N)，bias_scale 可学习、初值 0.1（弱局部性）

    def forward(self, x, t, text_emb, text_mask=None, return_aux=False):
        h = self.in_proj(x)                            # (B,N,W)
        c = self.t_embed(t)
        bias = self.geometry_bias()
        text_pool = _masked_mean(text_emb, text_mask)  # (B,text_dim)
        film, U, V = self.operator(text_pool)          # film (B,L,2,W), U/V (B,W,r)
        for i, blk in enumerate(self.blocks):
            h = blk(h, c, bias, film[:, i], U, V)
        s, sc = self.ada_out(c).chunk(2, dim=-1)
        h = modulate(self.norm_out(h), s, sc)
        v = self.out(h)
        if return_aux:
            g = self.concept(h)                        # (B,C)
            return v, {"g": g, "tokens": h}
        return v


# ----------------------------------------------------------------------------
# 工厂
# ----------------------------------------------------------------------------
_ARMS = {"dit": DiTBackbone, "mmdit": MMDiTBackbone, "pi": PiBackbone}


def build_arm(name: str, cfg: ArmConfig) -> nn.Module:
    if name not in _ARMS:
        raise ValueError(f"unknown arm {name!r}; choose from {list(_ARMS)}")
    return _ARMS[name](cfg)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
