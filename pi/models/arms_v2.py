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
    # --- π_v2（A 轮）开关：默认值等价 π 原版行为，改动全部可消融 ---
    pi_v2_mode: str = "cross"   # "cross"=π_v2a 每 block 加文本交叉注意力；"token_op"=π_v2b token 级算子
    v2_use_geo: bool = True     # ①几何局部性偏置
    v2_use_op: bool = True      # ②文本算子（π_v2a 保留池化 FiLM+低秩；π_v2b 用 token 级算子替代）
    v2_use_gc: bool = True      # ③概念头 g_c
    v2_n_op_query: int = 16     # π_v2b：token 级算子的可学习查询 token 数
    # --- B 轮：绝对位置 / 算子稳定化 / 几何封顶（默认关闭，严格向后兼容）---
    v2_pos: str = "none"        # "none" | "fourier"：Fourier 绝对位置编码
    v2_op_mode: str = "legacy"  # "legacy" | "bounded"：PiV2Block 的算子路径
    v2_geo_cap: bool = False    # True 时 geometry_bias 的 bias_scale/σ 有界
    grad_checkpoint: bool = False  # True 时对 block 循环用 activation checkpointing（省显存，默认关）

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
    """多头交叉注意力：query 来自 x，key/value 来自 context（文本 token）。

    ctx_mask: (B,L) bool，True=有效 token。为 None 时退化为旧行为（不做 key 屏蔽）。
    qwen15k 的 caption 平均只有 ~15 个有效 token（77 里 80% 是 padding），若不做屏蔽，
    padding 会分走大部分注意力质量（实测 block0 为 72%），文本条件被严重稀释。
    """

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.h = heads
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, width * 2)
        self.proj = nn.Linear(width, width)

    def forward(self, x, ctx, ctx_mask: torch.Tensor | None = None):
        b, n, c = x.shape
        m = ctx.shape[1]
        q = self.q(x).view(b, n, self.h, c // self.h).transpose(1, 2)
        k, v = self.kv(ctx).chunk(2, dim=-1)
        k = k.view(b, m, self.h, c // self.h).transpose(1, 2)
        v = v.view(b, m, self.h, c // self.h).transpose(1, 2)
        attn_mask = None
        if ctx_mask is not None:
            attn_mask = ctx_mask[:, None, None, :].expand(b, self.h, n, m)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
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


class FourierPosEmbed(nn.Module):
    """2D Fourier 绝对位置编码：(N,2) 网格坐标 → [0,1] → 8 个频带 sin/cos → MLP。

    每个坐标轴生成 sin(2^k·π·t)、cos(2^k·π·t)（k=0..7），两轴共 32 维特征，
    再经 Linear(32,width)→SiLU→Linear(width,width)。**末层零初始化**，因此训练起点
    严格等价于"无位置"，与 adaLN-Zero 的零初始化残差一致；v2_pos=="none" 时本模块
    不会被创建，旧 ckpt 的 state_dict 不变。
    """

    def __init__(self, n_tokens: int, width: int, n_bands: int = 8):
        super().__init__()
        self.n_bands = int(n_bands)
        self.register_buffer("coords", _grid_coords(n_tokens), persistent=False)  # (N,2)
        self.mlp = nn.Sequential(
            nn.Linear(4 * self.n_bands, width), nn.SiLU(), nn.Linear(width, width)
        )
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self) -> torch.Tensor:
        t = (self.coords + 1.0) * 0.5                          # (N,2) → [0,1]
        t = t.to(dtype=self.mlp[0].weight.dtype)
        freqs = (2.0 ** torch.arange(self.n_bands, device=t.device, dtype=t.dtype)) * math.pi
        feats = []
        for axis in range(2):
            a = t[:, axis:axis + 1] * freqs[None]              # (N,K)
            feats.extend([torch.sin(a), torch.cos(a)])
        z = torch.cat(feats, dim=-1)                           # (N,4K) = (N,32)
        return self.mlp(z).unsqueeze(0)                        # (1,N,W)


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

    def forward(self, x, c, ctx, ctx_mask=None):
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        a = self.self_attn(modulate(self.n1(x), s1, sc1))
        x = x + g1[:, None] * F.dropout(a, p=self.dropout, training=self.training)
        x = x + self.cross_attn(self.nx(x), ctx, ctx_mask=ctx_mask)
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
        use_ckpt = bool(getattr(self.cfg, "grad_checkpoint", False)) and self.training
        for blk in self.blocks:
            if use_ckpt:
                h = torch.utils.checkpoint.checkpoint(
                    blk, h, c, ctx, text_mask, use_reentrant=False)
            else:
                h = blk(h, c, ctx, ctx_mask=text_mask)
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
        self.pos_embed = (
            FourierPosEmbed(cfg.n_tokens, cfg.width)
            if str(getattr(cfg, "v2_pos", "none")) == "fourier"
            else None
        )                                             # v2_pos=="none" 时不创建任何模块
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
        if bool(getattr(self.cfg, "v2_geo_cap", False)):
            # 封顶：bias_scale∈(0,0.2)，σ∈[0.5,2.0]；防止自放大到最近邻注意力
            bias_scale = 0.2 * torch.sigmoid(self.bias_scale)
            sig = self.log_sigma.exp().mean(-1).clamp(0.5, 2.0)       # (N,)
        else:
            bias_scale = self.bias_scale
            sig = self.log_sigma.exp().mean(-1).clamp(0.05, 2.0)      # (N,)
        denom = (sig[:, None] ** 2 + sig[None, :] ** 2).clamp_min(1e-3)  # (N,N)
        bias = -0.5 * d2 / denom[None]                 # (1,N,N)
        return (bias * bias_scale)[:, None]            # (1,1,N,N)，bias_scale 可学习、初值 0.1（弱局部性）

    def forward(self, x, t, text_emb, text_mask=None, return_aux=False):
        h = self.in_proj(x)                            # (B,N,W)
        if self.pos_embed is not None:
            h = h + self.pos_embed()                   # 绝对位置：末层零初始化，起点不变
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
# 臂 3'：π_v2（A 轮修复版）——π_v2a(+文本交叉注意力) / π_v2b(token 级算子)
# ----------------------------------------------------------------------------
class TokenOperatorHead(nn.Module):
    """π_v2b：对 77 文本 token 做注意力聚合再生成每层 FiLM + 共享低秩 A=UVᵀ。

    与池化算子(OperatorHead)的区别：不先平均成 1 个向量，而用可学习"算子查询" token
    对文本序列做 cross-attention，保留词级信息，但保留"文本=算子"的原创路线。
    """

    def __init__(self, cfg: ArmConfig):
        super().__init__()
        self.cfg = cfg
        d, r = cfg.width, cfg.rank
        q = cfg.v2_n_op_query
        self.qn = q
        self.net = nn.Sequential(nn.Linear(cfg.text_dim, cfg.op_hidden), nn.SiLU())
        self.kv = nn.Linear(cfg.op_hidden, 2 * cfg.op_hidden)
        self.q = nn.Parameter(torch.randn(1, q, cfg.op_hidden) * 0.02)
        self.norm = nn.LayerNorm(cfg.op_hidden, eps=1e-6)
        self.heads = max(1, cfg.op_hidden // 64)
        self.proj1 = nn.Linear(q * cfg.op_hidden, cfg.op_hidden)
        self.film = nn.Linear(cfg.op_hidden, cfg.depth * 2 * d)
        self.lowrank = nn.Linear(cfg.op_hidden, 2 * d * r)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        # token 级算子经 LayerNorm+proj 后幅值比池化算子大 ~17×，若沿用 0.02 会在 12 层里
        # 指数放大（x = x + (x@U)@Vᵀ 逐层乘增益）致 loss 锁死在 ~2.0。改用与池化算子等效的
        # 小幅初始化（实测 U 幅值 ~0.01，与 OperatorHead 一致）。
        nn.init.normal_(self.lowrank.weight, std=0.0015); nn.init.zeros_(self.lowrank.bias)

    def forward(self, text_emb, text_mask=None):
        b, L, _ = text_emb.shape
        h = self.net(text_emb)                      # (B,L,H)
        k, v = self.kv(h).chunk(2, dim=-1)          # (B,L,H)
        hh = self.heads
        dh = self.cfg.op_hidden // hh
        q = self.q.expand(b, -1, -1).reshape(b, self.qn, hh, dh).transpose(1, 2)  # (B,hh,Q,dh)
        k = k.reshape(b, L, hh, dh).transpose(1, 2)
        v = v.reshape(b, L, hh, dh).transpose(1, 2)
        mask = None
        if text_mask is not None:
            # SDPA bool mask: True=保留
            mask = text_mask[:, None, None, :].expand(b, hh, self.qn, L)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)  # (B,hh,Q,dh)
        out = out.transpose(1, 2).reshape(b, self.qn, self.cfg.op_hidden)
        z = self.proj1(self.norm(out).reshape(b, -1))                  # (B,H)
        z = 0.1 * z                       # 抑制幅值：token 级聚合+LayerNorm 后的 z 比池化大得多
        film = self.film(z).view(b, self.cfg.depth, 2, self.cfg.width)
        # 有界 FiLM：防止 scale 学成 ≈−1 把残差流清零（会导致骨干梯度消失、loss 锁死 ~2.0）
        film = 0.5 * torch.tanh(film)
        uv = self.lowrank(z).view(b, 2, self.cfg.width, self.cfg.rank)
        return film, uv[:, 0], uv[:, 1]


class PiV2Block(nn.Module):
    def __init__(self, cfg: ArmConfig, *, cross: bool):
        super().__init__()
        w = cfg.width
        self.use_cross = cross
        self.op_mode = str(getattr(cfg, "v2_op_mode", "legacy"))
        self.n1 = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        self.self_attn = SelfAttn(w, cfg.heads)          # ① 几何偏置（可关）
        if cross:
            self.nx = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
            self.cross_attn = CrossAttn(w, cfg.heads)    # π_v2a：文本交叉注意力
        self.n2 = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        h = int(w * cfg.mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(w, h), nn.GELU(approximate="tanh"), nn.Linear(h, w))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(w, 6 * w))
        nn.init.zeros_(self.ada[1].weight); nn.init.zeros_(self.ada[1].bias)
        self.dropout = float(getattr(cfg, "dropout", 0.0))
        if self.op_mode == "bounded":
            # LayerScale 门控零初始化：起点严格等价于"无算子"；LN 先归一化保住幅值。
            # 仅在 bounded 模式创建，legacy 的 state_dict 不新增任何 key。
            self.n1_op = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
            self.n2_op = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
            self.op_gate = nn.Parameter(torch.zeros(()))
            self.lr_gate = nn.Parameter(torch.zeros(()))

    def forward(self, x, c, bias, film_ss, U, V, ctx, use_op, ctx_mask=None):
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        a = self.self_attn(modulate(self.n1(x), s1, sc1), bias=bias)   # bias=None → 关几何
        x = x + g1[:, None] * F.dropout(a, p=self.dropout, training=self.training)
        if self.use_cross and ctx is not None:
            x = x + self.cross_attn(self.nx(x), ctx, ctx_mask=ctx_mask)
        if use_op and film_ss is not None:
            if self.op_mode == "bounded":
                scale, shift = film_ss[:, 0], film_ss[:, 1]
                # ① 有界 FiLM：先 LN 保幅值，0.5·tanh 保证 scale∈[-0.5,0.5]、shift∈[-0.5,0.5]，
                #    LayerScale 零初始化让起点为恒等（非扩张）。
                h = self.n1_op(x)
                x = x + self.op_gate * (
                    h * (1.0 + 0.5 * torch.tanh(scale)[:, None])
                    + 0.5 * torch.tanh(shift)[:, None]
                )
                # ② 低秩项：U/V 逐样本逐行归一化，再除逐样本 max(1, ||U||_F·||V||_F)，
                #    保证每个样本的谱范数 ≤ 1（非扩张），batch 之间不串扰。
                hn = self.n2_op(x)
                Uf = U / U.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                Vf = V / V.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                b = Uf.shape[0]
                denom = (
                    Uf.reshape(b, -1).norm(dim=1) * Vf.reshape(b, -1).norm(dim=1)
                ).clamp_min(1.0)
                x = x + self.lr_gate * (
                    ((hn @ Uf) @ Vf.transpose(-1, -2)) / denom[:, None, None]
                )
            else:
                # legacy 路径逐行保持原样（旧 ckpt 必须逐位复现，禁止改动）
                scale, shift = film_ss[:, 0], film_ss[:, 1]
                x = x * (1 + scale[:, None]) + shift[:, None]
                x = x + (x @ U) @ V.transpose(-1, -2)
        m = self.mlp(modulate(self.n2(x), s2, sc2))
        x = x + g2[:, None] * F.dropout(m, p=self.dropout, training=self.training)
        return x


class PiV2Backbone(nn.Module):
    """π 骨架修复版。pi_v2_mode="cross" → π_v2a；"token_op" → π_v2b。

    默认 v2_use_geo/op/gc=True 与 π 原版等同；A0 只加交叉注意力（其余不动）。
    """

    def __init__(self, cfg: ArmConfig):
        super().__init__()
        self.cfg = cfg
        self.mode = str(getattr(cfg, "pi_v2_mode", "cross"))
        cross = self.mode == "cross"
        self.in_proj = nn.Linear(cfg.token_dim, cfg.width)
        self.pos_embed = (
            FourierPosEmbed(cfg.n_tokens, cfg.width)
            if str(getattr(cfg, "v2_pos", "none")) == "fourier"
            else None
        )                                             # v2_pos=="none" 时不创建任何模块
        self.register_buffer("coords", _grid_coords(cfg.n_tokens)[None], persistent=False)
        self.log_sigma = nn.Parameter(torch.full((cfg.n_tokens, 2), math.log(0.5)))
        self.bias_scale = nn.Parameter(torch.tensor(0.1))
        self.text_proj = nn.Linear(cfg.text_dim, cfg.width)
        self.t_embed = TimestepEmbedder(cfg.width)
        self.operator = OperatorHead(cfg) if cross else TokenOperatorHead(cfg)
        self.blocks = nn.ModuleList([PiV2Block(cfg, cross=cross) for _ in range(cfg.depth)])
        self.norm_out = nn.LayerNorm(cfg.width, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(cfg.width, 2 * cfg.width))
        self.out = nn.Linear(cfg.width, cfg.token_dim)
        self.concept = ConceptHead(cfg.width, cfg.n_concepts) if bool(getattr(cfg, "v2_use_gc", True)) else None
        nn.init.zeros_(self.ada_out[1].weight); nn.init.zeros_(self.ada_out[1].bias)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def geometry_bias(self) -> torch.Tensor:
        mu = self.coords
        d2 = ((mu[:, :, None, :] - mu[:, None, :, :]) ** 2).sum(-1)
        if bool(getattr(self.cfg, "v2_geo_cap", False)):
            # 封顶：bias_scale∈(0,0.2)，σ∈[0.5,2.0]；防止自放大到最近邻注意力
            bias_scale = 0.2 * torch.sigmoid(self.bias_scale)
            sig = self.log_sigma.exp().mean(-1).clamp(0.5, 2.0)
        else:
            bias_scale = self.bias_scale
            sig = self.log_sigma.exp().mean(-1).clamp(0.05, 2.0)
        denom = (sig[:, None] ** 2 + sig[None, :] ** 2).clamp_min(1e-3)
        bias = -0.5 * d2 / denom[None]
        return (bias * bias_scale)[:, None]

    def forward(self, x, t, text_emb, text_mask=None, return_aux=False):
        h = self.in_proj(x)
        if self.pos_embed is not None:
            h = h + self.pos_embed()                   # 绝对位置：末层零初始化，起点不变
        c = self.t_embed(t)
        bias = self.geometry_bias() if bool(getattr(self.cfg, "v2_use_geo", True)) else None
        if self.mode == "cross":
            ctx = self.text_proj(text_emb)
            text_pool = _masked_mean(text_emb, text_mask)
            film, U, V = self.operator(text_pool)
        else:
            ctx = None
            film, U, V = self.operator(text_emb, text_mask)
        use_op = bool(getattr(self.cfg, "v2_use_op", True))
        use_ckpt = bool(getattr(self.cfg, "grad_checkpoint", False)) and self.training
        for i, blk in enumerate(self.blocks):
            fs = film[:, i] if (use_op and film is not None) else None
            if use_ckpt:
                h = torch.utils.checkpoint.checkpoint(
                    blk, h, c, bias, fs, U, V, ctx, use_op, text_mask, use_reentrant=False)
            else:
                h = blk(h, c, bias, fs, U, V, ctx, use_op, ctx_mask=text_mask)
        s, sc = self.ada_out(c).chunk(2, dim=-1)
        h = modulate(self.norm_out(h), s, sc)
        v = self.out(h)
        if return_aux:
            if self.concept is not None:
                g = self.concept(h)
            else:
                g = torch.zeros(h.shape[0], self.cfg.n_concepts, device=h.device, dtype=h.dtype)
            return v, {"g": g, "tokens": h}
        return v


# ----------------------------------------------------------------------------
# 工厂
# ----------------------------------------------------------------------------
_ARMS = {"dit": DiTBackbone, "mmdit": MMDiTBackbone, "pi": PiBackbone,
         "pi_v2a": PiV2Backbone, "pi_v2b": PiV2Backbone,
         # setgen 在 build_arm 内 lazy import（pi.models.set_gen 反向依赖本模块，
         # 顶层 import 会形成循环）。值为 None 只作注册占位，实际构造走 build_arm 分支。
         "setgen": None, "setgen_nogeo": None, "setgen_dyn": None}


def build_arm(name: str, cfg: ArmConfig) -> nn.Module:
    if name not in _ARMS:
        raise ValueError(f"unknown arm {name!r}; choose from {list(_ARMS)}")
    if name in ("setgen", "setgen_nogeo", "setgen_dyn"):
        # 仅新增 arm 分支；既有 arm 代码路径不受影响。
        from pi.models.set_gen import SetGenBackbone   # lazy import，避免循环依赖
        if name == "setgen_nogeo":
            # docs/51 §3.3 S0：纯 set attention，关闭几何 attention bias 与 Fourier2D。
            setattr(cfg, "setgen_use_geo", False)
            setattr(cfg, "setgen_use_fourier", False)
        elif name == "setgen_dyn":
            # 方向二变体：保留 patch token + 固定网格 μ0 兜底，叠加"动态 μ,σ"支路（t 门控）。
            setattr(cfg, "setgen_dyn_geo", True)
        return SetGenBackbone(cfg)
    if name == "pi_v2a":
        cfg.pi_v2_mode = "cross"
    elif name == "pi_v2b":
        cfg.pi_v2_mode = "token_op"
    return _ARMS[name](cfg)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
