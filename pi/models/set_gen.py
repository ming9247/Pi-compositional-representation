"""SetGen：冻结 VAE 特征上的几何感知集合生成器（docs/43 §11 NO-GO 分支的本地准备）。

背景
----
C2 重建-only Go/No-Go 已判 NO-GO（docs/50）：不写 Gaussian C3 生成器，退回
“冻结 VAE 特征 + 集合生成器”。本模块是该分支的主臂 S（set-to-set）：
内容固定为 SD1.5 VAE 的 4×32×32 潜特征，按 patch=4 展开成 64 token × 64 维；
集合结构只通过**可学习几何元数据**（μ/σ）进入网络。

与 DiTBackbone 的唯一结构差异
----------------------------
1) **没有 learned per-slot position embedding**：不存在 `nn.Parameter(1,N,W)` 的 pos；
   位置信息只通过 μ 的连续 Fourier 坐标嵌入与几何 attention bias 进入。
2) μ = clamp(mu0 + 0.25·tanh(dmu), -1, 1)：`mu0` 是固定 8×8 网格锚点 buffer，
   `dmu` 是零初始化的每槽位可学习修正（初始 μ 即网格，但可连续偏移）。
3) σ = exp(log_sigma).clamp(0.25, 2.0)：每槽位可学习尺度（初始 0.5，各向 2 维）。
4) 自注意力 logit 加几何局部性 bias：
       b_ij = -0.5 · ‖μ_i − μ_j‖² / (σ_i² + σ_j²) · bias_scale
   bias_scale = 0.2 · sigmoid(raw) ∈ (0, 0.2]；shape 广播为 (1,1,N,N)（默认）
   或 (B,1,N,N)（当传入 per-batch μ/σ 覆盖时）。
5) 文本 cross-attention / modulate / adaLN 结构与 DiTBlock 完全一致（直接复用
   `SelfAttn` / `CrossAttn` / `modulate`，并继承 `DiTBlock` 只覆写 forward 以传 bias）。

接口与 DiTBackbone 一致：
    forward(x, t, text_emb, text_mask=None, return_aux=False,
            mu=None, sigma=None) -> v (B,N,D) 或 (v, {})
其中 mu (N,2) 或 (B,N,2)、sigma (N,2) 或 (B,N,2) 为可选覆盖，专用于
“联合置换 x/μ/σ 后输出同序置换”的等变性测试。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from pi.models.arms_v2 import ArmConfig, DiTBlock, _grid_coords
from pi.models.dit import TimestepEmbedder, modulate


# ----------------------------------------------------------------------------
# 连续坐标编码
# ----------------------------------------------------------------------------
class FourierMuEmbed(nn.Module):
    """2D Fourier 连续坐标嵌入：μ∈[-1,1]² → 8 频带 sin/cos（两轴共 32 维）→ MLP。

    对每个坐标轴生成 sin(2^k·π·t)、cos(2^k·π·t)（k=0..7，t=(μ+1)/2∈[0,1]），
    两轴共 4×8=32 维，再经 Linear(32,width)→SiLU→Linear(width,width)。
    **末层零初始化**：训练起点严格等价于“无坐标嵌入”，与 adaLN-Zero 一致。

    注意：这是 μ 的连续函数，不是 per-slot 身份 embedding；同一 μ 产生同一特征，
    与槽位编号无关（置换 μ 时特征同序置换）。
    """

    def __init__(self, width: int, n_bands: int = 8):
        super().__init__()
        self.n_bands = int(n_bands)
        self.mlp = nn.Sequential(
            nn.Linear(4 * self.n_bands, width), nn.SiLU(), nn.Linear(width, width)
        )
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, mu: torch.Tensor) -> torch.Tensor:
        """mu: (...,N,2) 或 (N,2) → (...,N,width)。"""
        t = (mu + 1.0) * 0.5
        t = t.to(dtype=self.mlp[0].weight.dtype)
        freqs = (2.0 ** torch.arange(self.n_bands, device=t.device, dtype=t.dtype)) * math.pi
        feats = []
        for axis in range(2):
            a = t[..., axis:axis + 1] * freqs              # (...,N,K)
            feats.extend([torch.sin(a), torch.cos(a)])
        z = torch.cat(feats, dim=-1)                       # (...,N,4K) = (...,N,32)
        return self.mlp(z)


# ----------------------------------------------------------------------------
# Block：与 DiTBlock 同结构，仅把几何 bias 传给自注意力
# ----------------------------------------------------------------------------
class SetGenBlock(DiTBlock):
    """adaLN-Zero + 几何感知自注意力 + 文本 cross-attention（与 DiTBlock 参数同构）。"""

    def forward(self, x, c, ctx, bias: torch.Tensor | None = None, ctx_mask=None):
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        a = self.self_attn(modulate(self.n1(x), s1, sc1), bias=bias)   # 几何 bias
        x = x + g1[:, None] * F.dropout(a, p=self.dropout, training=self.training)
        x = x + self.cross_attn(self.nx(x), ctx, ctx_mask=ctx_mask)    # 与 DiTBlock 完全一致
        m = self.mlp(modulate(self.n2(x), s2, sc2))
        x = x + g2[:, None] * F.dropout(m, p=self.dropout, training=self.training)
        return x


# ----------------------------------------------------------------------------
# 主骨干
# ----------------------------------------------------------------------------
class SetGenBackbone(nn.Module):
    """集合式几何感知生成骨干（输入输出均为 (B,64,64) VAE patch token 速度场）。

    可选配置开关（用 setattr 传入，ArmConfig 本身不新增字段，避免影响旧 ckpt）：
      - cfg.setgen_use_geo      : bool，True（默认）= 开启几何 attention bias；
      - cfg.setgen_use_fourier  : bool，True（默认）= 开启 Fourier(μ) 坐标嵌入。
    `setgen_nogeo` 在 build_arm 中把两者都关掉（docs/51 §3.3 S0：纯 set attention，
    无位置/几何）。
    """

    def __init__(self, cfg: ArmConfig):
        super().__init__()
        self.cfg = cfg
        self.use_geo = bool(getattr(cfg, "setgen_use_geo", True))
        self.use_fourier = bool(getattr(cfg, "setgen_use_fourier", True))

        self.in_proj = nn.Linear(cfg.token_dim, cfg.width)

        # --- 动态几何（方向二变体）：从当前 token 内容预测 per-sample μ,σ ---
        # 固定网格 μ0+dmu 仍是"基准/兜底"；动态支路在低噪声阶段(t→1)按内容微调几何。
        self.use_dyn = bool(getattr(cfg, "setgen_dyn_geo", False))
        if self.use_dyn:
            hw = max(16, cfg.width // 2)
            self.geo_mu = nn.Sequential(nn.Linear(cfg.width, hw), nn.SiLU(), nn.Linear(hw, 2))
            self.geo_ls = nn.Sequential(nn.Linear(cfg.width, hw), nn.SiLU(), nn.Linear(hw, 2))
            nn.init.zeros_(self.geo_mu[-1].weight); nn.init.zeros_(self.geo_mu[-1].bias)
            nn.init.zeros_(self.geo_ls[-1].weight); nn.init.zeros_(self.geo_ls[-1].bias)
            self.dyn_gate_t0 = float(getattr(cfg, "setgen_dyn_t0", 0.5))
            self.dyn_gate_k = float(getattr(cfg, "setgen_dyn_k", 8.0))
            self._last_dyn_mu = None

        # --- 几何元数据：μ 的固定网格锚点 + 零初始化修正；σ 的每槽位 log 尺度 ---
        self.register_buffer("mu0", _grid_coords(cfg.n_tokens), persistent=False)  # (N,2), 8×8 in [-1,1]
        self.dmu = nn.Parameter(torch.zeros(cfg.n_tokens, 2))                       # 零初始化 → μ 初始即网格
        self.log_sigma = nn.Parameter(torch.full((cfg.n_tokens, 2), math.log(0.5)))
        self.bias_raw = nn.Parameter(torch.zeros(()))                               # bias_scale 初值 0.1

        self.fourier = FourierMuEmbed(cfg.width) if self.use_fourier else None

        self.text_proj = nn.Linear(cfg.text_dim, cfg.width)
        self.t_embed = TimestepEmbedder(cfg.width)
        self.blocks = nn.ModuleList([SetGenBlock(cfg) for _ in range(cfg.depth)])
        self.norm_out = nn.LayerNorm(cfg.width, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(cfg.width, 2 * cfg.width))
        self.out = nn.Linear(cfg.width, cfg.token_dim)
        nn.init.zeros_(self.ada_out[1].weight)
        nn.init.zeros_(self.ada_out[1].bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    # ---------------- 几何元数据 ----------------
    def get_mu(self) -> torch.Tensor:
        """μ = clamp(mu0 + 0.25·tanh(dmu), -1, 1)，shape (N,2)。"""
        return (self.mu0 + 0.25 * torch.tanh(self.dmu)).clamp(-1.0, 1.0)

    def get_sigma(self) -> torch.Tensor:
        """σ = exp(log_sigma).clamp(0.25, 2.0)，shape (N,2)。"""
        return torch.exp(self.log_sigma).clamp(0.25, 2.0)

    @property
    def bias_scale(self) -> torch.Tensor:
        """bias_scale = 0.2·sigmoid(raw) ∈ (0, 0.2]，标量。"""
        return 0.2 * torch.sigmoid(self.bias_raw)

    def get_bias_scale(self) -> torch.Tensor:
        return self.bias_scale

    def _resolve_geometry(self, mu, sigma):
        if mu is None:
            mu = self.get_mu()
        else:
            mu = mu.to(device=self.mu0.device, dtype=self.mu0.dtype)
        if sigma is None:
            sigma = self.get_sigma()
        else:
            sigma = sigma.to(device=self.mu0.device, dtype=self.mu0.dtype).clamp(0.25, 2.0)
        return mu, sigma

    def geometry_bias(self, mu: torch.Tensor | None = None,
                      sigma: torch.Tensor | None = None) -> torch.Tensor | None:
        """几何局部性 bias：-½‖μ_i−μ_j‖²/(σ_i²+σ_j²)·bias_scale。

        返回 (1,1,N,N)（μ/σ 为 (N,2)）或 (B,1,N,N)（μ/σ 为 (B,N,2)）；
        `setgen_use_geo=False` 时返回 None。
        """
        if not self.use_geo:
            return None
        mu, sigma = self._resolve_geometry(mu, sigma)
        d2 = ((mu[..., :, None, :] - mu[..., None, :, :]) ** 2).sum(-1)   # (...,N,N)
        sig = sigma.mean(dim=-1)                                          # (...,N)，各向同性化
        denom = (sig.unsqueeze(-1) ** 2 + sig.unsqueeze(-2) ** 2).clamp_min(1e-3)
        bias = -0.5 * d2 / denom * self.get_bias_scale()                  # (...,N,N)
        if bias.dim() == 2:
            bias = bias.unsqueeze(0)                                      # (1,N,N)
        return bias.unsqueeze(1)                                          # (...,1,N,N)

    # ---------------- 前向 ----------------
    def forward(self, x, t, text_emb, text_mask=None, return_aux=False,
                mu=None, sigma=None):
        """x: (B,N,D)；t: (B,)；text_emb: (B,L,text_dim)；text_mask 仅为接口兼容。

        可选 mu/sigma 覆盖用于置换等变测试；返回 v 或 (v, {})。
        """
        mu_eff, sigma_eff = self._resolve_geometry(mu, sigma)

        ctx = self.text_proj(text_emb)
        h = self.in_proj(x)
        if self.fourier is not None:
            h = h + self.fourier(mu_eff)                 # 连续坐标嵌入（共享 MLP）
        c = self.t_embed(t)

        # 动态几何：从内容特征预测 per-sample (μ,σ)，按 t 门控（t→1=数据期才信任）
        if self.use_dyn:
            b = h.shape[0]
            base_mu = mu_eff if mu_eff.dim() == 3 else mu_eff[None].expand(b, -1, -1)   # (B,N,2)
            base_sig = sigma_eff if sigma_eff.dim() == 3 else sigma_eff[None].expand(b, -1, -1)
            res_mu = 0.35 * torch.tanh(self.geo_mu(h))     # (B,N,2)
            res_ls = 0.5 * torch.tanh(self.geo_ls(h))      # (B,N,2)
            w = torch.sigmoid(self.dyn_gate_k * (t.view(b, 1, 1) - self.dyn_gate_t0))  # (B,1,1)
            mu_dyn = (base_mu + w * res_mu).clamp(-1.0, 1.0)
            sig_dyn = (torch.log(base_sig.clamp_min(1e-3)) + w * res_ls).exp().clamp(0.25, 2.0)
            self._last_dyn_mu = mu_dyn.detach()
            bias = self.geometry_bias(mu_dyn, sig_dyn)     # (B,1,N,N)
        else:
            bias = self.geometry_bias(mu_eff, sigma_eff)   # None → 退化为普通 set attention
        use_ckpt = bool(getattr(self.cfg, "grad_checkpoint", False)) and self.training
        for blk in self.blocks:
            if use_ckpt:
                h = torch.utils.checkpoint.checkpoint(
                    blk, h, c, ctx, bias, text_mask, use_reentrant=False)
            else:
                h = blk(h, c, ctx, bias, ctx_mask=text_mask)
        s, sc = self.ada_out(c).chunk(2, dim=-1)
        v = self.out(modulate(self.norm_out(h), s, sc))
        return (v, {}) if return_aux else v
