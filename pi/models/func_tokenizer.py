"""T-Func: 函数基元 tokenizer —— 把一张图像表示成一个图像函数 π 的有限基元集合。

核心思想
--------
一张图像 π 定义在坐标 (x,y) 上。我们不把它摊成固定网格 token，而是表示成
K 个"函数基元"：

    z_k = ( μ_k ∈ R² , σ_k ∈ R² , h_k ∈ R^{d_h} )

其中 μ_k 是基元的位置，σ_k 是它的空间尺度（由注意力分布的二阶矩给出），
h_k 是它的外观特征。解码时对任意坐标 (x,y) 查询这些基元：

    I(x,y) = Dec( query(x,y), {z_k} )

query(x,y) 经过多尺度 Fourier 编码后与各基元做交叉注意力，注意力 logit 上
叠加一个局部性先验（各向同性高斯核）：

    logit_k = <q, k_k>/√d  −  ‖(x,y) − μ_k‖² / (2 σ_k²)

这一步等价于可微的高斯泼溅，但外观是学习出来的。

自适应长度
----------
基元带有固定的可学习槽位（slot），训练时用嵌套 dropout：随机采样
K ∈ [K_min, K_max]，只让前 K 个基元参与解码。这迫使模型把"粗结构"放进
前面的槽位、"细节"放进后面的槽位，从而形成粗→细的有序层级。推理时按
能量/显著性排序截断，得到内容自适应的 token 数。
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
    """多尺度 Fourier 特征。MLP 之所以学不出高频，靠的就是这个。"""

    def __init__(self, num_bands: int = 8, max_freq: float = 8.0, out_dim: int = 64):
        super().__init__()
        self.num_bands = num_bands
        self.register_buffer("freqs", 2.0 ** torch.linspace(0.0, math.log2(max_freq), num_bands))
        self.out_dim = out_dim
        self.proj = nn.Linear(num_bands * 4 + 2, out_dim)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        """xy: (B, Q, 2) ∈ [-1, 1] -> (B, Q, out_dim)"""
        b, q, _ = xy.shape
        ang = xy[..., None, :] * self.freqs[None, None, :, None] * math.pi  # (B,Q,F,2)
        feat = torch.cat([ang.sin().flatten(-2), ang.cos().flatten(-2)], dim=-1)  # (B,Q,4F)
        feat = torch.cat([xy, feat], dim=-1)  # (B,Q,4F+2)
        return self.proj(feat)

# --------------------------------------------------------------------------
# 编码器：图像 → 基元集合
# --------------------------------------------------------------------------
@dataclass
class FuncConfig:
    image_size: int = 64
    in_ch: int = 3
    width: int = 192          # 特征宽度
    depth: int = 4            # conv 特征图深度
    n_slots: int = 32         # 最大基元数 K_max
    feat_dim: int = 16        # 每个基元的外观特征维度 d_h
    coord_bands: int = 8
    max_freq: float = 8.0
    k_min: int = 4            # 嵌套 dropout 的最小长度
    prior_width: float = 0.20  # 锚点空间先验的宽度（越小，基元分得越开）
    comp_temp: float = 0.05    # 竞争 softmax 的温度（越小，归属越硬）
    comp_power: float = 2.0    # 竞争结果的锐化指数


class ConvStem(nn.Module):
    def __init__(self, cfg: FuncConfig):
        super().__init__()
        w = cfg.width
        self.net = nn.Sequential(
            nn.Conv2d(cfg.in_ch, w // 2, 3, 1, 1), nn.SiLU(),
            nn.Conv2d(w // 2, w, 3, 2, 1), nn.SiLU(),      # /2
            nn.Conv2d(w, w, 3, 2, 1), nn.SiLU(),            # /4
            nn.Conv2d(w, w, 3, 2, 1), nn.SiLU(),            # /8
        )
        self.out = w

    def forward(self, x):
        return self.net(x)  # (B, W, H/8, W/8)


class EncoderBlock(nn.Module):
    """残差 + 通道/空间混合（用 1x1 conv 代替 attention，保持轻量）。"""

    def __init__(self, w: int):
        super().__init__()
        self.n1 = nn.GroupNorm(8, w)
        self.qkv = nn.Conv2d(w, w * 3, 1)
        self.proj = nn.Conv2d(w, w, 1)
        self.n2 = nn.GroupNorm(8, w)
        self.mlp = nn.Sequential(nn.Conv2d(w, w * 2, 1), nn.SiLU(), nn.Conv2d(w * 2, w, 1))

    def forward(self, x):
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=1)
        attn = torch.softmax(q.flatten(2).transpose(1, 2) @ k.flatten(2) / math.sqrt(h.shape[1]), dim=-1)
        h = (attn @ v.flatten(2).transpose(1, 2)).transpose(1, 2).reshape_as(x)
        x = x + self.proj(h)
        x = x + self.mlp(self.n2(x))
        return x


class FuncEncoder(nn.Module):
    """图像 → K 个基元 (μ, σ, h)。

    位置与尺度来自交叉注意力在空间网格上的分布：
        μ_k = Σ_i A_ki · p_i ,  σ_k = sqrt(Σ_i A_ki ‖p_i − μ_k‖²)
    外观特征来自注意力加权的值向量。

    关键：**竞争式双 softmax**。
    只做空间 softmax 时，所有可学习 query 会收敛到几乎相同的注意力图，
    所有基元挤在图像中央（实测 μ ∈ [-0.44, 0.44]），解码器只能输出平均色。
    这里在空间 softmax 之后再对基元维做一次 softmax，让每个空间位置被"抢"给
    最合适的基元，等价于一张软分割图，保证 K 个基元覆盖不同区域。
    """

    def __init__(self, cfg: FuncConfig):
        super().__init__()
        self.cfg = cfg
        w = cfg.width
        self.stem = ConvStem(cfg)
        self.blocks = nn.ModuleList([EncoderBlock(w) for _ in range(cfg.depth)])
        self.norm = nn.GroupNorm(8, w)
        self.slots = nn.Parameter(torch.randn(cfg.n_slots, w) * 0.5)
        # 每个基元的空间偏置：初始化成铺满图像的锚点网格，强制覆盖不同区域
        g = cfg.image_size // 8
        n_cols = min(g, int(np.ceil(np.sqrt(cfg.n_slots))))
        n_rows = int(np.ceil(cfg.n_slots / n_cols))
        ys, xs = torch.meshgrid(
            torch.linspace(-1, 1, n_rows), torch.linspace(-1, 1, n_cols), indexing="ij"
        )
        anchors = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)[:cfg.n_slots]  # (K,2)
        self.register_buffer("anchors", anchors)
        d2 = ((self.grid_coords(g)[:, None, :] - anchors[None, :, :]) ** 2).sum(-1)  # (G,K)
        bias = -(d2 / (2 * cfg.prior_width ** 2)).T.contiguous()                      # (K,G)
        self.attn_bias = nn.Parameter(bias)
        self.to_pos = nn.Linear(w, 2)      # 位置/尺度的对数修正
        self.to_feat = nn.Linear(w, cfg.feat_dim)
        self.to_gate = nn.Linear(w, 1)     # 每个槽位的显著性（用于排序截断）
        self.register_buffer("grid", self.grid_coords(g))    # (G,2)

    @staticmethod
    def grid_coords(g: int) -> torch.Tensor:
        ys, xs = torch.meshgrid(
            torch.linspace(-1, 1, g), torch.linspace(-1, 1, g), indexing="xy"
        )
        return torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)  # (G,2)，x=列 y=行

    def forward(self, x: torch.Tensor):
        b = x.shape[0]
        cfg = self.cfg
        f = self.stem(x)
        for blk in self.blocks:
            f = blk(f)
        f = self.norm(f)
        f = f.flatten(2).transpose(1, 2)  # (B, G, W)
        g = f.shape[1]

        q = self.slots[None].expand(b, -1, -1)                              # (B,K,W)
        logits = torch.einsum("bkw,bgw->bkg", q, f) / math.sqrt(f.shape[-1])
        logits = logits + self.attn_bias[None]                               # (B,K,G)

        a_space = torch.softmax(logits, dim=-1)          # 对空间归一化
        a_comp = torch.softmax(a_space / cfg.comp_temp, dim=1)   # 对基元竞争（低温度）
        a_comp = a_comp ** cfg.comp_power              # 锐化：让非获胜者彻底归零
        attn = a_comp / a_comp.sum(-1, keepdim=True).clamp_min(1e-8)   # 再对空间归一化

        grid = self.grid[None].expand(b, -1, -1)             # (B,G,2)
        mu = torch.einsum("bkg,bgd->bkd", attn, grid)        # (B,K,2)
        diff = grid[:, None, :, :] - mu[:, :, None, :]        # (B,K,G,2)
        var = torch.einsum("bkg,bkgd->bkd", attn, diff ** 2)  # (B,K,2)
        sigma = (var + 1e-6).clamp_min(1e-6).sqrt()           # (B,K,2)

        feat = torch.einsum("bkg,bgw->bkw", attn, f)         # (B,K,W)
        h = self.to_feat(feat)                              # (B,K,d_h)
        gate = self.to_gate(feat).squeeze(-1)                # (B,K)

        # 位置/尺度的自由修正（网络可以微调注意力给出的估计）
        delta = torch.tanh(self.to_pos(feat)) * 0.25
        mu = (mu + delta).clamp(-1.2, 1.2)
        log_s = torch.log(sigma.clamp_min(1e-3)) + self.to_pos(feat) * 0.1
        sigma = log_s.exp().clamp(0.05, 0.6)
        return mu, sigma, h, gate


# --------------------------------------------------------------------------
# 解码器：坐标 + 基元 → RGB（这就是图像函数 π 的可微实现）
# --------------------------------------------------------------------------
class FuncDecoder(nn.Module):
    def __init__(self, cfg: FuncConfig):
        super().__init__()
        self.cfg = cfg
        w = cfg.width
        self.coords = FourierCoords(cfg.coord_bands, cfg.max_freq, out_dim=w)
        self.q_proj = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w))
        self.k_proj = nn.Linear(cfg.feat_dim, w)
        self.v_proj = nn.Linear(cfg.feat_dim, w)
        self.out = nn.Sequential(
            nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 3)
        )

    def forward(self, mu, sigma, h, xy: torch.Tensor, valid: torch.Tensor | None = None):
        """mu/sigma: (B,K,2), h: (B,K,d_h), xy: (B,Q,2) -> (B,Q,3) in [0,1]"""
        b, k, _ = mu.shape
        q = self.q_proj(self.coords(xy))                     # (B,Q,W)
        kk = self.k_proj(h)                                  # (B,K,W)
        vv = self.v_proj(h)                                  # (B,K,W)
        logits = torch.einsum("bqw,bkw->bqk", q, kk) / math.sqrt(q.shape[-1])

        # 局部性先验：各向异性高斯核（马氏距离）
        #   penalty = ½ Σ_d ((x_d − μ_d) / σ_d)²
        # 注意必须除以 σ（马氏），不能除以 σ² 的求和——后者在 σ≈0.5 时
        # 只等效于欧氏距离，几乎没有局部性约束。
        diff = xy[:, :, None, :] - mu[:, None, :, :]                     # (B,Q,K,2)
        maha = ((diff / sigma[:, None, :, :].clamp_min(1e-3)) ** 2).sum(-1)  # (B,Q,K)
        logits = logits - 0.5 * maha

        if valid is not None:
            logits = logits.masked_fill(~valid[:, None, :], -1e4)
        attn = torch.softmax(logits, dim=-1)                # (B,Q,K)
        out = torch.einsum("bqk,bkw->bqw", attn, vv)
        rgb = torch.sigmoid(self.out(out))
        return rgb, attn


# --------------------------------------------------------------------------
# 组合：完整 tokenizer
# --------------------------------------------------------------------------
class FuncTokenizer(nn.Module):
    def __init__(self, cfg: FuncConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = FuncEncoder(cfg)
        self.decoder = FuncDecoder(cfg)

    # -- 编码 ---------------------------------------------------------------
    def encode(self, x):
        return self.encoder(x)

    # -- 解码 ---------------------------------------------------------------
    def decode(self, prim, xy, valid=None):
        mu, sigma, h = prim[0], prim[1], prim[2]
        return self.decoder(mu, sigma, h, xy, valid)

    # -- 完整前向 -----------------------------------------------------------
    def forward(self, x, xy=None, k: int | None = None, sample_k: bool = False):
        cfg = self.cfg
        if xy is None:
            n = cfg.image_size
            ys, xs = torch.meshgrid(
                torch.linspace(-1, 1, n, device=x.device),
                torch.linspace(-1, 1, n, device=x.device),
                indexing="ij",
            )
            xy = torch.stack([xs, ys], dim=-1)[None].expand(x.shape[0], -1, -1)

        mu, sigma, h, gate = self.encode(x)
        b, kmax, _ = mu.shape

        if sample_k:
            k = int(torch.randint(cfg.k_min, kmax + 1, (1,)).item())
        if k is None:
            k = kmax

        # 槽位固定顺序即"粗→细"的先验；推理时按显著性 gate 排序
        valid = torch.zeros(b, kmax, dtype=torch.bool, device=x.device)
        valid[:, :k] = True
        if k < kmax:
            mu = mu.clone(); sigma = sigma.clone(); h = h.clone()
            mu[:, k:] = 0; sigma[:, k:] = 1; h[:, k:] = 0
        rgb, attn = self.decode((mu, sigma, h), xy, valid)
        return rgb, (mu, sigma, h, gate), attn

    # -- 按显著性排序并截断（推理用） ---------------------------------------
    @torch.no_grad()
    def encode_sorted(self, x, k: int):
        """返回按显著性降序排列、截断到 k 个基元的表示。"""
        mu, sigma, h, gate = self.encode(x)
        order = gate.argsort(dim=1, descending=True)
        mu = torch.gather(mu, 1, order[..., None].expand(-1, -1, 2))
        sigma = torch.gather(sigma, 1, order[..., None].expand(-1, -1, 2))
        h = torch.gather(h, 1, order[..., None].expand(-1, -1, h.shape[-1]))
        mu, sigma, h = mu[:, :k], sigma[:, :k], h[:, :k]
        return mu, sigma, h, gate


def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """图像梯度匹配损失（不依赖 LPIPS 权重下载，能保住边缘）。

    pred/target: (B, P, p, p, 3) —— 每个 P 是一个连续的 p×p 图像块，
    这样块内的相邻像素在空间上确实相邻，梯度才有意义。
    """
    def g(t):
        dx = t[..., :, 1:, :] - t[..., :, :-1, :]
        dy = t[..., 1:, :, :] - t[..., :-1, :, :]
        return dx, dy
    px, py = g(pred)
    tx, ty = g(target)
    return (px - tx).abs().mean() + (py - ty).abs().mean()


def sample_patch_coords(image_size: int, n_patches: int, patch: int, device):
    """随机取 n_patches 个连续 p×p 图像块，返回 (idx, xy)。

    idx: (n_patches*patch*patch,) 展平的像素索引，patch-major、块内 raster 顺序
    xy : (n_patches*patch*patch, 2) 对应的 (x, y) 坐标

    两者必须由同一组 (r0, c0) 生成，所以放在一个函数里返回。
    """
    r0 = torch.randint(0, image_size - patch + 1, (n_patches,))
    c0 = torch.randint(0, image_size - patch + 1, (n_patches,))
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, image_size),
        torch.linspace(-1, 1, image_size),
        indexing="ij",
    )
    grid = torch.stack([xs, ys], dim=-1)  # (S,S,2)
    idx_list, xy_list = [], []
    for i in range(n_patches):
        rr = torch.arange(int(r0[i]), int(r0[i]) + patch)
        cc = torch.arange(int(c0[i]), int(c0[i]) + patch)
        idx_list.append((rr[:, None] * image_size + cc[None, :]).reshape(-1))
        xy_list.append(grid[int(r0[i]):int(r0[i]) + patch, int(c0[i]):int(c0[i]) + patch].reshape(-1, 2))
    return torch.cat(idx_list).to(device), torch.cat(xy_list).to(device)

