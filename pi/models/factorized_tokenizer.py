"""形状/颜色因子化 tokenizer：A1 / A2 / A3（总 latent 一律 640）。

实现对照 docs/65 §5.2 的 T2 架构消融：

  · A1 `FuncTokenizerStrongDecoder`：
      encoder/latent 与 A0 FuncTokenizer **完全一致**（32 slots × (μ2+σ2+h16)=640），
      只把 decoder 加宽加深：内部 width 192→384，MLP 3 层→5 层，并加一个
      query-side 的 residual conv refiner（坐标网格 reshape → 2×3×3 conv → 回到 query）。
      用于回答「是不是 decoder 容量不够」。

  · A2 `PiFactorizedTokenizer`（π-native 因子化）：
      FuncEncoder(feat_dim=16) -> (μ, σ, h16, gate)，h16 拆成 h_s=h[..., :8]、h_c=h[..., 8:]。
      shape 分支：与 FuncDecoder 相同的 Fourier 坐标 + 马氏局部性 attention 得到
      attn(B,Q,K)，每 slot 的 occ_head(h_s) 给出 o_k∈(0,1)，S(x,y)=Σ_k attn_k·o_k；
      color 分支：color_head(h_c) 给出每 slot RGB c_k∈(0,1)，C(x,y)=Σ_k attn_k·c_k；
      合成 I = S·C + (1-S)·B，B=background_map(res) 固定。
      token = [mu2, sigma2, h_s8, h_c8] -> (B,32,20)=640。
      另提供 encode_parts/decode_parts 供 shape/color swap 评估。

  · A3 `HybridFactorizedTokenizer`（hybrid）：
      shape 分支：小 conv VAE，输入 1 通道 shape_input（raw/norm/mask；mask 可加 edge
      变成 2 通道，由 cfg.shape_in_ch 记录），输出 8×8×8=512 的 mu/logvar；
      decoder 上采样回 128×128×1 的 occupancy S。
      color 分支：RGB(+可选 mask) conv encoder 到 4×4×8=128 维，decoder 上采样到
      128×128×3 的 color field C；合成 I=S·C+(1-S)·B。
      encode -> (B,80,8)（前 64 token=8×8×8 shape latent，后 16 token=4×4×8 color latent）。

统一 AE 接口（与 patch_ae/tvae 一致）：
    encode(x)      -> (B, N, C)        # 确定性表征（VAE 用后验均值）
    decode(tokens) -> (B, 3, H, W) ∈ [0,1]
    n_tokens       -> int
latent 总维度 = n_tokens * latent_ch == 640（构造时硬断言）。

shape 输入约定（A3）：全部从 RGB 图 + 固定 background_map 推导，eval 时**不使用 label**：
    S-raw  = luminance
    S-norm = 逐图亮度 min-max 归一化
    S-mask = |x - bg| 前景 mask（可再叠加 edge 成 2 通道）
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from pi.data.multiobject import background_map
from pi.models.func_tokenizer import (
    FuncConfig,
    FuncEncoder,
    FourierCoords,
    gradient_loss,
)

TOTAL_LATENT = 640


# --------------------------------------------------------------------------
# 公共小工具
# --------------------------------------------------------------------------
def _gn(c: int) -> nn.GroupNorm:
    g = 8 if c % 8 == 0 else 1
    return nn.GroupNorm(g, c)


def coords_grid(image_size: int, device) -> torch.Tensor:
    """返回 (image_size², 2) 的 (x,y) 坐标，x=列、y=行，范围 [-1,1]。"""
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, image_size, device=device),
        torch.linspace(-1, 1, image_size, device=device),
        indexing="ij",
    )
    return torch.stack([xs, ys], dim=-1).reshape(-1, 2)


def foreground_mask(x: torch.Tensor, bg: torch.Tensor, thr: float = 0.06) -> torch.Tensor:
    """由 RGB 图和固定背景图推导前景 mask（不用 label）。

    x : (B,3,H,W) ∈ [0,1]；bg : (1,3,H,W) 或 (B,3,H,W)。
    返回 (B,1,H,W) ∈ {0,1} float。
    """
    d = (x - bg).abs().max(dim=1, keepdim=True).values
    return (d > thr).to(x.dtype)


def _edge_map(mask: torch.Tensor) -> torch.Tensor:
    """mask (B,1,H,W) -> 形态学边缘（膨胀-腐蚀）(B,1,H,W)。"""
    dil = F.max_pool2d(mask, 3, 1, 1)
    ero = -F.max_pool2d(-mask, 3, 1, 1)
    return (dil - ero).clamp(0, 1)


def build_shape_input(x: torch.Tensor, mode: str, bg: torch.Tensor,
                      in_ch: int = 1, thr: float = 0.06) -> torch.Tensor:
    """RGB -> shape 分支输入（A3 用；全部只用 x 与固定 bg，不用 label）。

    mode:
      raw  : luminance
      norm : 逐图 luminance min-max 归一化
      mask : |x-bg| 前景 mask（in_ch=2 时叠加 edge）
    """
    lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    if mode == "raw":
        si = lum
    elif mode == "norm":
        flat = lum.flatten(2)
        mn = flat.min(dim=2).values[..., None, None]
        mx = flat.max(dim=2).values[..., None, None]
        si = (lum - mn) / (mx - mn).clamp_min(1e-6)
    elif mode == "mask":
        si = foreground_mask(x, bg, thr)
    else:
        raise ValueError(f"未知 shape_input: {mode}")
    if in_ch == 2:
        si = torch.cat([si, _edge_map(si)], dim=1)
    elif in_ch != 1:
        raise ValueError(f"shape in_ch 只支持 1/2，得到 {in_ch}")
    return si


def _conv_encoder(in_ch: int, width: int, n_down: int):
    """stride-2 conv 下采样栈，返回 (Sequential, out_channels)。"""
    layers = []
    prev = in_ch
    for i in range(n_down):
        out = min(width * (2 ** i), width * 4)
        layers += [nn.Conv2d(prev, out, 4, 2, 1), _gn(out), nn.SiLU()]
        prev = out
    return nn.Sequential(*layers), prev


def _conv_decoder(latent_ch: int, out_ch: int, width: int, n_down: int):
    """与 _conv_encoder 对称的转置卷积上采样栈，返回 Sequential。"""
    enc_channels = [min(width * (2 ** i), width * 4) for i in range(n_down)]
    dec_channels = enc_channels[::-1]
    layers = []
    cur = latent_ch
    for outc in dec_channels:
        layers += [nn.ConvTranspose2d(cur, outc, 4, 2, 1), _gn(outc), nn.SiLU()]
        cur = outc
    layers += [nn.Conv2d(cur, out_ch, 3, 1, 1)]
    return nn.Sequential(*layers)


def _n_down_steps(image_size: int, grid: int) -> int:
    if image_size % grid != 0:
        raise ValueError(f"image_size={image_size} 不能被 grid={grid} 整除")
    ratio = image_size // grid
    if ratio & (ratio - 1):
        raise ValueError(f"image_size/grid={ratio} 必须是 2 的幂")
    return int(ratio.bit_length() - 1)


# ==========================================================================
# A1：FuncTokenizerStrongDecoder（encoder/latent 与 A0 完全一致，decoder 加宽加深）
# ==========================================================================
@dataclass
class StrongFuncConfig(FuncConfig):
    """在 FuncConfig 之上只增加 decoder 端容量参数（encoder/latent 不变）。"""

    dec_width: int = 384       # decoder 内部 width（A0 为 cfg.width=192）
    dec_layers: int = 5        # decoder 输出 MLP 的 Linear 层数（A0 为 3）
    refiner_ch: int = 32       # query-side residual conv refiner 的隐藏通道


class StrongFuncDecoder(nn.Module):
    """A1 decoder：宽 384、5 层 MLP、query-side 2×3×3 conv residual refiner。"""

    def __init__(self, cfg: StrongFuncConfig):
        super().__init__()
        self.cfg = cfg
        self.image_size = int(cfg.image_size)
        w = int(cfg.dec_width)
        self.coords = FourierCoords(cfg.coord_bands, cfg.max_freq, out_dim=w)
        self.q_proj = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w))
        self.k_proj = nn.Linear(cfg.feat_dim, w)
        self.v_proj = nn.Linear(cfg.feat_dim, w)

        n_linear = int(cfg.dec_layers)
        layers = []
        for _ in range(max(1, n_linear - 1)):
            layers += [nn.Linear(w, w), nn.SiLU()]
        layers += [nn.Linear(w, 3)]
        self.out = nn.Sequential(*layers)

        # query-side residual conv refiner：在坐标网格上 reshape 后 2 层 3×3 conv
        self.refiner = nn.Sequential(
            nn.Conv2d(3, int(cfg.refiner_ch), 3, 1, 1), nn.SiLU(),
            nn.Conv2d(int(cfg.refiner_ch), 3, 3, 1, 1),
        )

    def forward(self, mu, sigma, h, xy: torch.Tensor, valid: torch.Tensor | None = None):
        """mu/sigma: (B,K,2)，h: (B,K,d_h)，xy: (B,Q,2) -> (B,Q,3)∈[0,1], attn(B,Q,K)"""
        b, k, _ = mu.shape
        q = self.q_proj(self.coords(xy))                    # (B,Q,W)
        kk = self.k_proj(h)                                 # (B,K,W)
        vv = self.v_proj(h)                                 # (B,K,W)
        logits = torch.einsum("bqw,bkw->bqk", q, kk) / math.sqrt(q.shape[-1])

        diff = xy[:, :, None, :] - mu[:, None, :, :]        # (B,Q,K,2)
        maha = ((diff / sigma[:, None, :, :].clamp_min(1e-3)) ** 2).sum(-1)
        logits = logits - 0.5 * maha
        if valid is not None:
            logits = logits.masked_fill(~valid[:, None, :], -1e4)
        attn = torch.softmax(logits, dim=-1)

        feat = torch.einsum("bqk,bkw->bqw", attn, vv)
        rgb_logits = self.out(feat)                         # (B,Q,3)

        # 只在完整图像网格上做 refiner（patch 采样时 Q != H*W，直接跳过）
        n = self.image_size
        if xy.shape[1] == n * n:
            g = rgb_logits.transpose(1, 2).reshape(b, 3, n, n)
            g = g + self.refiner(g)
            rgb_logits = g.flatten(2).transpose(1, 2)
        return torch.sigmoid(rgb_logits), attn


class FuncTokenizerStrongDecoder(nn.Module):
    """A1：与 FuncTokenizer 同 encoder/latent，仅 decoder 更强。"""

    def __init__(self, cfg: StrongFuncConfig):
        super().__init__()
        if cfg.n_slots * (4 + cfg.feat_dim) != TOTAL_LATENT:
            raise ValueError(
                f"A1 latent 必须=640，得到 {cfg.n_slots}×{4 + cfg.feat_dim}"
                f"={cfg.n_slots * (4 + cfg.feat_dim)}")
        self.cfg = cfg
        self.encoder = FuncEncoder(cfg)
        self.decoder = StrongFuncDecoder(cfg)

    # -- 统一 AE 接口 -------------------------------------------------------
    @property
    def n_tokens(self) -> int:
        return int(self.cfg.n_slots)

    @property
    def latent_ch(self) -> int:
        return 4 + int(self.cfg.feat_dim)

    @property
    def total_latent(self) -> int:
        return self.n_tokens * self.latent_ch

    def encode(self, x):
        """(B,3,H,W) -> (B,32,20) token=[mu2,sigma2,h16]"""
        mu, sigma, h, _gate = self.encoder(x)
        return torch.cat([mu, sigma, h], dim=-1)

    def encode_parts(self, x):
        mu, sigma, h, gate = self.encoder(x)
        return {"mu": mu, "sigma": sigma, "h": h, "gate": gate}

    def decode(self, tokens, xy=None):
        """(B,32,20) -> (B,3,H,W)"""
        b = tokens.shape[0]
        mu = tokens[..., :2]
        sigma = tokens[..., 2:4]
        h = tokens[..., 4:]
        if xy is None:
            n = int(self.cfg.image_size)
            xy = coords_grid(n, tokens.device)[None].expand(b, -1, -1)
        rgb, _ = self.decode_prim(mu, sigma, h, xy)
        n = int(self.cfg.image_size)
        if rgb.shape[1] == n * n:
            return rgb.transpose(1, 2).reshape(b, 3, n, n)
        return rgb

    def decode_prim(self, mu, sigma, h, xy, valid=None):
        return self.decoder(mu, sigma, h, xy, valid)

    def decode_mask(self, tokens):
        raise NotImplementedError("A1 没有显式 mask 分支")

    # -- 与 A0 FuncTokenizer 兼容的 forward --------------------------------
    def forward(self, x, xy=None, k: int | None = None, sample_k: bool = False):
        cfg = self.cfg
        if xy is None:
            n = int(cfg.image_size)
            xy = coords_grid(n, x.device)[None].expand(x.shape[0], -1, -1)
        mu, sigma, h, gate = self.encoder(x)
        b, kmax, _ = mu.shape
        if sample_k:
            k = int(torch.randint(cfg.k_min, kmax + 1, (1,)).item())
        if k is None:
            k = kmax
        valid = torch.zeros(b, kmax, dtype=torch.bool, device=x.device)
        valid[:, :k] = True
        if k < kmax:
            mu = mu.clone(); sigma = sigma.clone(); h = h.clone()
            mu[:, k:] = 0; sigma[:, k:] = 1; h[:, k:] = 0
        rgb, attn = self.decode_prim(mu, sigma, h, xy, valid)
        return rgb, (mu, sigma, h, gate), attn


# ==========================================================================
# A2：PiFactorizedTokenizer（π-native shape/color 因子化）
# ==========================================================================
class PiFactorDecoder(nn.Module):
    """Fourier 坐标 + 马氏局部性 attention；occupancy / per-slot color 两条头。"""

    def __init__(self, cfg: FuncConfig, h_dim: int):
        super().__init__()
        w = int(cfg.width)
        self.coords = FourierCoords(cfg.coord_bands, cfg.max_freq, out_dim=w)
        self.q_proj = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w))
        # 注意：attention key 只用 h_s（形状），保证 swap color 不改变几何
        self.k_proj = nn.Linear(h_dim, w)
        self.occ_head = nn.Sequential(nn.Linear(h_dim, 32), nn.SiLU(), nn.Linear(32, 1))
        self.color_head = nn.Sequential(nn.Linear(h_dim, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, mu, sigma, h_s, h_c, xy, valid=None):
        b, k, _ = mu.shape
        q = self.q_proj(self.coords(xy))
        kk = self.k_proj(h_s)
        logits = torch.einsum("bqw,bkw->bqk", q, kk) / math.sqrt(q.shape[-1])

        diff = xy[:, :, None, :] - mu[:, None, :, :]
        maha = ((diff / sigma[:, None, :, :].clamp_min(1e-3)) ** 2).sum(-1)
        logits = logits - 0.5 * maha
        if valid is not None:
            logits = logits.masked_fill(~valid[:, None, :], -1e4)
        attn = torch.softmax(logits, dim=-1)                        # (B,Q,K)

        occ = torch.sigmoid(self.occ_head(h_s)).squeeze(-1)         # (B,K)∈(0,1)
        s = (attn * occ[:, None, :]).sum(-1, keepdim=True)          # (B,Q,1)
        color = torch.sigmoid(self.color_head(h_c))                  # (B,K,3)
        c = torch.einsum("bqk,bkc->bqc", attn, color)                # (B,Q,3)
        return s, c, attn, occ, color


class PiFactorizedTokenizer(nn.Module):
    """A2：32 slots × (μ2+σ2+h_s8+h_c8) = 640，S·C+(1-S)·B 合成。"""

    def __init__(self, cfg: FuncConfig):
        super().__init__()
        if cfg.feat_dim % 2 != 0:
            raise ValueError(f"A2 需要偶数 feat_dim，得到 {cfg.feat_dim}")
        if cfg.n_slots * (4 + cfg.feat_dim) != TOTAL_LATENT:
            raise ValueError(
                f"A2 latent 必须=640，得到 {cfg.n_slots}×{4 + cfg.feat_dim}"
                f"={cfg.n_slots * (4 + cfg.feat_dim)}")
        self.cfg = cfg
        self.h_dim = int(cfg.feat_dim) // 2
        self.encoder = FuncEncoder(cfg)
        self.decoder = PiFactorDecoder(cfg, self.h_dim)
        bg = torch.from_numpy(background_map(int(cfg.image_size))).permute(2, 0, 1)[None]
        self.register_buffer("bg", bg.float())

    # -- 统一 AE 接口 -------------------------------------------------------
    @property
    def n_tokens(self) -> int:
        return int(self.cfg.n_slots)

    @property
    def latent_ch(self) -> int:
        return 4 + int(self.cfg.feat_dim)

    @property
    def total_latent(self) -> int:
        return self.n_tokens * self.latent_ch

    def encode(self, x):
        """(B,3,H,W) -> (B,32,20) token=[mu2,sigma2,h_s8,h_c8]"""
        p = self.encode_parts(x)
        return torch.cat([p["mu"], p["sigma"], p["h_s"], p["h_c"]], dim=-1)

    def encode_parts(self, x):
        mu, sigma, h, gate = self.encoder(x)
        return {
            "mu": mu,
            "sigma": sigma,
            "h_s": h[..., :self.h_dim],
            "h_c": h[..., self.h_dim:],
            "gate": gate,
        }

    def decode_parts(self, parts, xy=None, return_mask: bool = False,
                     return_aux: bool = False):
        """dict(mu,sigma,h_s,h_c) -> (B,3,H,W)；return_mask=True 时返回 (img, mask)。"""
        mu = parts["mu"]
        sigma = parts["sigma"]
        h_s = parts["h_s"]
        h_c = parts["h_c"]
        b = mu.shape[0]
        n = int(self.cfg.image_size)
        if xy is None:
            xy = coords_grid(n, mu.device)[None].expand(b, -1, -1)
        s, c, attn, occ, color = self.decoder(mu, sigma, h_s, h_c, xy)
        s_img = s.transpose(1, 2).reshape(b, 1, n, n)
        c_img = c.transpose(1, 2).reshape(b, 3, n, n)
        img = s_img * c_img + (1.0 - s_img) * self.bg
        if return_mask:
            return img, s_img
        if return_aux:
            return img, {"s": s_img, "c": c_img, "attn": attn,
                         "occ": occ, "color_slots": color}
        return img

    def decode(self, tokens, xy=None):
        b = tokens.shape[0]
        parts = {
            "mu": tokens[..., :2],
            "sigma": tokens[..., 2:4],
            "h_s": tokens[..., 4:4 + self.h_dim],
            "h_c": tokens[..., 4 + self.h_dim:],
        }
        return self.decode_parts(parts, xy=xy)

    def decode_mask(self, tokens):
        b = tokens.shape[0]
        parts = {
            "mu": tokens[..., :2],
            "sigma": tokens[..., 2:4],
            "h_s": tokens[..., 4:4 + self.h_dim],
            "h_c": tokens[..., 4 + self.h_dim:],
        }
        return self.decode_parts(parts, return_mask=True)[1]

    @torch.no_grad()
    def predict_mask(self, x):
        return self.decode_mask(self.encode(x))

    def forward(self, x):
        """返回 (recon, aux)；aux 含 s/c/attn/occ/color_slots，供训练脚本算 BCE/Dice。"""
        parts = self.encode_parts(x)
        img, aux = self.decode_parts(parts, return_aux=True)
        aux.update({"parts": parts})
        return img, aux


# ==========================================================================
# A3：HybridFactorizedTokenizer（conv shape VAE 512 + color field 128）
# ==========================================================================
@dataclass
class HybridConfig:
    image_size: int = 128
    in_ch: int = 3                 # 原图通道（RGB）
    shape_input: str = "raw"       # raw | norm | mask
    shape_in_ch: int = 1           # shape 分支输入通道：raw/norm=1，mask=1 或 2（+edge）
    color_in_ch: int = 3           # color 分支输入通道：RGB=3，RGB+mask=4
    shape_dim: int = 512           # 8×8×8
    shape_grid: int = 8
    shape_ch: int = 8
    color_dim: int = 128           # 4×4×8
    color_gh: int = 4
    color_gw: int = 4
    color_ch: int = 8
    shape_width: int = 32
    color_width: int = 32
    mask_thr: float = 0.06


class HybridFactorizedTokenizer(nn.Module):
    """A3：shape conv VAE（512）+ color conv field（128）= 640；S·C+(1-S)·B。"""

    def __init__(self, cfg: HybridConfig):
        super().__init__()
        if cfg.shape_input not in ("raw", "norm", "mask"):
            raise ValueError(f"未知 shape_input: {cfg.shape_input}")
        if cfg.shape_grid * cfg.shape_grid * cfg.shape_ch != cfg.shape_dim:
            raise ValueError("shape_dim 必须 = shape_grid² × shape_ch")
        if cfg.color_gh * cfg.color_gw * cfg.color_ch != cfg.color_dim:
            raise ValueError("color_dim 必须 = color_gh × color_gw × color_ch")
        if cfg.shape_dim + cfg.color_dim != TOTAL_LATENT:
            raise ValueError(
                f"A3 latent 必须=640，得到 {cfg.shape_dim}+{cfg.color_dim}"
                f"={cfg.shape_dim + cfg.color_dim}")
        if int(cfg.shape_ch) != int(cfg.color_ch):
            raise ValueError("A3 要求 shape_ch == color_ch（统一 (B,N,C) token 接口）")
        if cfg.shape_in_ch not in (1, 2):
            raise ValueError(f"shape_in_ch 只支持 1/2，得到 {cfg.shape_in_ch}")
        self.cfg = cfg

        nd_s = _n_down_steps(int(cfg.image_size), int(cfg.shape_grid))
        nd_c = _n_down_steps(int(cfg.image_size), int(cfg.color_gh))
        if _n_down_steps(int(cfg.image_size), int(cfg.color_gw)) != nd_c:
            raise ValueError("color_gh/color_gw 必须相等")

        self.shape_enc, cur = _conv_encoder(int(cfg.shape_in_ch), int(cfg.shape_width), nd_s)
        self.shape_mu = nn.Conv2d(cur, int(cfg.shape_ch), 3, 1, 1)
        self.shape_logvar = nn.Conv2d(cur, int(cfg.shape_ch), 3, 1, 1)
        self.shape_dec = _conv_decoder(int(cfg.shape_ch), 1, int(cfg.shape_width), nd_s)

        self.color_enc, cur_c = _conv_encoder(int(cfg.color_in_ch), int(cfg.color_width), nd_c)
        self.color_head = nn.Conv2d(cur_c, int(cfg.color_ch), 1, 1, 0)
        self.color_dec = _conv_decoder(int(cfg.color_ch), 3, int(cfg.color_width), nd_c)

        bg = torch.from_numpy(background_map(int(cfg.image_size))).permute(2, 0, 1)[None]
        self.register_buffer("bg", bg.float())

    # -- 统一 AE 接口 -------------------------------------------------------
    @property
    def n_tokens(self) -> int:
        return int(self.cfg.shape_grid ** 2 + self.cfg.color_gh * self.cfg.color_gw)

    @property
    def latent_ch(self) -> int:
        return int(self.cfg.shape_ch)

    @property
    def total_latent(self) -> int:
        return int(self.cfg.shape_dim + self.cfg.color_dim)

    def _shape_input(self, x):
        return build_shape_input(x, self.cfg.shape_input, self.bg,
                                 in_ch=int(self.cfg.shape_in_ch),
                                 thr=float(self.cfg.mask_thr))

    def shape_dist(self, x):
        """-> shape mu/logvar 图 (B,shape_ch,gh,gw)"""
        h = self.shape_enc(self._shape_input(x))
        mu = self.shape_mu(h)
        logvar = self.shape_logvar(h).clamp(-8.0, 8.0)
        return mu, logvar

    def _color_z(self, x):
        inp = x
        if int(self.cfg.color_in_ch) == 4:
            inp = torch.cat([x, foreground_mask(x, self.bg, float(self.cfg.mask_thr))], dim=1)
        return self.color_head(self.color_enc(inp))

    def _decode_fields(self, shape_z, color_z):
        s = torch.sigmoid(self.shape_dec(shape_z))
        c = torch.sigmoid(self.color_dec(color_z))
        return s, c

    def _compose(self, s, c):
        return s * c + (1.0 - s) * self.bg

    def encode(self, x):
        """(B,3,H,W) -> (B,80,8)：前 64 token = shape(8×8×8)，后 16 token = color(4×4×8)"""
        b = x.shape[0]
        mu, _ = self.shape_dist(x)
        cz = self._color_z(x)
        gs, gc = int(self.cfg.shape_grid), int(self.cfg.color_gh)
        shape_tok = mu.reshape(b, int(self.cfg.shape_ch), gs * gs).transpose(1, 2)
        color_tok = cz.reshape(b, int(self.cfg.color_ch), gc * gc).transpose(1, 2)
        return torch.cat([shape_tok, color_tok], dim=1)

    def encode_parts(self, x):
        b = x.shape[0]
        mu, logvar = self.shape_dist(x)
        cz = self._color_z(x)
        return {
            "shape_z": mu.reshape(b, -1),
            "color_z": cz.reshape(b, -1),
            "shape_mu": mu.reshape(b, -1),
            "shape_logvar": logvar.reshape(b, -1),
        }

    def decode_parts(self, parts, xy=None, return_mask: bool = False,
                     return_aux: bool = False):
        """dict(shape_z,color_z) -> (B,3,H,W)；return_mask=True 时返回 (img, mask)。"""
        b = parts["shape_z"].shape[0]
        gs, gc = int(self.cfg.shape_grid), int(self.cfg.color_gh)
        shape_z = parts["shape_z"]
        color_z = parts["color_z"]
        if shape_z.dim() == 2:
            shape_z = shape_z.reshape(b, int(self.cfg.shape_ch), gs, gs)
        if color_z.dim() == 2:
            color_z = color_z.reshape(b, int(self.cfg.color_ch), gc, gc)
        s, c = self._decode_fields(shape_z, color_z)
        img = self._compose(s, c)
        if return_mask:
            return img, s
        if return_aux:
            return img, {"s": s, "c": c}
        return img

    def decode(self, tokens):
        """(B,80,8) -> (B,3,H,W)"""
        b = tokens.shape[0]
        gs, gc = int(self.cfg.shape_grid), int(self.cfg.color_gh)
        n_shape = gs * gs
        shape_tok = tokens[:, :n_shape]
        color_tok = tokens[:, n_shape:]
        shape_z = shape_tok.transpose(1, 2).reshape(b, int(self.cfg.shape_ch), gs, gs)
        color_z = color_tok.transpose(1, 2).reshape(b, int(self.cfg.color_ch), gc, gc)
        s, c = self._decode_fields(shape_z, color_z)
        return self._compose(s, c)

    def decode_mask(self, tokens):
        b = tokens.shape[0]
        gs, gc = int(self.cfg.shape_grid), int(self.cfg.color_gh)
        n_shape = gs * gs
        shape_z = tokens[:, :n_shape].transpose(1, 2).reshape(
            b, int(self.cfg.shape_ch), gs, gs)
        color_tok = tokens[:, n_shape:]
        color_z = color_tok.transpose(1, 2).reshape(b, int(self.cfg.color_ch), gc, gc)
        s, _ = self._decode_fields(shape_z, color_z)
        return s

    @torch.no_grad()
    def predict_mask(self, x):
        return self.decode_mask(self.encode(x))

    def forward(self, x):
        """返回 (recon, aux)；shape VAE 重参数化采样，aux 含 s/c/mu/logvar/z。"""
        b = x.shape[0]
        mu, logvar = self.shape_dist(x)
        eps = torch.randn_like(mu)
        shape_z = mu + eps * torch.exp(0.5 * logvar)
        color_z = self._color_z(x)
        s, c = self._decode_fields(shape_z, color_z)
        rec = self._compose(s, c)
        aux = {
            "s": s,
            "c": c,
            "shape_mu": mu.reshape(b, -1),
            "shape_logvar": logvar.reshape(b, -1),
            "shape_z": shape_z.reshape(b, -1),
            "color_z": color_z.reshape(b, -1),
        }
        return rec, aux


# ==========================================================================
# A2-CB：PiFactorizedTokenizerCB（color-blind 双 encoder π-native 因子化）
# ==========================================================================
@dataclass
class PiFactorCBConfig(FuncConfig):
    """A2-CB 配置：FuncConfig + 双 encoder 的输入/掩码参数。

    把每支 encoder 的 feat_dim 固定为 8 —— h_s / h_c 各 8 维，
    token = [mu2, sigma2, h_s8, h_c8] = 20，32×20 = 640。

    两个 FuncEncoder 共享 n_slots / image_size / prior_width / comp_temp /
    comp_power，并且把由 anchors 推出的 ``attn_bias`` 在同一实例间共享，
    从而保证 slot k 在 shape 与 color 分支对应同一空间锚点区域。

    color encoder 的 trunk 默认收窄到 width=64/depth=2：颜色是逐物体的低维
    属性，窄 trunk 足够；同时让总参数量保持在 A2 的 +20% 预算内（两个全宽
    FuncEncoder 会让参数量翻倍，无法满足容量匹配要求）。
    """

    feat_dim: int = 8           # 每支 encoder 的 h 维度（=h_dim）
    shape_in_ch: int = 2        # shape encoder 输入通道：1=mask，2=mask+edge
    color_in_ch: int = 3        # color encoder 输入通道：RGB
    mask_thr: float = 0.06      # 由 |x-bg| 推导前景 mask 的阈值
    use_edge: bool = True       # True -> shape_in_ch=2；False -> shape_in_ch=1
    color_width: int = 64       # color encoder trunk 宽度（默认收窄以匹配 +20% 预算）
    color_depth: int = 2        # color encoder trunk 残差块数
    # --- 方向二/组合泛化 E-A：shape 分支输入来源消融（oracle mask vs 无 mask）---
    #   "mask"    : oracle 前景 mask(|x−bg|)+edge（原 A2-CB，用已知背景）
    #   "lum"     : 亮度 Y=0.299R+0.587G+0.114B (+edge)（无 oracle，但含颜色/光照）
    #   "lumnorm" : 逐图 min-max 归一化 Y (+edge)
    #   "leaky"   : 原始 R、G 两通道（颜色泄漏对照下界）
    shape_source: str = "mask"


class PiFactorizedTokenizerCB(nn.Module):
    """A2-CB：32 slots × (μ2+σ2+h_s8+h_c8)=640，color-blind π-native 因子化。

    shape 分支 ``FuncEncoder(shape_cfg)`` 只吃 ``build_shape_input(x,"mask",bg,...)``：
    由 RGB 与固定背景做前景差得到 mask(+edge)，**不使用 label**，完全 color-blind；
    其 mu/sigma/h_s/gate 决定几何与形状。

    color 分支 ``FuncEncoder(color_cfg)`` 吃 RGB，只取 h 作为 h_c；
    它自己的 mu/sigma/gate 全部丢弃（几何由 shape 分支唯一决定）。

    两支共享 anchors / attn_bias（空间先验），slot k 对应同一空间区域。

    解码复用 ``PiFactorDecoder``（Fourier 坐标 + 马氏局部性 attention）：
    occupancy S 来自 h_s，per-slot color C 来自 h_c，合成 I = S·C + (1-S)·B。
    """

    def __init__(self, cfg: PiFactorCBConfig):
        super().__init__()
        if int(cfg.n_slots) not in (32, 48, 64):
            raise ValueError(f"A2-CB 支持 n_slots in (32,48,64)，得到 {cfg.n_slots}")
        if int(cfg.feat_dim) != 8:
            raise ValueError(f"A2-CB 要求 feat_dim=8，得到 {cfg.feat_dim}")
        if int(cfg.shape_in_ch) not in (1, 2):
            raise ValueError(f"shape_in_ch 只支持 1/2，得到 {cfg.shape_in_ch}")
        if int(cfg.color_in_ch) != 3:
            raise ValueError(f"color_in_ch 只支持 3（RGB），得到 {cfg.color_in_ch}")
        if bool(cfg.use_edge) and int(cfg.shape_in_ch) != 2:
            raise ValueError("use_edge=True 时 shape_in_ch 必须为 2")
        if (not bool(cfg.use_edge)) and int(cfg.shape_in_ch) != 1:
            raise ValueError("use_edge=False 时 shape_in_ch 必须为 1")

        self.cfg = cfg
        self.h_dim = int(cfg.feat_dim)          # 每支 h 的维度 = 8
        if self.n_tokens * (4 + 2 * self.h_dim) not in (640, 960, 1280):
            raise ValueError(
                f"A2-CB latent 应为 640/960/1280，得到 {self.n_tokens}×(4+2×{self.h_dim})"
                f"={self.n_tokens * (4 + 2 * self.h_dim)}")

        def _func_cfg(**overrides):
            d = dict(
                image_size=int(cfg.image_size), in_ch=3, width=int(cfg.width),
                depth=int(cfg.depth), n_slots=int(cfg.n_slots), feat_dim=self.h_dim,
                coord_bands=int(cfg.coord_bands), max_freq=float(cfg.max_freq),
                k_min=int(cfg.k_min), prior_width=float(cfg.prior_width),
                comp_temp=float(cfg.comp_temp), comp_power=float(cfg.comp_power),
            )
            d.update(overrides)
            return FuncConfig(**d)

        # shape encoder：与 A2 同宽（几何质量），只换 in_ch 与 feat_dim。
        shape_cfg = _func_cfg(in_ch=int(cfg.shape_in_ch))
        # color encoder：trunk 收窄；其余空间先验参数与 shape 完全一致。
        color_cfg = _func_cfg(in_ch=int(cfg.color_in_ch),
                              width=int(cfg.color_width), depth=int(cfg.color_depth))
        self.shape_encoder = FuncEncoder(shape_cfg)
        self.color_encoder = FuncEncoder(color_cfg)
        # 空间对齐：anchors/grid 由相同 cfg 决定（buffer，天然一致）；
        # attn_bias 是 learnable 参数，显式共享以保证训练中 slot k 的锚点先验不漂移。
        self.color_encoder.attn_bias = self.shape_encoder.attn_bias

        # 解码器与 A2 完全相同：attention key 只用 h_s，color 只经 color_head。
        self.decoder = PiFactorDecoder(cfg, self.h_dim)
        bg = torch.from_numpy(background_map(int(cfg.image_size))).permute(2, 0, 1)[None]
        self.register_buffer("bg", bg.float())

    # -- 统一 AE 接口 -------------------------------------------------------
    @property
    def n_tokens(self) -> int:
        return int(self.cfg.n_slots)

    @property
    def latent_ch(self) -> int:
        return 4 + 2 * self.h_dim

    @property
    def total_latent(self) -> int:
        return self.n_tokens * self.latent_ch

    def _shape_input(self, x: torch.Tensor) -> torch.Tensor:
        """shape 分支输入，按 cfg.shape_source 选择来源。

        "mask" 用已知背景推前景 mask（oracle，color-blind）；
        其余用亮度/颜色通道（无 oracle mask，会不同程度泄漏颜色）。
        """
        src = str(getattr(self.cfg, "shape_source", "mask"))
        thr = float(self.cfg.mask_thr)
        in_ch = int(self.cfg.shape_in_ch)
        if src == "mask":
            return build_shape_input(x, "mask", self.bg, in_ch=in_ch, thr=thr)
        if src == "leaky":
            si = torch.cat([x[:, 0:1], x[:, 1:2]], dim=1)          # R, G（颜色泄漏）
            return si
        lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        if src == "lum":
            si = lum
        elif src == "lumnorm":
            flat = lum.flatten(2)
            mn = flat.min(dim=2).values[..., None, None]
            mx = flat.max(dim=2).values[..., None, None]
            si = (lum - mn) / (mx - mn).clamp_min(1e-6)
        else:
            raise ValueError(f"未知 shape_source: {src}")
        if in_ch == 2:
            si = torch.cat([si, _edge_map(si)], dim=1)
        return si

    def encode(self, x):
        """(B,3,H,W) -> (B,32,20) token=[mu2,sigma2,h_s8,h_c8]"""
        p = self.encode_parts(x)
        return torch.cat([p["mu"], p["sigma"], p["h_s"], p["h_c"]], dim=-1)

    def encode_parts(self, x):
        # 几何/形状完全来自对 mask 的 shape encoder；颜色只取 color encoder 的 h。
        mu, sigma, h_s, gate = self.shape_encoder(self._shape_input(x))
        _mu_c, _sigma_c, h_c, _gate_c = self.color_encoder(x)
        return {
            "mu": mu,
            "sigma": sigma,
            "h_s": h_s,
            "h_c": h_c,
            "gate": gate,
        }

    def decode_parts(self, parts, xy=None, return_mask: bool = False,
                     return_aux: bool = False):
        """dict(mu,sigma,h_s,h_c) -> (B,3,H,W)；return_mask/return_aux 同 A2。"""
        mu = parts["mu"]
        sigma = parts["sigma"]
        h_s = parts["h_s"]
        h_c = parts["h_c"]
        b = mu.shape[0]
        n = int(self.cfg.image_size)
        if xy is None:
            xy = coords_grid(n, mu.device)[None].expand(b, -1, -1)
        s, c, attn, occ, color = self.decoder(mu, sigma, h_s, h_c, xy)
        s_img = s.transpose(1, 2).reshape(b, 1, n, n)
        c_img = c.transpose(1, 2).reshape(b, 3, n, n)
        img = s_img * c_img + (1.0 - s_img) * self.bg
        if return_mask:
            return img, s_img
        if return_aux:
            return img, {"s": s_img, "c": c_img, "attn": attn,
                         "occ": occ, "color_slots": color}
        return img

    def decode(self, tokens, xy=None):
        b = tokens.shape[0]
        parts = {
            "mu": tokens[..., :2],
            "sigma": tokens[..., 2:4],
            "h_s": tokens[..., 4:4 + self.h_dim],
            "h_c": tokens[..., 4 + self.h_dim:],
        }
        return self.decode_parts(parts, xy=xy)

    def decode_mask(self, tokens):
        b = tokens.shape[0]
        parts = {
            "mu": tokens[..., :2],
            "sigma": tokens[..., 2:4],
            "h_s": tokens[..., 4:4 + self.h_dim],
            "h_c": tokens[..., 4 + self.h_dim:],
        }
        return self.decode_parts(parts, return_mask=True)[1]

    @torch.no_grad()
    def predict_mask(self, x):
        return self.decode_mask(self.encode(x))

    def forward(self, x):
        """返回 (recon, aux)；aux 含 s/c/attn/occ/color_slots/parts，训练 loss 与 A2 一致。"""
        parts = self.encode_parts(x)
        img, aux = self.decode_parts(parts, return_aux=True)
        aux.update({"parts": parts})
        return img, aux
