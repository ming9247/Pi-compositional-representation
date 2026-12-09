"""可复用诊断器（Diagnostics / instrumentation）——给管线每个阶段打点。

设计目标（对应用户要求"哪里出错了好去追踪"）：
  1. stage 级：对任意张量记录 shape/min/max/mean/std/nan/inf，并自动标记异常
     （NaN/Inf、常数化、过饱和、μ 塌缩、σ 退化）。
  2. image 级：PSNR / HF-error / 分带 PSNR / 接缝扫描，用于定位误差是"全局"
     还是"集中在网格线/被切开的格子"。
  3. 落盘：JSON（机器可读，便于回归对比）+ 可视化 PNG（tile PSNR 热图 + 误差图）。

用法：
    from scripts.diag_probe import Diag, psnr_t, hf_ratio, band_psnr, tile_psnr_map
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- 基础指标
def _np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def psnr_t(rec: torch.Tensor, tgt: torch.Tensor, eps: float = 1e-12) -> float:
    mse = float(((rec - tgt) ** 2).mean())
    return 10.0 * math.log10(1.0 / max(mse, eps))


def hf_ratio(rec: torch.Tensor, tgt: torch.Tensor) -> float:
    """高频误差比 = 重建丢失的高频能量 / 目标高频能量。0=完美保高频，1=高频全丢。"""
    low = lambda z: F.avg_pool2d(z, 5, 1, 2)
    eh = (rec - low(rec)) - (tgt - low(tgt))
    return float((eh ** 2).mean() / ((tgt - low(tgt)) ** 2).mean().clamp_min(1e-8))


def band_psnr(rec: torch.Tensor, tgt: torch.Tensor, y0, y1, x0, x1, eps: float = 1e-12) -> float:
    e = ((rec - tgt) ** 2)[:, :, y0:y1, x0:x1]
    return 10.0 * math.log10(1.0 / max(float(e.mean()), eps))


def tile_psnr_map(rec: torch.Tensor, tgt: torch.Tensor, tile: int = 64):
    """返回 (nt,nt) 的每格 PSNR，用于定位是哪一格坏了。"""
    _, _, H, W = rec.shape
    nt = H // tile
    m = np.zeros((nt, nt), np.float32)
    for r in range(nt):
        for c in range(nt):
            m[r, c] = band_psnr(rec, tgt, r * tile, (r + 1) * tile, c * tile, (c + 1) * tile)
    return m


def seam_scan(rec: torch.Tensor, tgt: torch.Tensor, res: int, tile: int = 64, w: int = 6):
    """沿每条内部网格线取 ±w 像素带，与内部参考带比较，量化"接缝惩罚"。

    返回 dict：vertical(每条竖线带的 PSNR), horizontal, interior,
              seam_contrast = interior - mean(seam bands)（越大越说明接缝在拖后腿）。
    """
    lines = list(range(tile, res, tile))
    vbands, hbands = [], []
    for x in lines:
        vbands.append(band_psnr(rec, tgt, 0, res, max(0, x - w), min(res, x + w)))
        hbands.append(band_psnr(rec, tgt, max(0, x - w), min(res, x + w), 0, res))
    b1 = tile // 4
    interior = band_psnr(rec, tgt, b1, tile - b1, b1, tile - b1)  # 首个网格内部带
    seam_mean = float(np.mean(vbands + hbands)) if (vbands or hbands) else interior
    return dict(vertical=vbands, horizontal=hbands, interior=interior,
                seam_mean=seam_mean, seam_contrast=interior - seam_mean)


# ---------------------------------------------------------------- 诊断器
class Diag:
    def __init__(self, name: str, save_dir: str | None = None):
        self.name = name
        self.save_dir = save_dir
        self.stages: list[dict] = []
        self.events: list[dict] = []
        self.flags: list[dict] = []
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

    # -- 张量打点 --------------------------------------------------------
    def check(self, tag: str, t: torch.Tensor, extra: dict | None = None) -> torch.Tensor:
        a = _np(t).astype(np.float64)
        rec = dict(tag=tag, shape=list(a.shape),
                   min=float(np.nanmin(a)), max=float(np.nanmax(a)),
                   mean=float(np.nanmean(a)), std=float(np.nanstd(a)),
                   nan=int(np.isnan(a).sum()), inf=int(np.isinf(a).sum()))
        if extra:
            rec.update(extra)
        self.stages.append(rec)
        if rec["nan"] > 0 or rec["inf"] > 0:
            self.flag(tag, f"NaN/Inf detected: nan={rec['nan']} inf={rec['inf']}")
        if rec["std"] < 1e-3:
            self.flag(tag, f"degenerate/constant (std={rec['std']:.2e})")
        if 0.0 <= rec["min"] and rec["max"] <= 1.0:
            sat = float(((a <= 1e-4) | (a >= 1 - 1e-4)).mean())
            if sat > 0.5:
                self.flag(tag, f"saturated {sat:.1%} of pixels at 0/1")
        return t

    def check_prims(self, tag: str, mu: torch.Tensor, sig: torch.Tensor, h: torch.Tensor):
        """专门检查函数基元：μ 是否塌缩、σ 是否退化到钳位边界。"""
        mu_np = _np(mu)
        sig_np = _np(sig)
        self.check(tag + ".mu", mu)
        self.check(tag + ".sigma", sig)
        self.check(tag + ".h", h)
        # μ 空间分布塌缩（各槽位几乎重合）
        mu_std = float(np.mean(mu_np.std(axis=1)))  # 跨槽位位置散布
        if mu_std < 0.02:
            self.flag(tag, f"μ collapsed across slots (mu_std={mu_std:.3f}) — primitives all in center")
        # σ 贴边比例（clamp 0.05 / 0.6）
        frac_lo = float((sig_np <= 0.051).mean())
        frac_hi = float((sig_np >= 0.599).mean())
        if frac_lo > 0.5 or frac_hi > 0.5:
            self.flag(tag, f"σ degenerate: {frac_lo:.1%} at lower / {frac_hi:.1%} at upper clamp")
        return mu_std

    # -- 杂项 -----------------------------------------------------------
    def flag(self, tag: str, msg: str):
        self.flags.append(dict(tag=tag, msg=msg))

    def event(self, **kv):
        self.events.append(kv)

    def dump(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        json.dump(dict(name=self.name, stages=self.stages, events=self.events,
                       flags=self.flags), open(path, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)

    def summary(self) -> str:
        lines = [f"[Diag:{self.name}] stages={len(self.stages)} events={len(self.events)} flags={len(self.flags)}"]
        for f in self.flags:
            lines.append(f"  ⚠ {f['tag']}: {f['msg']}")
        if not self.flags:
            lines.append("  ✓ no anomalies flagged")
        return "\n".join(lines)


# ---------------------------------------------------------------- 可视化
def save_tile_psnr_png(psnr_map: np.ndarray, path: str, title: str = "", vmin=None, vmax=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4, 4))
        im = ax.imshow(psnr_map, cmap="viridis", vmin=vmin, vmax=vmax)
        for (i, j), v in np.ndenumerate(psnr_map):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="w", fontsize=10)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)
        return True
    except Exception as e:  # pragma: no cover
        np.save(path.replace(".png", ".npy"), psnr_map)
        print(f"[save_tile_psnr_png] matplotlib failed ({e}); saved .npy instead")
        return False


def save_error_panel(tgt: torch.Tensor, arms: dict, path: str, title: str = ""):
    """tgt: (3,H,W). arms: {name: (3,H,W)}. 每行一个 arm 的 RGB + |err| 热图。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(arms) + 1
        fig, axes = plt.subplots(n, 2, figsize=(6, 3 * n))
        def rgb(x):
            return np.clip(_np(x).transpose(1, 2, 0), 0, 1)
        axes[0, 0].imshow(rgb(tgt)); axes[0, 0].set_title("GT"); axes[0, 0].axis("off")
        axes[0, 1].imshow(rgb(tgt)); axes[0, 1].axis("off")
        for i, (nm, rec) in enumerate(arms.items(), start=1):
            axes[i, 0].imshow(rgb(rec)); axes[i, 0].set_title(nm); axes[i, 0].axis("off")
            err = np.abs(_np(rec) - _np(tgt)).mean(0)
            im = axes[i, 1].imshow(err, cmap="hot", vmin=0, vmax=float(max(0.05, err.max())))
            axes[i, 1].set_title(f"|err| (max {err.max():.3f})"); axes[i, 1].axis("off")
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)
        return True
    except Exception as e:  # pragma: no cover
        print(f"[save_error_panel] matplotlib failed ({e})")
        return False
