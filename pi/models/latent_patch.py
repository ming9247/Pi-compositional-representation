"""潜空间 patch 化：把 (B,4,32,32) 的 VAE latent 展成 64 个 token（每个 4×4×4=64 维），
供 arms_v2 的三臂骨干使用；反向 unpatchify 回 latent 供 VAE 解码。

一致性：F.unfold 的块内顺序是 channel-major（c0 的 16 像素、c1 的 16 像素…），
unpatchify 用 F.fold 精确还原，两者必须配对使用。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def patchify(z: torch.Tensor, patch: int = 4) -> torch.Tensor:
    """(B,C,H,W) -> (B, L, C*patch*patch)"""
    t = F.unfold(z, kernel_size=patch, stride=patch)      # (B, C*p*p, L)
    return t.transpose(1, 2).contiguous()


def unpatchify(t: torch.Tensor, C: int = 4, H: int = 32, W: int = 32, patch: int = 4) -> torch.Tensor:
    """(B, L, C*patch*patch) -> (B,C,H,W)"""
    tt = t.transpose(1, 2).contiguous()                   # (B, C*p*p, L)
    return F.fold(tt, output_size=(H, W), kernel_size=patch, stride=patch)
