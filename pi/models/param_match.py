"""三臂参数对齐：搜索不同 width，使各臂总参数量尽量接近目标值（±2%）。"""

from __future__ import annotations

from typing import Callable

import torch.nn as nn


def count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def match_width(build_fn: Callable[[int], nn.Module], target: int,
                lo: int = 160, hi: int = 768, step: int = 16) -> tuple[int, int]:
    """返回 (best_width, best_params)：在 [lo,hi] 上网格搜索使参数最接近 target。"""
    best_w, best_n, best_d = lo, None, None
    for w in range(lo, hi + 1, step):
        n = count(build_fn(w))
        d = abs(n - target)
        if best_d is None or d < best_d:
            best_w, best_n, best_d = w, n, d
    return best_w, best_n
