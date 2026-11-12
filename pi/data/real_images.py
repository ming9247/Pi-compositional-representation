"""真实图片数据集：从风格文件夹递归找图，居中裁方 + 缩放，返回 [0,1] 张量。"""

from __future__ import annotations

import os

import numpy as np
import torch
from PIL import Image

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def list_images(folder: str) -> list[str]:
    out = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(IMG_EXT):
                out.append(os.path.join(root, f))
    return sorted(out)


def load_image_tensor(path: str, size: int = 256) -> torch.Tensor:
    """居中裁成正方形并缩放到 size×size，返回 (3,size,size) ∈ [0,1]。"""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    im = im.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)
    arr = np.asarray(im).astype("float32") / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()
