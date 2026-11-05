"""程序化生成的"3D Shapes 风格"合成数据集。

用途
----
· 不依赖任何下载，立刻可以验证架构
· 6 个因子的真值完全已知（地面色/墙面色/物体色/尺寸/形状/朝向），
  可以直接当作 oracle，也可以用来生成带真值噪声的数据
· 之后与真实 3D Shapes 对照，检验结论是否跨数据源成立

图像构成：上半是墙面，下半是地面，中间一个带光照和投影的物体
（cube / sphere / cylinder / capsule），大小和朝向由因子控制。
"""

from __future__ import annotations

import numpy as np

try:
    from torch.utils.data import Dataset
except ImportError:          # 允许在没有 torch 的环境里预览渲染结果
    class Dataset:  # type: ignore
        pass

from pi.data.shapes3d import ANGLE_DEG, HUE_NAMES, SHAPE_NAMES, SIZE_NAMES, SimpleVocab, render_text

# 10 个 hue 对应的 RGB（与 3D Shapes 观感接近）
HUE_RGB = np.array([
    [0.86, 0.14, 0.14],   # red
    [0.92, 0.51, 0.13],   # orange
    [0.92, 0.85, 0.16],   # yellow
    [0.16, 0.65, 0.20],   # green
    [0.16, 0.78, 0.78],   # cyan
    [0.16, 0.25, 0.85],   # blue
    [0.52, 0.20, 0.78],   # purple
    [0.90, 0.42, 0.62],   # pink
    [0.55, 0.55, 0.55],   # gray
    [0.45, 0.28, 0.13],   # brown
], dtype=np.float32)


def _shade(base: np.ndarray, light_dir: float, ambient: float = 0.55) -> np.ndarray:
    """带方向光照的着色（简单朗伯模型）。light_dir ∈ [-1,1]，-1 光从左，+1 从右。"""
    lx = light_dir
    lz = 0.75
    n = np.linalg.norm(np.array([lx, 0.0, lz]))
    lx, lz = lx / n, lz / n
    lam = np.clip(lz, 0.0, 1.0) * 0.6 + np.clip(lx, 0.0, 1.0) * 0.4
    return np.clip(base * (ambient + (1 - ambient) * lam), 0, 1)

def _object_mask(shape: int, size: int, orient: int, res: int = 64):
    """返回 (mask, normal_x, depth) —— 物体在画面上的轮廓与表面法线。"""
    cy = int(res * 0.60)
    half = max(3, int(res * (0.055 + 0.020 * size)))   # size 0..7 → 半宽约 4..13 px
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    cx = res / 2.0

    theta = np.deg2rad(ANGLE_DEG[orient])
    if shape == 0:      # cube：正面方形 + 朝向决定可见宽度
        w = half * (0.78 + 0.22 * abs(np.cos(theta)))
        h = half * 0.95
        mask = (np.abs(xx - cx) < w) & (np.abs(yy - cy) < h)
        nz = np.clip((yy - (cy - h)) / (2 * h), 0, 1)
        nx = np.full_like(nz, np.sin(theta) * 0.55)
    elif shape == 1:    # sphere
        r = half * 0.95
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        mask = d2 < r * r
        nz = np.sqrt(np.clip(1 - d2 / (r * r), 0, 1))
        nx = (xx - cx) / max(r, 1e-6) * 0.8
    elif shape == 2:    # cylinder：矩形柱体 + 椭圆顶面
        w = max(1.0, half * 0.62)
        h = half * 1.05
        body = (np.abs(xx - cx) < w) & (np.abs(yy - cy) < h)
        top = (((xx - cx) / w) ** 2 + ((yy - (cy - h)) / (w * 0.55)) ** 2) < 1
        mask = body | top
        nz = np.where(top, 1.0, np.clip((yy - (cy - h)) / (2 * h), 0, 1))
        nx = np.full_like(nz, np.sin(theta) * 0.35)
    else:               # capsule：柱体 + 上下两个半球
        w = max(1.0, half * 0.55)
        h = half * 1.00
        body = (np.abs(xx - cx) < w) & (np.abs(yy - cy) < h)
        cap_t = (((xx - cx) / w) ** 2 + ((yy - (cy - h)) / w) ** 2) < 1
        cap_b = (((xx - cx) / w) ** 2 + ((yy - (cy + h)) / w) ** 2) < 1
        mask = body | cap_t | cap_b
        d = ((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2
        nz = np.sqrt(np.clip(1 - d, 0, 1))
        nx = (xx - cx) / max(w, 1e-6) * 0.6

    depth = np.where(mask, np.clip(0.4 + 0.6 * nz, 0, 1), 0.0)
    return mask, nx, depth


def render_image(factors: dict, res: int = 64, rng: np.random.Generator | None = None) -> np.ndarray:
    """返回 (res,res,3) float32 ∈ [0,1]。"""
    rng = rng or np.random.default_rng(0)
    wall = HUE_RGB[factors["wall_hue"]]
    floor = HUE_RGB[factors["floor_hue"]]
    obj = HUE_RGB[factors["object_hue"]]

    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    horizon = int(res * 0.58)
    img = np.where((yy < horizon)[..., None], wall[None, None, :], floor[None, None, :])

    # 地面带一点透视明暗
    fl = np.clip((yy - horizon) / max(res - horizon, 1), 0, 1)
    img = img * (0.88 + 0.18 * fl)[..., None]

    mask, nx, depth = _object_mask(factors["shape"], factors["scale"], factors["orientation"], res)
    light = np.sin(np.deg2rad(ANGLE_DEG[factors["orientation"]])) * 0.9
    shaded = _shade(obj[None, None, :], light)
    shaded = shaded * (0.65 + 0.35 * depth)[..., None]

    # 投影阴影：物体正下方的一个小椭圆
    cx = res / 2.0
    half = max(3, int(res * (0.055 + 0.020 * factors["scale"])))
    sy = res * 0.60 + half * 1.15
    shadow = (((xx - cx) / (half * 1.15)) ** 2 + ((yy - sy) / (half * 0.42)) ** 2) < 1
    img = img * (0.74 + 0.26 * (~shadow))[..., None]

    img = np.where(mask[..., None], shaded, img)
    img = img + rng.normal(0, 0.006, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def make_dataset(n: int, seed: int = 0, res: int = 64):
    """生成 (images uint8, labels int64[n,6])。"""
    rng = np.random.default_rng(seed)
    imgs = np.zeros((n, res, res, 3), dtype=np.uint8)
    labels = np.zeros((n, 6), dtype=np.int64)
    for i in range(n):
        f = {
            "floor_hue": int(rng.integers(0, 10)),
            "wall_hue": int(rng.integers(0, 10)),
            "object_hue": int(rng.integers(0, 10)),
            "scale": int(rng.integers(0, 8)),
            "shape": int(rng.integers(0, 4)),
            "orientation": int(rng.integers(0, 15)),
        }
        img = render_image(f, res, rng)
        imgs[i] = (img * 255).astype(np.uint8)
        labels[i] = [f["floor_hue"], f["wall_hue"], f["object_hue"], f["scale"], f["shape"], f["orientation"]]
    return imgs, labels


class SyntheticShapes(Dataset):
    """与 ShapesSubset 同接口，可直接替换使用。"""

    def __init__(self, n=100, seed=0, res=64, omit_prob=0.0, train=True, cache_dir=r"D:\Pi\data\prepared"):
        import os
        os.makedirs(cache_dir, exist_ok=True)
        p = os.path.join(cache_dir, f"syn_{n}_{seed}_{res}.npz")
        if os.path.exists(p):
            d = np.load(p)
            imgs, labels = d["imgs"], d["labs"]
        else:
            imgs, labels = make_dataset(n, seed, res)
            np.savez_compressed(p, imgs=imgs, labs=labels)
        self.imgs = imgs
        self.labels = labels
        self.vocab = SimpleVocab(
            ["a", "on", "in", "front", "of", "floor", "wall", "facing", "degrees", "shape"]
            + HUE_NAMES + SHAPE_NAMES + SIZE_NAMES
        )
        self.omit_prob = omit_prob
        self.train = train
        self.rng = np.random.default_rng(seed + (0 if train else 999))

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        import torch
        f = {
            "floor_hue": int(self.labels[i][0]),
            "wall_hue": int(self.labels[i][1]),
            "object_hue": int(self.labels[i][2]),
            "scale": int(self.labels[i][3]),
            "shape": int(self.labels[i][4]),
            "orientation": int(self.labels[i][5]),
        }
        text = render_text(f, self.omit_prob, self.rng if self.train else np.random.default_rng(i))
        ids, mask = self.vocab.encode(text)
        x = torch.from_numpy(self.imgs[i]).permute(2, 0, 1).float() / 255.0
        return (
            x,
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(mask, dtype=torch.bool),
            torch.tensor(self.labels[i], dtype=torch.long),
        )
