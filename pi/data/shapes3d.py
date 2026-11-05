"""3D Shapes 数据管线：h5 → memmap 子集 + 文本渲染 + 因子真值。

3D Shapes 每张图只有 3 个主色（地面 / 墙面 / 物体）+ 一点着色，所以颜色类
oracle 可以用无训练的聚类直接算出来（见 color_oracle），不需要训分类器。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np

try:
    from torch.utils.data import Dataset
except ImportError:          # 允许在没有 torch 的环境里预览渲染结果
    class Dataset:  # type: ignore
        pass

HUE_NAMES = [
    "red", "orange", "yellow", "green", "cyan",
    "blue", "purple", "pink", "gray", "brown",
]
SHAPE_NAMES = ["cube", "sphere", "cylinder", "capsule"]
SIZE_NAMES = [
    "tiny", "very small", "small", "medium small",
    "medium", "medium large", "large", "huge",
]
ANGLE_DEG = [-30, -25.7, -21.4, -17.1, -12.9, -8.6, -4.3, 0, 4.3, 8.6, 12.9, 17.1, 21.4, 25.7, 30]

# 因子顺序（与 3dshapes.h5 的 label 一致）
# label: [floor_hue, wall_hue, object_hue, scale, shape, orientation]
FACTOR_NAMES = ["floor_hue", "wall_hue", "object_hue", "scale", "shape", "orientation"]
FACTOR_SIZES = [10, 10, 10, 8, 4, 15]


def render_text(factors, omit_prob: float = 0.0, rng: np.random.Generator | None = None) -> str:
    """factors: dict -> 文本描述。

    省略部分因子的概率（omit_prob）是"部分条件"的来源，也是"求交"语义的基础。
    """
    rng = rng or np.random.default_rng(0)
    parts = []
    obj = []
    if rng.random() >= omit_prob:
        obj.append(SIZE_NAMES[factors["scale"]])
    if rng.random() >= omit_prob:
        obj.append(HUE_NAMES[factors["object_hue"]])
    if rng.random() >= omit_prob:
        obj.append(SHAPE_NAMES[factors["shape"]])
    if obj:
        parts.append("a " + " ".join(obj))
    if rng.random() >= omit_prob:
        parts.append(f"on a {HUE_NAMES[factors['floor_hue']]} floor")
    if rng.random() >= omit_prob:
        parts.append(f"in front of a {HUE_NAMES[factors['wall_hue']]} wall")
    if rng.random() >= omit_prob:
        parts.append(f"facing {ANGLE_DEG[factors['orientation']]} degrees")
    if not parts:
        parts.append("a shape")
    return " ".join(parts)


class SimpleVocab:
    """空白切分的小词表（数字统一成 N）。"""

    def __init__(self, words):
        self.itos = ["<pad>", "<unk>", "N"] + sorted(set(words))
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text: str, max_len: int = 24):
        ids = []
        for w in text.split():
            w = w.strip(",.")
            if re.fullmatch(r"\d+", w):
                w = "N"
            ids.append(self.stoi.get(w, 1))
        ids = ids[:max_len]
        mask = [True] * len(ids)
        pad = max_len - len(ids)
        ids = ids + [0] * pad
        mask = mask + [False] * pad
        return ids, mask


def build_default_vocab(max_len: int = 24) -> SimpleVocab:
    words = ["a", "on", "in", "front", "of", "floor", "wall", "facing", "degrees", "shape"]
    words += HUE_NAMES + SHAPE_NAMES + SIZE_NAMES
    return SimpleVocab(words)


@dataclass
class ShapesConfig:
    h5_path: str = r"D:\Pi\data\raw\3dshapes.h5"
    cache_dir: str = r"D:\Pi\data\prepared"
    subset_size: int = 100
    seed: int = 0
    image_size: int = 64


def prepare_subset(cfg: ShapesConfig):
    """把 h5 解出来，取一个小子集存成 npy（uint8）。返回 (images, labels)。"""
    os.makedirs(cfg.cache_dir, exist_ok=True)
    img_path = os.path.join(cfg.cache_dir, f"img_{cfg.subset_size}_{cfg.seed}.npy")
    lab_path = os.path.join(cfg.cache_dir, f"lab_{cfg.subset_size}_{cfg.seed}.npy")

    if os.path.exists(img_path) and os.path.exists(lab_path):
        return np.load(img_path), np.load(lab_path)

    import h5py
    with h5py.File(cfg.h5_path, "r") as f:
        imgs = f["images"]
        labels = f["labels"][:]
        n_total = imgs.shape[0]
        rng = np.random.default_rng(cfg.seed)
        idx = rng.choice(n_total, size=cfg.subset_size, replace=False)
        idx.sort()
        sub = np.asarray(imgs[idx], dtype=np.uint8)
        lab_idx = decode_labels(labels[idx])
    np.save(img_path, sub)
    np.save(lab_path, lab_idx)
    return sub, lab_idx


class ShapesSubset(Dataset):
    """返回 (image_float, text_ids, text_mask, factors)"""

    def __init__(self, cfg: ShapesConfig, omit_prob: float = 0.0, train: bool = True):
        self.imgs, self.labels = prepare_subset(cfg)
        self.vocab = build_default_vocab()
        self.omit_prob = omit_prob
        self.train = train
        self.rng = np.random.default_rng(cfg.seed + (0 if train else 999))

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        import torch
        img = self.imgs[i]                     # (64,64,3) uint8
        lab = self.labels[i]
        f = {
            "floor_hue": int(lab[0]),
            "wall_hue": int(lab[1]),
            "object_hue": int(lab[2]),
            "scale": int(lab[3]),
            "shape": int(lab[4]),
            "orientation": int(lab[5]),
        }
        text = render_text(f, self.omit_prob, self.rng if self.train else np.random.default_rng(i))
        ids, mask = self.vocab.encode(text)
        x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return (
            x,
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(mask, dtype=torch.bool),
            torch.tensor([lab[0], lab[1], lab[2], lab[3], lab[4], lab[5]], dtype=torch.long),
        )


# --------------------------------------------------------------------------
# 标签：h5 里存的是连续值，要还原成因子下标
#   hue: 0, 0.1, ... 0.9 (10)   scale: 0.75, 0.8214, ... 1.25 (8)
#   shape: 0..3 (4)              orientation: -30, -25.71, ... 30 (15)
# --------------------------------------------------------------------------
def decode_labels(labels: np.ndarray) -> np.ndarray:
    """连续标签 → 因子下标，shape 同输入。"""
    lab = np.asarray(labels, dtype=np.float64)
    out = np.zeros_like(lab, dtype=np.int64)
    out[:, 0] = np.round(lab[:, 0] / 0.1).astype(np.int64)          # floor_hue
    out[:, 1] = np.round(lab[:, 1] / 0.1).astype(np.int64)          # wall_hue
    out[:, 2] = np.round(lab[:, 2] / 0.1).astype(np.int64)          # object_hue
    out[:, 3] = np.round((lab[:, 3] - 0.75) * 14).astype(np.int64)  # scale
    out[:, 4] = np.round(lab[:, 4]).astype(np.int64)                # shape
    out[:, 5] = np.round((lab[:, 5] + 30.0) * 14.0 / 60.0).astype(np.int64)  # orientation
    return out


# --------------------------------------------------------------------------
# 无训练的颜色 oracle
# --------------------------------------------------------------------------
def _kmeans_colors(img: np.ndarray, k: int = 3, iters: int = 20):
    """img: (H,W,3) float in [0,1] -> (k,3) 中心颜色, (H,W) 簇分配图

    64×64 只有 4096 个像素，直接全量 k-means，无需下采样。
    """
    h, w, _ = img.shape
    px = img.reshape(-1, 3)
    order = np.argsort(px.sum(1))
    centers = px[order[[int(len(order) * (i + 0.5) / k) for i in range(k)]].copy()]
    for _ in range(iters):
        d = ((px[:, None, :] - centers[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        for i in range(k):
            if (lab == i).any():
                centers[i] = px[lab == i].mean(0)
    return centers, lab.reshape(h, w)


def _modal_color(pixels: np.ndarray, bins: int = 8) -> np.ndarray:
    """一组像素的众数颜色（抗光照梯度）。"""
    if len(pixels) == 0:
        return np.zeros(3, dtype=np.float32)
    q = np.clip((pixels * (bins - 1)).round().astype(int), 0, bins - 1)
    keys = q[:, 0] * bins * bins + q[:, 1] * bins + q[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    best = uniq[counts.argmax()]
    return pixels[keys == best].mean(0).astype(np.float32)


def extract_colors(img: np.ndarray):
    """从一张 3D Shapes 图里提取 (物体色, 地面色, 墙面色)。

    真实布局（见 runs/realshapes_preview.png）：
      · 墙在画面上方，并且延伸到画面左右两侧
      · 地面是中间偏下的梯形
      · 物体是中心的一个紧致色块
    所以不能用"下条带=地面"的朴素假设。改用：
      · 逐行众数 = 该行的背景（墙或地面），因为物体只占很小面积
      · 中心竖条的上端众数 → 墙色；下端众数 → 地面色
      · 与所在行背景差异大的像素 → 物体
    """
    h, w, _ = img.shape
    cx0, cx1 = int(0.30 * w), int(0.70 * w)
    strip = img[:, cx0:cx1]
    row_mode = np.stack([_modal_color(strip[y]) for y in range(h)])       # (h,3)

    wall_c = _modal_color(row_mode[: max(1, int(0.18 * h))])
    floor_c = _modal_color(row_mode[int(0.88 * h):])
    if len(row_mode[int(0.88 * h):]) == 0:
        floor_c = wall_c

    bg = row_mode[:, None, :]
    d = np.linalg.norm(img - bg, axis=-1)
    obj_mask = d > 40.0
    if obj_mask.sum() < 15:
        obj_c = np.zeros(3, dtype=np.float32)
    else:
        obj_c = _modal_color(img[obj_mask])

    return obj_c, floor_c, wall_c


def build_palette(imgs: np.ndarray, labels_idx: np.ndarray, max_samples: int = 300):
    """用已知真值 + 颜色提取，构建 3 个角色各自的 10×3 调色板（RGB ∈ [0,1]）。"""
    acc = {"floor": np.zeros((10, 3)), "wall": np.zeros((10, 3)), "object": np.zeros((10, 3))}
    cnt = {"floor": np.zeros(10), "wall": np.zeros(10), "object": np.zeros(10)}
    n = min(len(imgs), max_samples)
    for i in range(n):
        obj_c, floor_c, wall_c = extract_colors(imgs[i].astype(np.float32) / 255.0)
        for color, role, fi in ((obj_c, "object", 2), (floor_c, "floor", 0), (wall_c, "wall", 1)):
            k = int(labels_idx[i, fi])
            acc[role][k] += color
            cnt[role][k] += 1
    for role in acc:
        c = np.maximum(cnt[role], 1)[:, None]
        acc[role] = acc[role] / c
    return acc


def color_oracle(img: np.ndarray, palette: dict):
    """用调色板把图像还原成 (floor_hue, wall_hue, object_hue) 下标。"""
    obj_c, floor_c, wall_c = extract_colors(img)
    out = []
    for color, role in ((floor_c, "floor"), (wall_c, "wall"), (obj_c, "object")):
        d = np.linalg.norm(palette[role] - color[None], axis=1)
        out.append(int(d.argmin()))
    return out[0], out[1], out[2]

