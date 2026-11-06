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
    "red", "orange", "yellow", "green", "mint",
    "cyan", "blue", "purple", "magenta", "pink",
]
# v0.5 修正：旧命名 hue8="gray"/hue9="brown" 与实际色（品红/粉）不符；
# hue4 实际是 H≈146°（春绿），改叫 "mint"。下面 10 个名字按实测 HSV 色相顺序排列。
SHAPE_NAMES = ["cube", "cylinder", "sphere", "capsule"]
# ⚠️ v0.5 修正：数据集里 shape 下标实际是 0=cube, 1=cylinder, 2=sphere, 3=capsule。
# v0.3/v0.4 写成 ["cube","sphere","cylinder","capsule"]，导致 sphere/cylinder 两个
# 名字长期对调（文本说 "sphere" 实际渲染出圆柱）。已用真值图逐张核对。
# 尺寸：必须用**单 token**名字。旧写法 "very small"/"medium small"/"medium large" 是
# 多词，而词表按空格切 → "very" 不在词表里变成 <unk>，直接污染"尺寸"这个因子。
SIZE_NAMES = [
    "tiny", "very_small", "small", "medium_small",
    "medium", "medium_large", "large", "huge",
]
ANGLE_DEG = [-30, -25.7, -21.4, -17.1, -12.9, -8.6, -4.3, 0, 4.3, 8.6, 12.9, 17.1, 21.4, 25.7, 30]

# 朝向的**离散 token**。不要用角度数值：`-17.1` 这类小数会被 SimpleVocab 的
# 数字归一化规则漏掉 → 变成 <unk> → 朝向信息**完全没有进入文本**。
# v0.3/v0.4 就是这个状态：所有朝向不同的图共用同一个 <unk> token，
# 所以"朝向可控"从来没有被真正测试过（模型只可能学到无条件分布）。
ORIENT_NAMES = [f"rot{i}" for i in range(15)]


def orientation_phrase(i: int) -> str:
    """朝向 → 文本短语。用离散 token（rot0..rot14）而不是角度数值。"""
    return f"facing {ORIENT_NAMES[int(i)]}"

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
        parts.append(orientation_phrase(factors["orientation"]))
    if not parts:
        parts.append("a shape")
    return " ".join(parts)


def render_selective(factors: dict, keep: set[str] | None = None) -> str:
    """按**显式指定**保留哪些因子来渲染文本（部分条件评估用，确定性）。

    keep 取值：{"size","obj_hue","shape","floor","wall","orient"}。
    None 或全集 = 完整描述；空集 = "a shape"。
    与 `render_text(omit_prob=...)` 的区别：这里是"我要精确控制保留哪几个"，
    评估时必须确定性，不能用随机省略。
    """
    if keep is None:
        keep = {"size", "obj_hue", "shape", "floor", "wall", "orient"}
    parts = []
    obj = []
    if "size" in keep:
        obj.append(SIZE_NAMES[factors["scale"]])
    if "obj_hue" in keep:
        obj.append(HUE_NAMES[factors["object_hue"]])
    if "shape" in keep:
        obj.append(SHAPE_NAMES[factors["shape"]])
    if obj:
        parts.append("a " + " ".join(obj))
    if "floor" in keep:
        parts.append(f"on a {HUE_NAMES[factors['floor_hue']]} floor")
    if "wall" in keep:
        parts.append(f"in front of a {HUE_NAMES[factors['wall_hue']]} wall")
    if "orient" in keep:
        parts.append(orientation_phrase(factors["orientation"]))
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
    words += HUE_NAMES + SHAPE_NAMES + SIZE_NAMES + ORIENT_NAMES
    return SimpleVocab(words)


@dataclass
class ShapesConfig:
    h5_path: str = r"D:\Pi\data\raw\3dshapes.h5"
    cache_dir: str = r"D:\Pi\data\prepared"
    subset_size: int = 100
    seed: int = 0
    image_size: int = 64
    # 外部预置下标池（A 类留出实验用）。若给定，ShapesSubset 用这批 h5 行号作为
    # 数据池来源，而不是 prepare_subset 的随机抽取；train/val 仍从该池里
    # 用 pool_split 不相交切分。None = 保持旧行为完全不变。
    preset_indices: np.ndarray | None = None
    # 训练/验证从同一个池子里**不相交**地切分。
    # 注意：v0.3/v0.4 的 `ShapesSubset(train=False)` 其实用的是训练集本身
    # （prepare_subset 不看 train 标志），所以历史 PSNR 都是在训练图上报的，
    # 偏乐观。v0.5 起改为真正留出。
    val_frac: float = 0.02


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


def load_subset_rows(h5_path: str, indices: np.ndarray,
                     cache_dir: str | None = None, cache_key: str | None = None,
                     max_span: int = 8192, verbose: bool = False) -> tuple:
    """从 h5 读取**指定的行号**作为子集。返回 (images uint8, labels 解码下标)。

    ⚠️ 内存安全版（v0.6 修 bug）
    ----------------------------
    旧实现 `f["images"][srt]` 是**散点花式索引**。3dshapes.h5 的 images 是
    gzip 压缩 + 分块 (15000,4,4,1)（共 24,576 chunk）。对压缩分块数据集做散点
    索引会触发 h5py 反复解压大量 chunk 并分配巨大内部缓冲：38,400 个离散行
    （真实数据仅 471 MB）实测把**虚拟内存顶到 26.6 GiB**，在 16 GB 机器上直接
    触发 Windows 资源耗尽、拖垮 DWM / Explorer / webview → 整机白屏 / 重启。

    新做法：把目标行号**升序排好**，按「span 上限」切成若干段，每段用
    ``ds[lo:hi]`` **连续切片**读取（h5py 对流式连续切片高效且内存有界），
    再从该段里按相对下标取出需要的那几行。峰值内存 ≈ max_span×64×64×3 字节
    （默认 8192 行 ≈ 100 MB），与目标总数无关。

    indices : 一维 int，h5 行号（任意顺序；输出保持与输入相同的顺序）。
    cache_dir / cache_key : 若给定，结果缓存成 ``data/prepared/img_<key>.npy`` +
        ``lab_<key>.npy``，重复构造 dataset（train+val）时不再读 h5；先写 .tmp
        再原子 os.replace，避免中断留下半截缓存文件。
    max_span : 单次连续切片的行数上限（控制峰值内存）。
    """
    import h5py

    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    n = len(idx)
    cache_ip = cache_lp = None
    if cache_dir and cache_key:
        os.makedirs(cache_dir, exist_ok=True)
        cache_ip = os.path.join(cache_dir, f"img_{cache_key}.npy")
        cache_lp = os.path.join(cache_dir, f"lab_{cache_key}.npy")
        if os.path.exists(cache_ip) and os.path.exists(cache_lp):
            if verbose:
                print(f"[load_subset_rows] cache hit {cache_key}")
            return np.load(cache_ip), np.load(cache_lp)

    order = np.argsort(idx, kind="stable")
    srt = idx[order]
    imgs = np.empty((n, 64, 64, 3), dtype=np.uint8)

    with h5py.File(h5_path, "r") as f:
        ds = f["images"]
        raw_labels = np.asarray(f["labels"][:])        # 480000×6 float64 ≈ 23 MB
        i = 0
        n_batches = 0
        while i < n:
            lo = int(srt[i])
            j = i
            while j < n and (int(srt[j]) - lo) < max_span:   # 在 span 上限内尽量多装
                j += 1
            hi = int(srt[j - 1]) + 1
            span = np.asarray(ds[lo:hi], dtype=np.uint8)     # 连续切片：内存有界
            sel = srt[i:j] - lo
            imgs[order[i:j]] = span[sel]
            del span
            n_batches += 1
            i = j
        if verbose:
            print(f"[load_subset_rows] {n} rows in {n_batches} spans "
                  f"(max_span={max_span}, peak≈{max_span*64*64*3/1e6:.0f} MB)")

    lab_idx = decode_labels(np.asarray(raw_labels[idx], dtype=np.float64))
    del raw_labels

    if cache_dir and cache_key:
        for path, arr in ((cache_ip, imgs), (cache_lp, lab_idx)):
            tmp = path + ".tmp"
            # 用文件句柄写，避免 np.save 给非 .npy 结尾的路径自动再补一个 .npy
            with open(tmp, "wb") as fh:
                np.save(fh, arr)
            os.replace(tmp, path)
        if verbose:
            print(f"[load_subset_rows] cached -> {cache_ip}")
    return imgs, lab_idx


def factor_dict(lab) -> dict:
    """label 行（6 个因子下标）→ render_text 需要的 dict。"""
    return {
        "floor_hue": int(lab[0]),
        "wall_hue": int(lab[1]),
        "object_hue": int(lab[2]),
        "scale": int(lab[3]),
        "shape": int(lab[4]),
        "orientation": int(lab[5]),
    }


def pool_split(n: int, seed: int, val_frac: float):
    """把池子 [0,n) 用固定种子切成不相交的 (train_idx, val_idx)。

    排序后再切，保证结果与数据访问顺序无关、可复现。
    """
    rng = np.random.default_rng(seed + 777)
    perm = rng.permutation(n)
    n_val = max(1, int(round(n * val_frac))) if val_frac > 0 else 0
    val_idx = np.sort(perm[:n_val]).astype(np.int64)
    tr_idx = np.sort(perm[n_val:]).astype(np.int64)
    return tr_idx, val_idx


class ShapesSubset(Dataset):
    """返回 (image_float, text_ids, text_mask, factors)。

    split: "train" / "val"（不相交）。不给则按 train 标志决定。
    omit_prob: 训练时随机省略因子词的概率（部分条件训练用）。
    """

    def __init__(self, cfg: ShapesConfig, omit_prob: float = 0.0, train: bool = True,
                 split: str | None = None, seed_offset: int = 0):
        # 外部预置下标池：直接读指定 h5 行号，跳过 prepare_subset 的随机抽取。
        # 结果缓存到 data/prepared（key 由下标内容哈希得到），这样 train/val 两个
        # dataset 复用同一份缓存，不会各自再从 h5 读一遍。
        if cfg.preset_indices is not None:
            import hashlib
            _arr = np.asarray(cfg.preset_indices, dtype=np.int64).reshape(-1)
            _key = (f"preset_{len(_arr)}_"
                    f"{hashlib.sha1(np.sort(_arr).tobytes()).hexdigest()[:12]}")
            self.imgs_all, self.labels_all = load_subset_rows(
                cfg.h5_path, _arr, cache_dir=cfg.cache_dir, cache_key=_key)
        else:
            self.imgs_all, self.labels_all = prepare_subset(cfg)
        split = split or ("train" if train else "val")
        tr_idx, val_idx = pool_split(len(self.imgs_all), cfg.seed, cfg.val_frac)
        self.indices = tr_idx if split == "train" else val_idx
        self.vocab = build_default_vocab()
        self.omit_prob = omit_prob
        self.train = (split == "train")
        self.rng = np.random.default_rng(cfg.seed + seed_offset + (0 if self.train else 999))
        self.epoch = 0

    def set_epoch(self, e: int):
        """换 epoch 时重置文本 RNG，让同一张图在不同 epoch 拿到不同的省略模式。"""
        self.epoch = e
        self.rng = np.random.default_rng(1000 * (self.epoch + 1) + (0 if self.train else 999))

    def __len__(self):
        return len(self.indices)

    @property
    def labels(self):
        return self.labels_all[self.indices]

    @property
    def imgs(self):
        return self.imgs_all[self.indices]

    def __getitem__(self, j):
        import torch
        i = int(self.indices[j])
        img = self.imgs_all[i]                 # (64,64,3) uint8
        lab = self.labels_all[i]
        f = factor_dict(lab)
        if self.train:
            text = render_text(f, self.omit_prob, self.rng)
        else:
            # 验证集永远用**完整**文本，保证评估可复现
            text = render_text(f, 0.0, None)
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
    """⚠️ 已废弃（v0.5）：本实现有两个 bug，实测颜色还原准确率 wall=0.20 / object=0.20。

    · 墙色取了 `row_mode[:0.18*h]`（那 11 行是天空，恒定色）→ 墙色调色板退化成常数；
    · 物体掩码用 `d > 40.0`，但输入是 [0,1] 浮点（norm 最大 ~1.7）→ 永远不触发。
    请改用 `pi.eval.metrics.classify_colors`（固定相机区域掩码 + hue 方向判级，
    真实图 floor/wall=1.00、object=0.85）。保留此函数仅为兼容历史脚本。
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

