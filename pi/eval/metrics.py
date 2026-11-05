"""因子可解码性度量（无训练、客观、可复现）。

本模块用**纯 numpy** 实现"因子到底控不控得住"的客观评估，不依赖任何训练好
的模型。核心依据：3D Shapes 是 6 个因子的**完全笛卡尔积**（480000 张），
所以对任意"其他因子固定"的配置，每个因子水平都有**精确存在的真值图**，
可以用"参考真值图近邻判级"给出客观的 level 预测。

四类度量 + 一个组合测试用的单图判级：

1. :func:`reference_nn_accuracy` —— 参考近邻判级
   对每个样本，取目标因子的 N_f 张参考真值图（其他因子 = base 配置），
   算距离、argmin → 预测 level；给出 accuracy / 混淆矩阵 / 每 level 准确率。
   距离可配置：``downsample``（池化到 s×s）+ ``region``（全图 / 只物体区）。
   **必须先在真实留出图上校准**（真值图当"生成图"喂进去，accuracy 应≈1.0）。

2. :func:`profile_monotonicity` —— 距离剖面单调性
   对一条"只改因子 f"的序列，算"相对锚点"的距离剖面与两两距离矩阵，
   再分别与**真实数据剖面**和"理想单调剖面 |level-锚点|"做 Spearman / Pearson。

3. :func:`factor_separability` —— 数据侧可分性上限（ceiling，不涉及模型）
   在真实图上算参考近邻准确率（留一 base 的诚实上限）与类间/类内距离比，
   回答"这个因子在 64×64 像素空间最多能做到多好"。

4. :func:`color_factor_accuracy` —— 颜色三因子
   量化颜色 oracle 本身的上限，并**单独统计同色场景**（floor==wall==object）。

5. :func:`classify_factors` —— 单图因子判级（组合测试用）
   给定一批图 + base 配置，返回每个因子的预测 level 数组。

坐标/索引约定
--------------
h5 的 ``labels`` 是连续值，用 :func:`pi.data.shapes3d.decode_labels` 还原成
因子下标。``images`` 的行序就是笛卡尔积的字典序，最快的轴是 orientation::

    flat = ((((floor*10 + wall)*10 + object)*8 + scale)*4 + shape)*15 + orientation

因此**连续 480 张** = 一个 (floor_hue, wall_hue, object_hue) 下的全部
8 scale × 4 shape × 15 orientation，这是本模块所有参考网格读取的基本单位
（h5 是 gzip 分块压缩，连续块读取比随机单张快 ~40 倍）。

所有图像约定：``(N, 64, 64, 3)``，float32 ∈ [0,1]。距离默认以 0–255 灰度级
报告（即 mean abs diff × 255），便于和项目里已有的真值剖面数字对齐。
"""

from __future__ import annotations

import numpy as np

from pi.data.shapes3d import (  # 只读复用，不修改该文件
    FACTOR_NAMES,
    FACTOR_SIZES,
    HUE_NAMES,
    SHAPE_NAMES,
    SIZE_NAMES,
)

DEFAULT_H5 = r"D:\Pi\data\raw\3dshapes.h5"

COLOR_FACTORS = ("floor_hue", "wall_hue", "object_hue")
PIXEL_FACTORS = ("scale", "shape", "orientation")

# 颜色取色法用的固定参考三元组（需要三色互相区分，便于算掩码/调色板；
# 相机几何与颜色无关，所以任何一张图都能用这套掩码）。
_COLOR_BASE = (0, 3, 6)

# 连续取值约定（与 pi.data.shapes3d.decode_labels 互逆），用于把 level 换算成
# 物理量，进而构造"真值水平距离"。
_SCALE_LO, _SCALE_HI, _SCALE_N = 0.75, 1.25, 8
_ANGLE_LO, _ANGLE_HI, _ANGLE_N = -30.0, 30.0, 15


# ==========================================================================
# 基础工具
# ==========================================================================
def factor_index(factor: str | int) -> int:
    """因子名（或下标）→ 因子下标（0..5）。"""
    if isinstance(factor, (int, np.integer)):
        return int(factor)
    if factor not in FACTOR_NAMES:
        raise KeyError(f"未知因子 {factor!r}，可选 {FACTOR_NAMES}")
    return FACTOR_NAMES.index(factor)


def factor_size(factor: str | int) -> int:
    """因子名（或下标）→ 水平数。"""
    return FACTOR_SIZES[factor_index(factor)]


def flat_index(cfg) -> int:
    """6 元素因子配置（floor,wall,object,scale,shape,orientation）→ h5 行号。"""
    i = 0
    for k, s in zip(cfg, FACTOR_SIZES):
        k = int(k)
        if k < 0 or k >= s:
            raise ValueError(f"因子水平越界：{k} 不在 [0,{s})，cfg={tuple(cfg)}")
        i = i * s + k
    return i


def level_value(factor: str | int, level):
    """因子水平下标 → 物理连续值（用于构造真值距离）。

    orientation: -30 + i*60/14（度）
    scale:       0.75 + i*(0.5/7)
    其余:        直接用下标
    """
    name = FACTOR_NAMES[factor_index(factor)]
    lv = np.asarray(level, dtype=np.float64)
    if name == "orientation":
        return _ANGLE_LO + lv * (_ANGLE_HI - _ANGLE_LO) / (_ANGLE_N - 1)
    if name == "scale":
        return _SCALE_LO + lv * (_SCALE_HI - _SCALE_LO) / (_SCALE_N - 1)
    return lv


def _as_float_images(imgs) -> np.ndarray:
    """接受 numpy / torch，统一成 (N,64,64,3) float32 ∈[0,1]（若输入是 0-255 就归一）。"""
    if hasattr(imgs, "detach"):        # torch.Tensor
        imgs = imgs.detach().cpu().numpy()
    a = np.asarray(imgs)
    if a.ndim == 3:
        a = a[None]
    if a.ndim != 4:
        raise ValueError(f"期望 (N,H,W,3) 图像，得到 shape={a.shape}")
    if a.dtype == np.uint8 or a.max() > 1.5:
        a = a.astype(np.float32) / 255.0
    else:
        a = a.astype(np.float32)
    return a


def _avgpool(x: np.ndarray, size: int) -> np.ndarray:
    """对 (...,H,W,C) 做 size×size 平均池化，要求 H=W 且被 size 整除。"""
    h, w = x.shape[-3], x.shape[-2]
    if h % size or w % size:
        raise ValueError(f"池化尺寸 {size} 不能整除图像 {h}x{w}")
    k = h // size
    y = x.reshape(x.shape[:-3] + (size, k, size, k, x.shape[-1]))
    return y.mean(axis=(-4, -2))


def _modal_color(pixels: np.ndarray, bins: int = 8) -> np.ndarray:
    """一组像素的众数颜色（8 级量化，抗光照梯度/阴影）。pixels: (M,3) ∈[0,1]。"""
    pixels = np.asarray(pixels, dtype=np.float32).reshape(-1, 3)
    if len(pixels) == 0:
        return np.zeros(3, dtype=np.float32)
    q = np.clip((pixels * (bins - 1)).round().astype(int), 0, bins - 1)
    keys = q[:, 0] * bins * bins + q[:, 1] * bins + q[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    best = uniq[counts.argmax()]
    return pixels[keys == best].mean(0).astype(np.float32)


def _norm_dir(c: np.ndarray) -> np.ndarray:
    """按最大通道归一化，得到与亮度无关的"颜色方向"（消除阴影/明暗）。"""
    c = np.asarray(c, dtype=np.float32)
    m = np.maximum(c.max(-1, keepdims=True), 1e-6)
    return c / m


def _rankdata(x: np.ndarray) -> np.ndarray:
    """平均秩（处理并列）。不依赖 scipy。"""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)
    sx = x[order]
    i = 0
    n = len(sx)
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return ranks


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if len(a) < 2 or a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman 秩相关（纯 numpy）。样本不足或常数序列返回 nan。"""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if len(a) < 3:
        return float("nan")
    return _pearson(_rankdata(a), _rankdata(b))


def _kendall_tau_a(a: np.ndarray, b: np.ndarray) -> float:
    """Kendall tau-a（一致/不一致对占比），O(n^2)，n≤几百够用。"""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    n = len(a)
    if n < 3:
        return float("nan")
    conc = disc = 0
    for i in range(n - 1):
        da = np.sign(a[i + 1:] - a[i])
        db = np.sign(b[i + 1:] - b[i])
        prod = da * db
        conc += int((prod > 0).sum())
        disc += int((prod < 0).sum())
    tot = n * (n - 1) / 2.0
    return float((conc - disc) / tot) if tot else float("nan")


def _features(imgs: np.ndarray, region_mask: np.ndarray | None = None,
              downsample: int | None = None) -> np.ndarray:
    """把图像变成可算距离的扁平特征。

    region_mask: (64,64) bool；只在这些像素上算（掩码平均池化，支持同时池化）。
    downsample:  int；先做平均池化到 s×s。
    """
    imgs = np.asarray(imgs, dtype=np.float32)
    n = imgs.shape[0]
    if region_mask is not None:
        w = np.asarray(region_mask, dtype=np.float32)
        if downsample:
            num = _avgpool(imgs * w[None, :, :, None], downsample)
            den = _avgpool(w[None, :, :, None], downsample)[0, :, :, 0]
            feat = num / np.maximum(den, 1e-6)[None, :, :, None]
        else:
            feat = imgs[:, region_mask]            # (N, n_mask, 3)
        return feat.reshape(n, -1)
    if downsample:
        feat = _avgpool(imgs, downsample)
    else:
        feat = imgs
    return feat.reshape(n, -1)


_METRICS = ("l1", "l2", "mse")


def _distances(feat_q: np.ndarray, feat_r: np.ndarray, metric: str = "l1") -> np.ndarray:
    """(N,D) vs (M,D) → (N,M) 距离矩阵。逐行算，避免大内存广播。"""
    if metric not in _METRICS:
        raise KeyError(f"未知距离 {metric!r}，可选 {_METRICS}")
    n, m = feat_q.shape[0], feat_r.shape[0]
    out = np.empty((n, m), dtype=np.float32)
    if metric == "l1":
        for i in range(n):
            out[i] = np.abs(feat_r - feat_q[i]).mean(axis=1)
    elif metric == "l2":
        for i in range(n):
            out[i] = np.sqrt(((feat_r - feat_q[i]) ** 2).mean(axis=1))
    else:  # mse
        for i in range(n):
            out[i] = ((feat_r - feat_q[i]) ** 2).mean(axis=1)
    return out


# ==========================================================================
# 参考网格：按需从 h5 读取"其他因子固定"的真值参考图，按 480 张连续块缓存
# ==========================================================================
class RefGrid:
    """3D Shapes 参考真值图读取器。

    利用"orientation 是最内层轴"的字典序，把 h5 读取分成 **480 张连续块**
    （一个 (floor,wall,object) 三元组下所有 scale×shape×orientation）。
    任意因子水平组合都能从这些块里 O(1) 取到，且只读一次。

    参数
    ----
    h5_path : str
    block_cache : int
        最多缓存多少个 480 块（每块 ~5.8 MB uint8）。默认 24（~140 MB）。

    用法
    ----
    >>> g = RefGrid(h5_path)
    >>> refs = g.refs((0, 3, 6, 4, 0, 0), "orientation")   # (15,64,64,3) float32
    >>> g.close()
    """

    BLOCK = 480

    def __init__(self, h5_path: str = DEFAULT_H5, block_cache: int = 24):
        self.h5_path = h5_path
        self.block_cache = int(block_cache)
        self._f = None
        self._blocks: dict = {}
        self._order: list = []
        self._role_masks = None
        self._obj_box = None

    # ---------------- 底层读取 ----------------
    def _open(self):
        if self._f is None:
            import h5py
            self._f = h5py.File(self.h5_path, "r")
        return self._f

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None
        self._blocks.clear()
        self._order.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def block(self, fl: int, wa: int, ob: int) -> np.ndarray:
        """取 (fl,wa,ob) 三元组下的 480 张连续图，uint8 (480,64,64,3)。"""
        key = (int(fl), int(wa), int(ob))
        if key in self._blocks:
            # LRU：命中后移到末尾
            try:
                self._order.remove(key)
            except ValueError:
                pass
            self._order.append(key)
            return self._blocks[key]
        ds = self._open()["images"]
        start = (((key[0] * 10 + key[1]) * 10 + key[2]) * 8 * 4 * 15)
        arr = np.asarray(ds[start:start + self.BLOCK], dtype=np.uint8)
        self._blocks[key] = arr
        self._order.append(key)
        while len(self._order) > self.block_cache:
            old = self._order.pop(0)
            self._blocks.pop(old, None)
        return arr

    def _one(self, cfg) -> np.ndarray:
        """单张真值图，uint8 (64,64,3)。"""
        cfg = [int(x) for x in cfg]
        blk = self.block(cfg[0], cfg[1], cfg[2])
        off = (cfg[3] * 4 + cfg[4]) * 15 + cfg[5]
        return blk[off]

    def refs_raw(self, base_cfg, factor) -> np.ndarray:
        """目标因子扫遍所有水平的参考真值图，uint8 (N_f,64,64,3)。

        base_cfg 中目标因子那一维会被忽略（按 level 覆盖）。
        """
        fi = factor_index(factor)
        nf = FACTOR_SIZES[fi]
        out = np.empty((nf, 64, 64, 3), dtype=np.uint8)
        for l in range(nf):
            cfg = list(base_cfg)
            cfg[fi] = l
            out[l] = self._one(cfg)
        return out

    def refs(self, base_cfg, factor) -> np.ndarray:
        """同 :meth:`refs_raw`，返回 float32 ∈[0,1]。"""
        return self.refs_raw(base_cfg, factor).astype(np.float32) / 255.0

    # ---------------- 固定相机几何掩码 ----------------
    def role_masks(self, base=(0, 3, 6)) -> dict:
        """固定相机下 sky / wall / floor 的像素掩码（数据驱动，缓存一次）。

        做法：读一个 480 块（该三元组下所有 scale×shape×orientation），
        用顶部天空/中部墙/底部地面的众数色作参考方向色，逐像素统计在
        480 张里"最像哪个角色"的比例：
          · 在某角色上 >50% 且在其他角色上 <5% → 归该角色（纯背景像素）。
        这样自然排除了被物体长期遮挡的像素。
        """
        if self._role_masks is not None:
            return self._role_masks
        blk = self.block(*base).astype(np.float32) / 255.0
        n = blk.shape[0]
        sky_c = _modal_color(blk[:, :12].reshape(-1, 3))
        wall_c = _modal_color(blk[:, 19:22, 16:48].reshape(-1, 3))
        floor_c = _modal_color(blk[:, 60:64].reshape(-1, 3))
        refd = _norm_dir(np.stack([sky_c, wall_c, floor_c]))     # (3,3)
        cnt = np.zeros((3, 64, 64), dtype=np.float32)
        for s in range(0, n, 60):
            chunk = _norm_dir(blk[s:s + 60].reshape(-1, 64, 64, 3).reshape(-1, 4096, 3))
            d = np.linalg.norm(chunk[:, :, None, :] - refd[None, None], axis=-1)
            nearest = d.argmin(-1).reshape(-1, 64, 64)
            for r in range(3):
                cnt[r] += (nearest == r).sum(0)
        frac = cnt / n
        skym = (frac[0] > 0.5) & (frac[1] < 0.05) & (frac[2] < 0.05)
        wallm = (frac[1] > 0.5) & (frac[0] < 0.05) & (frac[2] < 0.05)
        floorm = (frac[2] > 0.5) & (frac[0] < 0.05) & (frac[1] < 0.05)
        self._role_masks = {
            "sky": skym, "wall": wallm, "floor": floorm,
            "sky_color": sky_c, "wall_color": wall_c, "floor_color": floor_c,
        }
        return self._role_masks

    def object_box(self, base=(0, 3, 6)) -> tuple:
        """物体区矩形窗 (y0,y1,x0,x1)：480 块里逐像素偏离中位数的并集包围盒。

        用于 ``region="object"``——物体/阴影可能出现的区域（固定不变）。
        """
        if self._obj_box is not None:
            return self._obj_box
        blk = self.block(*base).astype(np.float32) / 255.0
        med = np.median(blk, axis=0)
        active = np.zeros((64, 64), dtype=bool)
        for s in range(0, blk.shape[0], 60):
            dev = np.abs(blk[s:s + 60] - med[None]).max(-1)
            active |= (dev > 0.12).any(0)
        ys, xs = np.nonzero(active)
        y0, y1 = max(0, ys.min() - 1), min(64, ys.max() + 2)
        x0, x1 = max(0, xs.min() - 1), min(64, xs.max() + 2)
        self._obj_box = (int(y0), int(y1), int(x0), int(x1))
        return self._obj_box

    def region_mask(self, region: str, base_cfg, factor=None) -> np.ndarray | None:
        """把 region 字符串解析成 (64,64) bool 掩码（None=全图）。"""
        region = (region or "full").lower()
        if region == "full":
            return None
        if region == "object":
            y0, y1, x0, x1 = self.object_box(tuple(base_cfg[:3]))
            m = np.zeros((64, 64), dtype=bool)
            m[y0:y1, x0:x1] = True
            return m
        if region == "active":
            if factor is None:
                raise ValueError("region='active' 需要 factor")
            refs = self.refs(base_cfg, factor)
            med = np.median(refs, axis=0)
            mad = np.abs(refs - med[None]).max(-1).mean(0)
            return mad > 0.05
        raise KeyError(f"未知 region {region!r}（full/object/active）")


# 模块级默认网格（懒加载，避免 import 时开文件）
_DEFAULT_GRID: RefGrid | None = None


def default_grid(h5_path: str = DEFAULT_H5) -> RefGrid:
    """进程内共享的默认 :class:`RefGrid`（懒加载）。"""
    global _DEFAULT_GRID
    if _DEFAULT_GRID is None or _DEFAULT_GRID.h5_path != h5_path:
        _DEFAULT_GRID = RefGrid(h5_path)
    return _DEFAULT_GRID


# ==========================================================================
# 度量 1：参考近邻判级
# ==========================================================================
def reference_nn_accuracy(imgs, base_cfg, factor, h5_path: str = DEFAULT_H5,
                          true_levels=None, region: str = "full",
                          downsample: int | None = None, metric: str = "l1",
                          grid: RefGrid | None = None, refs=None) -> dict:
    """参考近邻判级：用"其他因子=base"的真值参考图给生成图判 level。

    因为 3D Shapes 是完全笛卡尔积，对任意 base 配置，目标因子每个 level
    都有一张**精确存在**的真值图。把生成图与这 N_f 张参考图逐一比距离，
    取最近的那张的 level 作为预测。

    参数
    ----
    imgs : array-like (N,64,64,3)
        待判的图（生成图，或"真值图当生成图"用于校准），float∈[0,1] 或 uint8。
    base_cfg : sequence[6]
        条件配置 (floor,wall,object,scale,shape,orientation)。目标因子那一维
        会被忽略（参考图按 level 覆盖）。
    factor : str | int
        目标因子名/下标。
    true_levels : array-like (N,) int, optional
        每张图的真值 level。若省略：当 N == N_f 时默认视为 0..N_f-1（校准用）；
        当 N != N_f 时只做预测，``accuracy``/``confusion`` 等返回 None（用于纯判级）。
    region : {"full","object","active"}
        距离计算区域。object = 固定物体窗；active = 该因子在这些参考图间
        变化显著的像素（自动从参考图算）。
    downsample : int, optional
        先平均池化到 s×s（如 8/16），降低噪声、加速。
    metric : {"l1","l2","mse"}
    grid / refs : 复用已加载的参考网格/参考图，避免重复读 h5。

    返回
    ----
    dict:
        factor, n_levels, n, accuracy,
        confusion (N_f×N_f, 行=真值, 列=预测),
        per_level_accuracy (N_f,), per_level_count (N_f,),
        preds (N,), true_levels (N,),
        mean_dist (N_f,) 每个 level 的平均距离, margin (N,) 到正确-到最近错的差,
        region, downsample, metric

    注意
    ----
    **校准前提**：把真值图当 imgs 传进来时 accuracy 必须 ≈1.0（距离为 0）。
    若不接近 1.0，说明索引公式 / 参考构造 / 掩码有 bug，此度量不可用。
    """
    from pi.data.shapes3d import FACTOR_NAMES as _FN  # noqa: F401  (确保可导入)
    g = grid or default_grid(h5_path)
    fi = factor_index(factor)
    nf = FACTOR_SIZES[fi]
    imgs = _as_float_images(imgs)
    n = imgs.shape[0]
    base_cfg = [int(x) for x in base_cfg]

    if true_levels is None:
        # 只判级不需要真值：若样本数恰好等于水平数，默认视为 0..N_f-1（校准常用）
        true_levels = np.arange(nf, dtype=np.int64) if n == nf else None
    has_truth = true_levels is not None
    if has_truth:
        true_levels = np.asarray(true_levels, dtype=np.int64).ravel()
        if len(true_levels) != n:
            raise ValueError(f"true_levels 长度 {len(true_levels)} != 图像数 {n}")

    if refs is None:
        refs = g.refs(base_cfg, factor)
    else:
        refs = _as_float_images(refs)

    mask = g.region_mask(region, base_cfg, fi)
    fq = _features(imgs, mask, downsample)
    fr = _features(refs, mask, downsample)
    dist = _distances(fq, fr, metric) * 255.0          # 0-255 灰度级

    preds = dist.argmin(axis=1).astype(np.int64)
    mean_dist = dist.mean(axis=0)
    d_sorted = np.sort(dist, axis=1)

    if has_truth:
        correct = (preds == true_levels)
        confusion = np.zeros((nf, nf), dtype=np.int64)
        for t, p in zip(true_levels, preds):
            confusion[int(t), int(p)] += 1
        per_acc = np.full(nf, np.nan, dtype=np.float64)
        per_cnt = np.zeros(nf, dtype=np.int64)
        for l in range(nf):
            sel = true_levels == l
            per_cnt[l] = int(sel.sum())
            if per_cnt[l]:
                per_acc[l] = float(correct[sel].mean())
        # margin：若预测对 = 到第二近 - 到最近；若错 = nan
        margin = np.where(correct, d_sorted[:, 1] - d_sorted[:, 0], np.nan)
        accuracy = float(correct.mean())
        confusion_out = confusion.tolist()
        per_acc_out = per_acc.tolist()
        per_cnt_out = per_cnt.tolist()
        true_out = true_levels.tolist()
        margin_out = margin.tolist()
    else:
        accuracy = None
        confusion_out = None
        per_acc_out = None
        per_cnt_out = None
        true_out = None
        margin_out = None

    return {
        "factor": FACTOR_NAMES[fi],
        "n_levels": int(nf),
        "n": int(n),
        "accuracy": accuracy,
        "confusion": confusion_out,
        "per_level_accuracy": per_acc_out,
        "per_level_count": per_cnt_out,
        "preds": preds.tolist(),
        "true_levels": true_out,
        "mean_dist": mean_dist.tolist(),
        "margin": margin_out,
        "region": region,
        "downsample": downsample,
        "metric": metric,
    }


# ==========================================================================
# 度量 2：距离剖面单调性
# ==========================================================================
def profile_monotonicity(imgs, base_cfg, factor, h5_path: str = DEFAULT_H5,
                         levels=None, anchor=None, region: str = "full",
                         downsample: int | None = None, metric: str = "l1",
                         grid: RefGrid | None = None) -> dict:
    """距离剖面单调性：只改因子 f 的序列，距离是否随水平差单调增长。

    对一条"只改因子 f"的生成序列，计算相对锚点的距离剖面 + 两两距离矩阵，
    再与**真实数据剖面**（同 base 的真值参考图算出的剖面）以及**理想单调剖面**
    ``|level - anchor|`` 做 Spearman / Pearson / Kendall 相关。

    参数
    ----
    imgs : array-like (N,64,64,3) 或 (S*N_f,...)
        按 level 顺序排列的生成图。若样本数 = N_f 视为单种子；若是 N_f 的整数倍，
        视为多种子（每个种子一段，长度 N_f，按 level 排列），距离按种子配对平均
        ——这样可以抵消"不同种子带来的噪声"，是更干净的剖面。
    base_cfg : sequence[6]   条件配置（目标因子维度被忽略）
    factor : str | int
    levels : array-like, optional   实际使用的 level 序列（默认 0..N_f-1）
    anchor : int, optional   锚点 level（默认为物理值最接近 0 的 level）
    region / downsample / metric : 同 reference_nn_accuracy
    grid : RefGrid, optional

    返回
    ----
    dict:
        factor, level_values,
        gen_profile (N_f,)  生成序列相对锚点的距离（0-255）
        real_profile (N_f,) 真值参考图相对锚点的距离（0-255）
        ideal_profile (N_f,) |level-anchor|
        anchor (int),
        spearman_vs_real, pearson_vs_real, kendall_vs_real  (剔除锚点后)
        spearman_vs_ideal, pearson_vs_ideal,
        pairwise_spearman  (生成两两距离矩阵 vs 真值两两距离矩阵的上三角)
        peak_level (int), symmetry_error (float, 剖面左右不对称度)
        response (float) 剖面动态范围 max-min
    """
    g = grid or default_grid(h5_path)
    fi = factor_index(factor)
    nf = FACTOR_SIZES[fi]
    imgs = _as_float_images(imgs)
    base_cfg = [int(x) for x in base_cfg]
    if levels is None:
        levels = np.arange(nf, dtype=np.int64)
    levels = np.asarray(levels, dtype=np.int64).ravel()

    n = imgs.shape[0]
    n_seeds = max(1, n // len(levels))
    if n_seeds * len(levels) != n:
        raise ValueError(f"图像数 {n} 不是 level 数 {len(levels)} 的整数倍")

    if anchor is None:
        anchor = int(np.argmin(np.abs(level_value(fi, levels))))
    anchor = int(anchor)

    mask = g.region_mask(region, base_cfg, fi)
    # 生成序列：按种子算 nf×nf 距离矩阵，再平均
    fq = _features(imgs, mask, downsample)
    per_seed_mats = []
    for s in range(n_seeds):
        seg = fq[s * len(levels):(s + 1) * len(levels)]
        per_seed_mats.append(_distances(seg, seg, metric) * 255.0)
    gen_mat = np.mean(per_seed_mats, axis=0)

    refs = g.refs(base_cfg, factor)
    fr = _features(refs, mask, downsample)
    real_mat = _distances(fr, fr, metric) * 255.0

    # 剖析面（相对锚点）
    la = int(anchor)
    gen_profile = gen_mat[la]
    real_profile = real_mat[la]
    ideal_profile = np.abs(level_value(fi, levels) - level_value(fi, levels[anchor]))

    keep = np.arange(len(levels)) != la
    sp_real = _spearman(gen_profile[keep], real_profile[keep])
    pe_real = _pearson(gen_profile[keep], real_profile[keep])
    kd_real = _kendall_tau_a(gen_profile[keep], real_profile[keep])
    sp_ideal = _spearman(gen_profile[keep], ideal_profile[keep])
    pe_ideal = _pearson(gen_profile[keep], ideal_profile[keep])

    iu = np.triu_indices(len(levels), k=1)
    sp_pair = _spearman(gen_mat[iu], real_mat[iu])

    # 对称性：把剖面以锚点为中心左右翻转比差（orientation 真值是单峰对称）
    sym_err = float("nan")
    if la > 0 and la < len(levels) - 1:
        left = gen_profile[:la][::-1]
        right = gen_profile[la + 1:]
        m = min(len(left), len(right))
        if m > 0:
            sym_err = float(np.mean(np.abs(left[:m] - right[:m])))

    return {
        "factor": FACTOR_NAMES[fi],
        "level_values": level_value(fi, levels).tolist(),
        "gen_profile": gen_profile.tolist(),
        "real_profile": real_profile.tolist(),
        "ideal_profile": ideal_profile.tolist(),
        "anchor": int(levels[anchor]),
        "spearman_vs_real": sp_real,
        "pearson_vs_real": pe_real,
        "kendall_vs_real": kd_real,
        "spearman_vs_ideal": sp_ideal,
        "pearson_vs_ideal": pe_ideal,
        "pairwise_spearman": sp_pair,
        "peak_level": int(levels[int(np.argmax(gen_profile))]),
        "symmetry_error": sym_err,
        "response": float(np.max(gen_profile) - np.min(gen_profile)),
        "region": region,
        "downsample": downsample,
        "metric": metric,
        "n_seeds": int(n_seeds),
    }


# ==========================================================================
# 度量 3：数据侧可分性上限（ceiling）
# ==========================================================================
def _default_bases(factor, n_bases: int = 6, seed: int = 0):
    """为可分性分析生成一组"nuisance 不同、目标因子固定"的 base 配置。

    设计原则：nuisance 必须包含**颜色变化**（hue 在像素空间是最大的变化源），
    否则会高估像素因子的可分性。
      · 颜色因子：固定另外两个颜色（见下），变化 scale/shape/orientation 作为 nuisance；
        这样参考图只需 10 个 480 块。
      · 像素因子（scale/shape/orientation）：颜色三元组从 4 个对比色里轮换
        （nuisance），其余几何因子也变化；只需 4 个 480 块。
    """
    fi = factor_index(factor)
    name = FACTOR_NAMES[fi]
    rng = np.random.default_rng(seed)
    color_triples = [(0, 3, 6), (2, 7, 1), (5, 0, 9), (9, 9, 9)]
    bases = []
    for k in range(n_bases):
        if name in COLOR_FACTORS:
            cfg = [0, 3, 6, int(rng.integers(0, 8)), int(rng.integers(0, 4)),
                   int(rng.integers(0, 15))]
        else:
            tri = color_triples[k % len(color_triples)]
            cfg = [tri[0], tri[1], tri[2], int(rng.integers(0, 8)),
                   int(rng.integers(0, 4)), int(rng.integers(0, 15))]
        cfg[fi] = 0
        bases.append(tuple(int(x) for x in cfg))
    return bases


def factor_separability(factor, h5_path: str = DEFAULT_H5, bases=None,
                        n_bases: int = 6, seed: int = 0, region: str = "full",
                        downsample: int | None = None, metric: str = "l1",
                        grid: RefGrid | None = None) -> dict:
    """数据侧可分性上限：在**真实图**上测这个因子最多能做到多好（不涉及模型）。

    这是解释模型结果的分母：模型做不到 100% 时，要能区分"模型弱"还是
    "因子本身在 64×64 下就不可分"。

    给出三类数字
    ------------
    1. ``nn_accuracy_self``：同 base 参考近邻（用该 base 自己的 N_f 张真值图）。
       由于查询就是参考图本身，必然 =1.0 —— 只用于验证索引/读取正确。
    2. ``nn_accuracy_loo``：**留一 base** 的参考近邻。查询来自 base b 的 level l，
       参考用其余 base b'≠b 的全部真值图。这是诚实的 ceiling：既要求因子
       可分，又要求对 nuisance（其它因子）不敏感。
    3. ``between_within_ratio``：类间距离 / 类内距离。
       类内 = 同 level、不同 base 的真值图之间的平均距离（nuisance 散布）；
       类间 = 同 base、不同 level 之间的平均距离（信号强度）。
       ratio 越大越可分；<1 说明该因子在像素空间被 nuisance 淹没。

    参数
    ----
    factor : str | int
    bases : list[tuple6], optional   自定义 base 列表（默认按 :func:`_default_bases`）
    n_bases, seed : 默认 base 生成参数
    其余同 :func:`reference_nn_accuracy`

    返回
    ----
    dict: factor, n_levels, n_bases,
          nn_accuracy_self, nn_accuracy_loo,
          loo_confusion (N_f×N_f), per_level_loo_accuracy,
          between (float), within (float), between_within_ratio,
          per_base (list of {base, self_acc, inter, intra})
    """
    g = grid or default_grid(h5_path)
    fi = factor_index(factor)
    nf = FACTOR_SIZES[fi]
    if bases is None:
        bases = _default_bases(fi, n_bases=n_bases, seed=seed)
    bases = [tuple(int(x) for x in b) for b in bases]

    # 每个 base 的参考特征
    feats, refs_by_base = [], []
    for b in bases:
        cfg = list(b)
        cfg[fi] = 0
        refs = g.refs(tuple(cfg), fi)
        refs_by_base.append(refs)
        mask = g.region_mask(region, tuple(cfg), fi)
        feats.append(_features(refs, mask, downsample))

    labels_all = np.tile(np.arange(nf, dtype=np.int64), len(bases))

    # 1) 同 base 自校准（必然 1.0）
    self_correct = []
    for Fb in feats:
        d = _distances(Fb, Fb, metric)
        pred = d.argmin(1)
        self_correct.append((pred == np.arange(nf)).astype(float))
    nn_self = float(np.mean(np.concatenate(self_correct)))

    # 2) 留一 base 的参考近邻
    loo_correct = []
    loo_conf = np.zeros((nf, nf), dtype=np.int64)
    per_base = []
    B = len(bases)
    for bi, Fb in enumerate(feats):
        if B < 2:
            break
        pool = np.concatenate([feats[j] for j in range(B) if j != bi], axis=0)
        d = _distances(Fb, pool, metric) * 255.0     # (nf, nf*(B-1))
        pred = d.argmin(1) % nf                       # 参照池按 level 循环排列 → 取模回 level
        ok = (pred == np.arange(nf))
        loo_correct.append(ok.astype(float))
        for t, p in zip(np.arange(nf), pred):
            loo_conf[int(t), int(p)] += 1
        # 该 base 的类间/类内
        d_self = _distances(Fb, Fb, metric) * 255.0
        iu = np.triu_indices(nf, k=1)
        inter_b = float(d_self[iu].mean())
        per_base.append({"base": list(bases[bi]), "self_acc": 1.0, "inter": inter_b})

    nn_loo = float(np.mean(np.concatenate(loo_correct))) if loo_correct else float("nan")
    per_level_loo = (loo_conf.diagonal() / np.maximum(loo_conf.sum(1), 1)).astype(float)

    # 3) 类间 / 类内距离比
    inter_vals, intra_vals = [], []
    for bi in range(B):
        d_self = _distances(feats[bi], feats[bi], metric) * 255.0
        iu = np.triu_indices(nf, k=1)
        inter_vals.append(d_self[iu].mean())
    for l in range(nf):
        if B < 2:
            break
        for a in range(B):
            for b2 in range(a + 1, B):
                va = feats[a][l:l + 1]
                vb = feats[b2][l:l + 1]
                intra_vals.append(float(_distances(va, vb, metric)[0, 0] * 255.0))
    between = float(np.mean(inter_vals)) if inter_vals else float("nan")
    within = float(np.mean(intra_vals)) if intra_vals else float("nan")
    ratio = float(between / within) if within and within > 1e-9 else float("nan")

    return {
        "factor": FACTOR_NAMES[fi],
        "n_levels": int(nf),
        "n_bases": int(B),
        "region": region,
        "downsample": downsample,
        "metric": metric,
        "nn_accuracy_self": nn_self,
        "nn_accuracy_loo": nn_loo,
        "loo_confusion": loo_conf.tolist(),
        "per_level_loo_accuracy": [float(x) for x in per_level_loo],
        "between": between,
        "within": within,
        "between_within_ratio": ratio,
        "per_base": per_base,
    }


# ==========================================================================
# 度量 4：颜色三因子（含 oracle 上限 + 同色场景单独统计）
# ==========================================================================
def _object_candidates(win: np.ndarray, wall_c, floor_c, sky_c,
                       bright_min: float = 0.15, tol: float = 0.10) -> np.ndarray:
    """物体区窗口内"不像墙/地/天空、且不太暗"的像素掩码（用于提取物体色）。"""
    nrm = _norm_dir(win)
    dw = np.linalg.norm(nrm - _norm_dir(np.asarray(wall_c))[None], axis=-1)
    df = np.linalg.norm(nrm - _norm_dir(np.asarray(floor_c))[None], axis=-1)
    dsk = np.linalg.norm(nrm - _norm_dir(np.asarray(sky_c))[None], axis=-1)
    bright = win.max(-1) > bright_min
    return (dw > tol) & (df > tol) & (dsk > tol) & bright


def _extract_object_color(win, wall_c, floor_c, sky_c, bright_min=0.15):
    """从物体区窗口取物体色（候选像素的众数色）。返回 (color(3,), n_candidates)。"""
    cand = _object_candidates(win, wall_c, floor_c, sky_c, bright_min=bright_min)
    n = int(cand.sum())
    if n < 8:
        return np.zeros(3, dtype=np.float32), n
    return _modal_color(win[cand]), n


def build_hue_palette(grid: RefGrid | None = None, h5_path: str = DEFAULT_H5,
                      base=(0, 3, 6), n_samples: int = 3) -> dict:
    """构建"区域法"颜色调色板：每个角色 × 10 hue 的参考 RGB（∈[0,1]）。

    与 ``pi.data.shapes3d.build_palette`` 同样的思路，但用**固定的相机区域掩码**
    取色（旧 ``extract_colors`` 把天空当墙、物体常常取不到 → 实测不可用）。

    返回 dict: {"floor": (10,3), "wall": (10,3), "object": (10,3), "meta": {...}}
    """
    g = grid or default_grid(h5_path)
    base = tuple(int(x) for x in base)
    masks = g.role_masks(base)
    y0, y1, x0, x1 = g.object_box(base)
    sky_c, wall_c, floor_c = masks["sky_color"], masks["wall_color"], masks["floor_color"]

    # 每个角色：变化 hue，采样 n_samples 张（在同一个 480 块内换 scale/shape/orientation）
    offsets = [(4, 0, 7), (5, 2, 3), (3, 3, 11), (6, 1, 5)][:max(1, n_samples)]
    palette = {}
    meta = {}
    for role in ("floor", "wall", "object"):
        acc = np.zeros((10, 3), dtype=np.float64)
        cnt = np.zeros(10, dtype=np.int64)
        miss = 0
        for hue in range(10):
            cfg = list(base)
            cfg[{"floor": 0, "wall": 1, "object": 2}[role]] = hue
            blk = g.block(cfg[0], cfg[1], cfg[2]).astype(np.float32) / 255.0
            for (sc, sh, o) in offsets:
                img = blk[(sc * 4 + sh) * 15 + o]
                if role == "floor":
                    col = _modal_color(img[masks["floor"]])
                elif role == "wall":
                    col = _modal_color(img[masks["wall"]])
                else:
                    win = img[y0:y1, x0:x1]
                    col, ncand = _extract_object_color(win, wall_c, floor_c, sky_c)
                    if ncand < 8:
                        miss += 1
                acc[hue] += col
                cnt[hue] += 1
        palette[role] = (acc / np.maximum(cnt, 1)[:, None]).astype(np.float32)
        meta[role] = {"miss": int(miss), "per_hue_samples": cnt.tolist()}
    palette["meta"] = meta
    return palette


def classify_colors(imgs, palette: dict | None = None, grid: RefGrid | None = None,
                    h5_path: str = DEFAULT_H5, base=(0, 3, 6)) -> dict:
    """单图颜色判级：返回 floor_hue / wall_hue / object_hue 的预测 + 置信度。

    参数
    ----
    imgs : (N,64,64,3) float∈[0,1]（生成图或真值图）
    palette : 由 :func:`build_hue_palette` 得到；默认现建一份并缓存到 grid 上
    base : 参考网格三元组（决定固定区域掩码，默认 (0,3,6)）

    返回 dict:
        floor_hue, wall_hue, object_hue : (N,) int
        *_conf : (N,) float  （取色候选里众数 hue 的占比；object 尤其有意义）
        object_fallback : (N,) bool （物体取不到色 → 回退用墙面预测，需单独统计）
    """
    g = grid or default_grid(h5_path)
    base = tuple(int(x) for x in base)
    imgs = _as_float_images(imgs)
    n = imgs.shape[0]
    if palette is None:
        cached = getattr(g, "_hue_palette", None)
        if cached is None:
            cached = build_hue_palette(g, base=base)
            g._hue_palette = cached
        palette = cached
    masks = g.role_masks(base)
    y0, y1, x0, x1 = g.object_box(base)
    sky_c, wall_c, floor_c = masks["sky_color"], masks["wall_color"], masks["floor_color"]

    fdir = _norm_dir(palette["floor"])
    wdir = _norm_dir(palette["wall"])
    odir = _norm_dir(palette["object"])

    pf = np.zeros(n, dtype=np.int64)
    pw = np.zeros(n, dtype=np.int64)
    po = np.zeros(n, dtype=np.int64)
    pf_c = np.zeros(n, dtype=np.float32)
    pw_c = np.zeros(n, dtype=np.float32)
    po_c = np.zeros(n, dtype=np.float32)
    fallback = np.zeros(n, dtype=bool)
    for i in range(n):
        im = imgs[i]
        fcol = _modal_color(im[masks["floor"]])
        wcol = _modal_color(im[masks["wall"]])
        fdiv = _norm_dir(fcol)
        wdiv = _norm_dir(wcol)
        dfp = np.linalg.norm(fdir - fdiv[None], axis=1)
        dwp = np.linalg.norm(wdir - wdiv[None], axis=1)
        pf[i] = int(dfp.argmin())
        pw[i] = int(dwp.argmin())
        pf_c[i] = float(1.0 - dfp.min() / (dfp.mean() + 1e-6))
        pw_c[i] = float(1.0 - dwp.min() / (dwp.mean() + 1e-6))

        win = im[y0:y1, x0:x1]
        cand = _object_candidates(win, wcol, fcol, sky_c)
        if int(cand.sum()) >= 8:
            px = _norm_dir(win[cand])
            dd = np.linalg.norm(px[:, None, :] - odir[None], axis=-1)
            hist = np.bincount(dd.argmin(1), minlength=10)
            po[i] = int(hist.argmax())
            po_c[i] = float(hist.max() / max(hist.sum(), 1))
        else:
            # 物体与背景同色 / 被遮挡 → 取不到；诚实标记并回退
            po[i] = int(pw[i])
            po_c[i] = 0.0
            fallback[i] = True
    return {
        "floor_hue": pf, "wall_hue": pw, "object_hue": po,
        "floor_hue_conf": pf_c, "wall_hue_conf": pw_c, "object_hue_conf": po_c,
        "object_fallback": fallback,
    }


def color_factor_accuracy(imgs, labels, palette: dict | None = None,
                          grid: RefGrid | None = None, h5_path: str = DEFAULT_H5,
                          base=(0, 3, 6), legacy: bool = False) -> dict:
    """颜色三因子的真实数据上限 + 同色场景单独统计。

    参数
    ----
    imgs : (N,64,64,3) 真值图（float∈[0,1] 或 uint8）
    labels : (N,6) int，已用 decode_labels 还原的因子下标
    palette : 可选，复用 :func:`build_hue_palette` 结果
    legacy : 若 True，额外用 ``pi.data.shapes3d.build_palette + color_oracle``
             跑一遍，作为"旧 oracle 本身准确率"的对照（会慢一些）

    返回
    ----
    dict:
        n,
        accuracy: {floor_hue, wall_hue, object_hue} 各角色准确率,
        confusion: {role: N_f×N_f 行=真值,列=预测},
        same_color: {
            "floor_eq_wall": {...}, "floor_eq_object": {...},
            "wall_eq_object": {...}, "all_equal": {...},  # 各子集准确率
            "n_floor_eq_wall":…, "n_all_equal":… 等计数
        },
        object_fallback_rate,
        legacy: 若 legacy=True，{floor,wall,object} 准确率 + palette 唯一值数
    """
    g = grid or default_grid(h5_path)
    imgs = _as_float_images(imgs)
    labels = np.asarray(labels, dtype=np.int64)
    cols = classify_colors(imgs, palette=palette, grid=g, base=base)

    roles = {"floor_hue": (0, "floor_hue"), "wall_hue": (1, "wall_hue"),
             "object_hue": (2, "object_hue")}
    accuracy, confusion, preds_by = {}, {}, {}
    for name, (ci, key) in roles.items():
        true = labels[:, ci]
        pred = cols[key]
        preds_by[name] = pred
        accuracy[name] = float((pred == true).mean())
        cm = np.zeros((10, 10), dtype=np.int64)
        for t, p in zip(true, pred):
            cm[int(t), int(p)] += 1
        confusion[name] = cm.tolist()

    fl, wa, ob = labels[:, 0], labels[:, 1], labels[:, 2]
    preds = {"floor_hue": preds_by["floor_hue"], "wall_hue": preds_by["wall_hue"],
             "object_hue": preds_by["object_hue"]}
    truth = {"floor_hue": fl, "wall_hue": wa, "object_hue": ob}
    same_sets = {
        "floor_eq_wall": (fl == wa),
        "floor_eq_object": (fl == ob),
        "wall_eq_object": (wa == ob),
        "all_equal": (fl == wa) & (wa == ob),
    }
    same_color = {"n": int(len(imgs))}
    for set_name, m in same_sets.items():
        same_color["n_" + set_name] = int(m.sum())
        same_color[set_name] = {rn: (float((preds[rn][m] == truth[rn][m]).mean())
                                     if m.sum() else float("nan"))
                                for rn in roles}

    out = {
        "n": int(len(imgs)),
        "accuracy": accuracy,
        "confusion": confusion,
        "same_color": same_color,
        "object_fallback_rate": float(cols["object_fallback"].mean()),
        "method": "region-mask + hue-direction",
    }
    if legacy:
        from pi.data.shapes3d import build_palette, color_oracle
        pal = build_palette(imgs, labels, max_samples=len(imgs))
        ok = {"floor": 0, "wall": 0, "object": 0}
        for i in range(len(imgs)):
            fo, wo, oo = color_oracle(imgs[i], pal)
            ok["floor"] += int(fo == labels[i, 0])
            ok["wall"] += int(wo == labels[i, 1])
            ok["object"] += int(oo == labels[i, 2])
        out["legacy"] = {
            "floor_hue": ok["floor"] / len(imgs),
            "wall_hue": ok["wall"] / len(imgs),
            "object_hue": ok["object"] / len(imgs),
            "palette_unique_wall": int(len(np.unique(pal["wall"].round(3), axis=0))),
            "palette_unique_object": int(len(np.unique(pal["object"].round(3), axis=0))),
        }
    return out


# ==========================================================================
# 度量 5：单图因子判级（组合测试用）
# ==========================================================================
def classify_factors(imgs, base_cfg, h5_path: str = DEFAULT_H5,
                     factors=tuple(FACTOR_NAMES), grid: RefGrid | None = None,
                     downsample: int | None = None, region: str = "full",
                     metric: str = "l1", palette: dict | None = None) -> dict:
    """给定一批图 + base 配置，返回**每个因子**的预测 level 数组。

    内部逻辑：对每个因子 f，取"其他因子 = base_cfg、f 扫遍所有水平"的真值参考图，
    算距离取 argmin。颜色因子走区域取色法 + hue 判级（对生成图更鲁棒），
    其余因子走像素参考近邻。

    参数
    ----
    imgs : (N,64,64,3) float∈[0,1]（生成图）
    base_cfg : sequence[6]
        参考网格里"其他因子固定成什么"。**目标因子那一维会被忽略**。
        ⚠️ **使用前提（关键）**：base_cfg **必须等于这批图生成时用的条件配置**
        （即"生成这 N 张图时，除被扫描因子外，其他因子被设成什么"）。
        不能拿一个与生成条件无关的 base 去判任意图 —— 像素参考近邻对 nuisance
        很敏感（实测：其他因子与 base 不一致时，orientation 准确率从 1.0 掉到
        ~0.13、scale 掉到 ~0.25）。颜色因子不受此限（走区域取色，与 base 无关）。
    factors : 要判的因子名序列（默认 6 个全判）
    downsample / region / metric : 像素近邻的距离配置
    palette : 颜色用调色板（默认现建/缓存）

    返回
    ----
    dict[str, np.ndarray]：每个因子 → (N,) int 预测 level。
    另含 ``"_color_conf"``（颜色因子置信度）与 ``"_object_fallback"`` 两项辅助信息
    （以 ``_`` 开头，调用方可忽略）。

    用法（Lead 的 scripts/test_compose.py）::

        pred = classify_factors(gen_imgs, base_cfg=[cfg[k] for k in FACTOR_KEYS])
        pred["orientation"]   # (N,) 预测朝向 level
    """
    g = grid or default_grid(h5_path)
    imgs = _as_float_images(imgs)
    base_cfg = [int(x) for x in base_cfg]
    out: dict = {}
    color_info = None
    for f in factors:
        fi = factor_index(f)
        if FACTOR_NAMES[fi] in COLOR_FACTORS:
            if color_info is None:
                # 颜色判级用**固定**的对比色 base 建掩码/调色板（几何与颜色无关），
                # 不要用 query 的 base 颜色——否则当 query 的墙/地色接近物体色时取色会被带偏。
                color_info = classify_colors(imgs, palette=palette, grid=g,
                                             base=_COLOR_BASE)
            out[FACTOR_NAMES[fi]] = color_info[FACTOR_NAMES[fi]]
        else:
            res = reference_nn_accuracy(imgs, base_cfg, fi, region=region,
                                        downsample=downsample, metric=metric, grid=g)
            out[FACTOR_NAMES[fi]] = np.asarray(res["preds"], dtype=np.int64)
    if color_info is not None:
        out["_color_conf"] = {k: color_info[k] for k in
                              ("floor_hue_conf", "wall_hue_conf", "object_hue_conf")}
        out["_object_fallback"] = color_info["object_fallback"]
    return out
