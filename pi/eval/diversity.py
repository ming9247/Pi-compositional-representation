"""生成质量 / 多样性的**无训练、可复现**度量工具（纯 numpy）。

设计原则
--------
* **不依赖任何训练好的判别器/Inception**：本项目规模太小（11M 参数、3D Shapes
  64×64），装 Inception/FID 既慢又在这个域上不可靠。这里用一套**确定性的
  "oracle 特征代理"**（8×8 平均池化 RGB + 梯度幅值/方向直方图）算近邻类指标。
* **绝对数不跨数据集比较**：这是代理特征，不是真正的 oracle 倒数第二层特征，
  也不是 FID 的 Inception 特征。所有数字只在**本仓库内部、同一特征代理下**
  有意义（用于横向比较 CFG / 步数 / 种子等配置）。
* **可复现**：无随机数；同样输入 → 同样输出。

指标口径（对齐 docs/02 §5）
--------------------------
* ``feature_proxy`` : oracle 特征代理（见上）。
* ``vendi_score``   : Vendi Score = exp(特征核矩阵归一化特征值的熵)；
                      衡量一组样本的"有效模式数"。越大越多样。
* ``recall_precision`` : Kynkäänniemi k-NN 流形估计（默认 k=3），
                      Recall = 生成分布覆盖真实流形的比例（越大越不漏模式），
                      Precision = 生成样本落在真实流形内的比例（越大越干净）。
* ``pairwise_diversity`` : 同组图像两两像素 L1（×255）平均；越大越多样。
* ``sharpness``     : 平均梯度幅值（0–255 灰度级）；越大越清晰（越小越糊）。

图像约定：``(N,64,64,3)`` float32 ∈[0,1]（也接受 uint8 / torch tensor / 0-255）。
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "feature_proxy",
    "vendi_score",
    "recall_precision",
    "pairwise_diversity",
    "sharpness",
    "as_float_images",
]


# ==========================================================================
# 基础：图像归一化 + 特征代理
# ==========================================================================
def as_float_images(imgs) -> np.ndarray:
    """统一成 (N,64,64,3) float32 ∈[0,1]。接受 numpy / torch / uint8 / 0-255。"""
    if hasattr(imgs, "detach"):
        imgs = imgs.detach().cpu().numpy()
    a = np.asarray(imgs)
    if a.ndim == 3:
        a = a[None]
    if a.ndim != 4:
        raise ValueError(f"期望 (N,H,W,3) 图像，得到 shape={a.shape}")
    if a.dtype == np.uint8 or float(a.max(initial=0)) > 1.5:
        a = a.astype(np.float32) / 255.0
    else:
        a = a.astype(np.float32)
    return a


def _avgpool_np(x: np.ndarray, size: int) -> np.ndarray:
    """(N,H,W,C) → (N,size,size,C) 平均池化（H=W 且被 size 整除）。"""
    h, w = x.shape[1], x.shape[2]
    if h % size or w % size:
        raise ValueError(f"池化尺寸 {size} 不能整除图像 {h}x{w}")
    k = h // size
    y = x.reshape(x.shape[0], size, k, size, k, x.shape[-1])
    return y.mean(axis=(2, 4))


def feature_proxy(imgs, pool: int = 8, mag_bins: int = 16,
                  ori_bins: int = 8) -> np.ndarray:
    """可复现的 "oracle 特征代理"：(N, D) float32。

    组成（确定性、无随机、无训练）：
      1) ``pool×pool`` 平均池化 RGB —— 颜色 + 粗空间布局（pool*pool*3 维，默认 192）
      2) 梯度**幅值**直方图（mag_bins 维，按像素归一化）—— 边缘强度 / 清晰度
      3) 梯度**方向**直方图（ori_bins 维，按幅值加权、归一化）—— 形状 / 朝向

    ⚠️ 这是**代理特征**，不是真 oracle。它的唯一用途是让多样性/Recall/最近邻
    这类指标在一个**固定、可复现**的表示下自洽可比；绝对数不要跨数据集或跨
    特征实现去比。默认维度 D = 8*8*3 + 16 + 8 = 216。
    """
    x = as_float_images(imgs)
    n = x.shape[0]
    if n == 0:
        return np.zeros((0, pool * pool * 3 + mag_bins + ori_bins), dtype=np.float32)

    # 1) 平均池化 RGB
    pooled = _avgpool_np(x, pool).reshape(n, -1)

    # 2) 灰度梯度（前向差分，边界补 0）
    gray = x.mean(axis=-1)                                   # (N,H,W)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, :, :-1] = gray[:, :, 1:] - gray[:, :, :-1]
    gy[:, :-1, :] = gray[:, 1:, :] - gray[:, :-1, :]
    mag = np.sqrt(gx * gx + gy * gy)                         # (N,H,W) ≥0
    ang = np.arctan2(gy, gx)                                 # (-pi,pi]
    ang = np.mod(ang, np.pi)                                 # 无向边：映射到 [0,pi)

    # 3a) 幅值直方图（向量化 bincount）
    mag_flat = mag.reshape(n, -1)
    mag_idx = np.clip((mag_flat * mag_bins).astype(np.int64), 0, mag_bins - 1)
    off_m = (np.arange(n, dtype=np.int64) * mag_bins)[:, None]
    mag_hist = np.bincount((mag_idx + off_m).ravel(),
                           minlength=n * mag_bins).reshape(n, mag_bins).astype(np.float64)
    mag_hist /= np.maximum(mag_hist.sum(1, keepdims=True), 1e-9)

    # 3b) 方向直方图（按幅值加权）
    ori_idx = np.clip((ang / np.pi * ori_bins).astype(np.int64), 0, ori_bins - 1)
    ori_idx = ori_idx.reshape(n, -1)
    off_o = (np.arange(n, dtype=np.int64) * ori_bins)[:, None]
    ori_hist = np.bincount((ori_idx + off_o).ravel(), weights=mag_flat.ravel(),
                           minlength=n * ori_bins).reshape(n, ori_bins).astype(np.float64)
    ori_hist /= np.maximum(ori_hist.sum(1, keepdims=True), 1e-9)

    return np.concatenate([pooled, mag_hist, ori_hist], axis=1).astype(np.float32)


# ==========================================================================
# 距离工具（小样本，直接全矩阵；大样本可调用方先分块）
# ==========================================================================
def _sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(N,D) vs (M,D) → (N,M) 平方欧氏距离（分块，避免大广播）。"""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    out = np.empty((A.shape[0], B.shape[0]), dtype=np.float64)
    for i in range(A.shape[0]):
        diff = B - A[i]
        out[i] = np.einsum("ij,ij->i", diff, diff)
    return out


def _cdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(_sqdist(A, B), 0.0))


# ==========================================================================
# Vendi Score
# ==========================================================================
def vendi_score(feats, sigma2: float | None = None) -> float:
    """Vendi Score：exp(核矩阵归一化特征值的熵)。

    定义（Friedman & Dieng, 2022）::

        K = 核矩阵（这里用高斯 RBF）
        λ_i = eig(K),  p_i = λ_i / Σλ
        Vendi = exp( -Σ p_i log p_i )

    性质：全部样本"相同" → K 秩 1 → Vendi=1；越多样越接近样本数。
    本实现用 **中位数启发式** 选 RBF 带宽：``sigma2 = median(正的两两平方距离)``，
    与样本尺度自适应、无需调参、可复现。

    feats : (N,D) 特征（建议先做全局标准化，见 diag 脚本）。
    返回标量（N<2 时返回 1.0）。
    """
    X = np.asarray(feats, dtype=np.float64)
    n = X.shape[0]
    if n < 2:
        return 1.0
    sq = _sqdist(X, X)
    if sigma2 is None:
        off = sq[~np.eye(n, dtype=bool)]
        pos = off[off > 1e-12]
        sigma2 = float(np.median(pos)) if pos.size else 1.0
    sigma2 = max(float(sigma2), 1e-12)
    K = np.exp(-sq / (2.0 * sigma2))
    # 数值对称化后取特征值
    K = 0.5 * (K + K.T)
    lam = np.linalg.eigvalsh(K)
    lam = np.clip(lam, 0.0, None)
    s = lam.sum()
    if s <= 1e-12:
        return 1.0
    p = lam / s
    p = p[p > 0]
    H = float(-(p * np.log(p)).sum())
    return float(np.exp(H))


# ==========================================================================
# Kynkäänniemi Precision / Recall
# ==========================================================================
def recall_precision(real, gen, k: int = 3) -> dict:
    """Kynkäänniemi 等人的 k-NN 流形估计（默认 k=3，对齐 docs/02 §5）。

    记真实集 R、生成集 G。半径用 k-NN 估计、成员判定看最近邻那个球
    （Kynkäänniemi 的标准近似）。
    * **Precision**（生成是否干净）：对每个 g∈G，找其在 R 中的最近邻 r*，若
      ``d(g,r*) ≤ rad_R(r*)`` 则认为 g 落在真实流形内。Precision = 占比。
    * **Recall**（真实模式是否被覆盖）：对每个 r∈R，找其在 G 中的最近邻 g*，若
      ``d(r,g*) ≤ rad_G(g*)`` 则认为 r 被生成流形覆盖。Recall = 占比。
      （Recall 越低 ⇒ 真实模式漏得越多 ⇒ 模式坍塌越重。）

    参数
    ----
    real : (M,D) 真实（这里用 val）特征
    gen  : (N,D) 生成特征
    k    : 邻居数（默认 3）

    返回 dict: recall, precision, k, n_real, n_gen, recall_detail(每样本 0/1 均值不变)
    """
    R = np.asarray(real, dtype=np.float64)
    G = np.asarray(gen, dtype=np.float64)
    M, N = R.shape[0], G.shape[0]
    out = {"recall": float("nan"), "precision": float("nan"), "k": int(k),
           "n_real": int(M), "n_gen": int(N)}
    if M < 2 or N < 1:
        return out

    # 真实集内 k-NN 半径（排除自身）
    Drr = _cdist(R, R)
    np.fill_diagonal(Drr, np.inf)
    kr = min(int(k), M - 1)
    order_rr = np.argsort(Drr, axis=1)
    radii_R = np.take_along_axis(Drr, order_rr[:, kr - 1:kr], axis=1)[:, 0]

    # g -> R：用**最近**真实点判是否落入其半径球（Kynkäänniemi 标准做法：
    # 半径用 k-NN 估计，成员判定只看最近邻那一个球）
    Drg = _cdist(G, R)
    nn_r = np.argmin(Drg, axis=1)
    d_near = Drg[np.arange(N), nn_r]
    inside_R = d_near <= radii_R[nn_r]
    # 每个生成点是否落在真实流形内 = 标准 Kynkäänniemi **Precision**（不是 Recall）
    out["precision"] = float(inside_R.mean())

    # 生成集内 k-NN 半径
    if N >= 2:
        Dgg = _cdist(G, G)
        np.fill_diagonal(Dgg, np.inf)
        kg = min(int(k), N - 1)
        order_gg = np.argsort(Dgg, axis=1)
        radii_G = np.take_along_axis(Dgg, order_gg[:, kg - 1:kg], axis=1)[:, 0]

        # r -> G：最近生成点
        Dgr = Drg.T  # (M,N)
        nn_g = np.argmin(Dgr, axis=1)
        d_near_g = Dgr[np.arange(M), nn_g]
        inside_G = d_near_g <= radii_G[nn_g]
        # 每个真实点是否被生成流形覆盖 = 标准 Kynkäänniemi **Recall**（不是 Precision）
        out["recall"] = float(inside_G.mean())
    return out


# ==========================================================================
# 同组像素两两多样性
# ==========================================================================
def pairwise_diversity(imgs, metric: str = "l1") -> dict:
    """同一组生成图之间的**像素两两多样性**。

    metric="l1"：每对图的平均绝对差 ×255（0–255 灰度级）；"l2"：RMSE ×255。
    返回 dict: mean, median, min, max, pair_values(list), n, metric。
    单图或空组返回 nan。
    """
    x = as_float_images(imgs)
    n = x.shape[0]
    if n < 2:
        return {"mean": float("nan"), "median": float("nan"), "min": float("nan"),
                "max": float("nan"), "pair_values": [], "n": int(n), "metric": metric}
    flat = x.reshape(n, -1).astype(np.float64)
    vals = []
    for i in range(n - 1):
        diff = flat[i + 1:] - flat[i]
        if metric == "l1":
            d = np.abs(diff).mean(axis=1) * 255.0
        elif metric == "l2":
            d = np.sqrt((diff * diff).mean(axis=1)) * 255.0
        else:
            raise KeyError(f"未知 metric {metric!r}（l1/l2）")
        vals.append(d)
    vals = np.concatenate(vals)
    return {
        "mean": float(vals.mean()),
        "median": float(np.median(vals)),
        "min": float(vals.min()),
        "max": float(vals.max()),
        "pair_values": [float(v) for v in vals],
        "n": int(n),
        "metric": metric,
    }


# ==========================================================================
# 清晰度（平均梯度幅值）
# ==========================================================================
def sharpness(imgs) -> dict:
    """平均梯度幅值（0–255 灰度级）。越大越清晰；生成图偏糊时该值下降。

    返回 dict: mean（组均值）, per_image（每张图的梯度幅值×255）, n。
    """
    x = as_float_images(imgs)
    n = x.shape[0]
    if n == 0:
        return {"mean": float("nan"), "per_image": [], "n": 0}
    gray = x.mean(axis=-1)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, :, :-1] = gray[:, :, 1:] - gray[:, :, :-1]
    gy[:, :-1, :] = gray[:, 1:, :] - gray[:, :-1, :]
    mag = np.sqrt(gx * gx + gy * gy).reshape(n, -1).mean(axis=1) * 255.0
    return {"mean": float(mag.mean()),
            "per_image": [float(v) for v in mag],
            "n": int(n)}
