"""多物体属性绑定任务（2 个物体，各带 颜色 × 形状）的程序化渲染与数据管线。

任务设计
--------
· 场景里固定有**两个物体**：左、右各一个，位置/大小/朝向固定。
· 每个物体带两个可变量子：hue ∈ 10、shape ∈ 4（cube/cylinder/sphere/capsule）。
· 背景是**中性固定**的灰色，不带任何颜色因子（颜色只来自两个物体本身）。
· 文本：「a red cube and a blue sphere」——前一个属性对 = 左边物体，后一个 = 右边物体。
  这就是"属性绑定"：模型必须把「颜色词 + 形状词」绑定到正确的那一个物体上，
  而不是把颜色和形状当成两个互不相干的全局因子。

与单物体 3D Shapes 的关键区别
------------------------------
单物体任务里 6 个因子是独立全笛卡尔积，模型只要学会「每个词独立控制一个属性」，
没见过组合也能拼出来（docs/12 实测留出=100%）。多物体任务额外加了**绑定维度**：
同一套词要分别落到左/右两个物体，且两个物体同时正确才算命中。是否会出现可测差距，
是一个**经验问题**——本模块只负责把任务造干净、可复现、零泄漏。

坐标/标签约定
-------------
label 行 = [left_hue, left_shape, right_hue, right_shape, scale, orientation]
  · scale / orientation 在本任务里是**固定单值**（MO_FACTOR_SIZES 里为 1），
    这样任务聚焦在「颜色 × 形状的绑定」，不被尺寸/朝向的 nuisance 淹没。
  · 沿用单物体 6 因子 layout 的形状，便于复用既有训练脚本的 (x, ids, mask, labels) 接口。
"""

from __future__ import annotations

import numpy as np

try:
    from torch.utils.data import Dataset
except ImportError:          # 允许在没有 torch 的环境里预览渲染
    class Dataset:  # type: ignore
        pass

from pi.data.shapes3d import HUE_NAMES, SHAPE_NAMES, SimpleVocab
from pi.data.synthetic import _shade

# --------------------------------------------------------------------------
# 任务常量
# --------------------------------------------------------------------------
MO_HUE_N = 10
MO_SHAPE_N = 4

# ⚠️ 多物体任务**专用的**调色板：严格按 v0.5 的 HUE_NAMES 顺序
#   [red, orange, yellow, green, mint, cyan, blue, purple, magenta, pink]
# 不要复用 pi.data.synthetic.HUE_RGB —— 那是 v0.4 旧命名顺序
#   (idx4=cyan, idx5=blue, idx6=purple, idx7=pink, idx8=gray, idx9=brown)，
# 与 HUE_NAMES 错位；尤其旧 idx8 是灰色 [.55,.55,.55]，与中性背景 MO_BG=0.52
# 几乎同色 → hue8(magenta) 物体在灰背景上**看不见**，会直接把 G1 拖到 90% 以下。
# 这里给 10 个高饱和、两两可分、且与背景 0.52 灰有明显距离的颜色（避开低饱和灰/棕）。
MO_HUE_RGB = np.array([
    [0.90, 0.12, 0.12],   # 0 red
    [0.95, 0.50, 0.08],   # 1 orange
    [0.95, 0.88, 0.10],   # 2 yellow
    [0.10, 0.70, 0.20],   # 3 green
    [0.10, 0.85, 0.60],   # 4 mint（春绿）
    [0.10, 0.80, 0.90],   # 5 cyan
    [0.12, 0.25, 0.92],   # 6 blue
    [0.55, 0.15, 0.88],   # 7 purple
    [0.92, 0.10, 0.75],   # 8 magenta（高饱和品红，绝不与灰背景混淆）
    [0.98, 0.55, 0.78],   # 9 pink
], dtype=np.float32)

# 固定的几何/相机参数（两个物体都不变，画面里只有颜色和形状在变）
# v1 修复：物体原本太小（scale4 ≈ 10% 面积）+ 背景几乎纯均匀 → tokenizer 坍塌到
# "输出均值"（per-image std≈0）。现放大到 scale7（两物体合计约占 24–28% 面积），
# 并给背景加一条**所有图共享**的轻微垂直渐变，使"输出常量"不再是低损解。
MO_SCALE = 7          # 物体尺寸档（_object_mask 的 size 档：0..7，7 最大）
MO_ORIENT = 7         # 朝向 0°（正面），ANGLE_DEG[7] = 0
MO_CY = 0.60          # 物体中心 y（归一化）
MO_LEFT_CX = 0.28     # 左物体中心 x（归一化）
MO_RIGHT_CX = 0.72    # 右物体中心 x（归一化）
MO_BG = 0.52          # 中性灰背景基准（固定）
MO_GRAD_AMP = 0.10    # 背景垂直渐变幅度（所有图共享；中性灰，无颜色因子）
MO_NOISE = 0.005      # 渲染噪声标准差

# 6 维 label 的因子名/取值数（scale/orientation 固定为 1 档）
MO_FACTOR_NAMES = ["left_hue", "left_shape", "right_hue", "right_shape",
                   "scale", "orientation"]
MO_FACTOR_SIZES = [MO_HUE_N, MO_SHAPE_N, MO_HUE_N, MO_SHAPE_N, 1, 1]

# judge 判级用的物体区域方框（像素）。左右框在画面中线 x=res/2 处切开、互不重叠；
# 上下以 cy 为中心取 ±BOX_HALF_Y（覆盖 scale7 下胶囊的最大垂直跨度 ~±19px）。
BOX_HALF_Y = 21


def background_map(res: int = 64) -> np.ndarray:
    """所有图**共享**的中性灰背景（带轻微垂直渐变），返回 (res,res,3) float32。

    不含任何物体、不含随机噪声、不含颜色因子——只是一个固定的空间渐变。
    用于渲染时铺底，也用于训练 tokenizer 时算"物体加权"的偏离度。
    """
    yy = np.arange(res, dtype=np.float32)[:, None] / max(res - 1, 1)   # 0..1
    g = MO_BG + MO_GRAD_AMP * (yy - 0.5)                              # (res,1)
    return np.repeat(g[:, :, None], res, axis=1).repeat(3, axis=2).astype(np.float32)



# --------------------------------------------------------------------------
# 渲染
# --------------------------------------------------------------------------
def _object_mask_at(shape: int, size: int, orient: int, cx: float, cy: float,
                    res: int = 64):
    """复刻 pi.data.synthetic._object_mask 的轮廓/法线几何，但允许指定中心 (cx,cy)。

    返回 (mask, normal_x, depth)。几何与单物体版一致，仅把固定的 cx=res/2 参数化。
    """
    from pi.data.shapes3d import ANGLE_DEG

    half = max(3, int(res * (0.055 + 0.020 * size)))   # size 0..7 → 半宽约 4..13 px
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)

    theta = np.deg2rad(ANGLE_DEG[orient])
    if shape == 0:      # cube：正面方形 + 朝向决定可见宽度
        w = half * (0.78 + 0.22 * abs(np.cos(theta)))
        h = half * 0.95
        mask = (np.abs(xx - cx) < w) & (np.abs(yy - cy) < h)
        nz = np.clip((yy - (cy - h)) / (2 * h), 0, 1)
        nx = np.full_like(nz, np.sin(theta) * 0.55)
    elif shape == 1:    # cylinder：矩形柱体 + 椭圆顶面
        w = max(1.0, half * 0.62)
        h = half * 1.05
        body = (np.abs(xx - cx) < w) & (np.abs(yy - cy) < h)
        top = (((xx - cx) / w) ** 2 + ((yy - (cy - h)) / (w * 0.55)) ** 2) < 1
        mask = body | top
        nz = np.where(top, 1.0, np.clip((yy - (cy - h)) / (2 * h), 0, 1))
        nx = np.full_like(nz, np.sin(theta) * 0.35)
    elif shape == 2:    # sphere
        r = half * 0.95
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        mask = d2 < r * r
        nz = np.sqrt(np.clip(1 - d2 / (r * r), 0, 1))
        nx = (xx - cx) / max(r, 1e-6) * 0.8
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


def _draw_object(img: np.ndarray, hue: int, shape: int, cx: float, cy: float,
                 res: int) -> None:
    """在 img 上原地画一个物体（带简单方向光 + 深度明暗）。"""
    mask, nx, depth = _object_mask_at(shape, MO_SCALE, MO_ORIENT, cx, cy, res)
    base = MO_HUE_RGB[hue]
    from pi.data.shapes3d import ANGLE_DEG
    light = np.sin(np.deg2rad(ANGLE_DEG[MO_ORIENT])) * 0.9   # orient=7 → light≈0（正面平光）
    shaded = _shade(base[None, None, :], light)
    shaded = shaded * (0.65 + 0.35 * depth)[..., None]
    img[mask] = shaded[mask]


def render_scene(left_hue: int, left_shape: int, right_hue: int, right_shape: int,
                 res: int = 64, rng: np.random.Generator | None = None) -> np.ndarray:
    """渲染一个「左/右各一个物体」的场景，返回 (res,res,3) float32 ∈ [0,1]。

    背景中性固定（灰），颜色只来自两个物体本身；先画右再画左（同 y、x 不重叠，
    顺序不影响结果）。加一点点高斯噪声，避免真值图与参考图完全相同。
    """
    rng = rng or np.random.default_rng(0)
    img = background_map(res).copy()
    _draw_object(img, int(right_hue), int(right_shape), MO_RIGHT_CX * res, MO_CY * res, res)
    _draw_object(img, int(left_hue), int(left_shape), MO_LEFT_CX * res, MO_CY * res, res)
    img = img + rng.normal(0, MO_NOISE, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def render_scene_label(label, res: int = 64, rng: np.random.Generator | None = None) -> np.ndarray:
    """按 6 维 label 行渲染场景。"""
    lab = np.asarray(label, dtype=np.int64).ravel()
    return render_scene(lab[0], lab[1], lab[2], lab[3], res=res, rng=rng)


# --------------------------------------------------------------------------
# 文本
# --------------------------------------------------------------------------
def build_mo_vocab() -> SimpleVocab:
    """多物体任务词表：a/and/shape + 10 hue + 4 shape。"""
    words = ["a", "and", "shape"] + list(HUE_NAMES) + list(SHAPE_NAMES)
    return SimpleVocab(words)


def _obj_phrase(hue: int, shape: int, omit_prob: float, rng) -> str:
    words = []
    if rng.random() >= omit_prob:
        words.append(HUE_NAMES[int(hue)])
    if rng.random() >= omit_prob:
        words.append(SHAPE_NAMES[int(shape)])
    return "a " + (" ".join(words) if words else "shape")


def render_text_mo(label, omit_prob: float = 0.0,
                   rng: np.random.Generator | None = None) -> str:
    """6 维 label → 文本「a red cube and a blue sphere」。

    label = [left_hue, left_shape, right_hue, right_shape, scale, orientation]。
    omit_prob：每个属性词独立以该概率省略（部分条件训练用；B0 用 0）。
    两个物体的属性词各自独立省略；若某物体词全被省掉，退化成「a shape」。
    """
    rng = rng or np.random.default_rng(0)
    lab = np.asarray(label, dtype=np.int64).ravel()
    left = _obj_phrase(lab[0], lab[1], omit_prob, rng)
    right = _obj_phrase(lab[2], lab[3], omit_prob, rng)
    return f"{left} and {right}"


# --------------------------------------------------------------------------
# 数据集
# --------------------------------------------------------------------------
class MultiObjectDataset(Dataset):
    """返回 (x[3,64,64] float, text_ids long, text_mask bool, labels long[6])。

    imgs   : (N,64,64,3) uint8
    labels : (N,6) int64
    train=True 时文本按 omit_prob 随机省略（训练用）；val 永远用完整文本（可复现）。
    """

    def __init__(self, imgs: np.ndarray, labels: np.ndarray, vocab: SimpleVocab | None = None,
                 omit_prob: float = 0.0, train: bool = True, seed: int = 0):
        self.imgs = np.asarray(imgs, dtype=np.uint8)
        self.labels = np.asarray(labels, dtype=np.int64)
        assert len(self.imgs) == len(self.labels)
        self.vocab = vocab or build_mo_vocab()
        self.omit_prob = float(omit_prob)
        self.train = bool(train)
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed + (0 if train else 999))

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        import torch
        lab = self.labels[i]
        if self.train:
            text = render_text_mo(lab, self.omit_prob, self.rng)
        else:
            text = render_text_mo(lab, 0.0, None)
        ids, mask = self.vocab.encode(text)
        x = torch.from_numpy(self.imgs[i]).permute(2, 0, 1).float() / 255.0
        return (
            x,
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(mask, dtype=torch.bool),
            torch.tensor([int(v) for v in lab], dtype=torch.long),
        )


# --------------------------------------------------------------------------
# 划分：给定 heldout (hue,shape) 对，构造平衡 train/val + 评估集，硬断言零泄漏
# --------------------------------------------------------------------------
def default_heldout_pairs() -> list[tuple[int, int]]:
    """默认留出 4 组 (hue,shape)：覆盖全部 4 个形状，色相各不同。

    (0,0)red-cube  (3,1)green-cylinder  (6,2)blue-sphere  (9,3)pink-capsule
    """
    return [(0, 0), (3, 1), (6, 2), (9, 3)]


def _allowed_combos(heldout_set):
    return [(h, s) for h in range(MO_HUE_N) for s in range(MO_SHAPE_N)
            if (h, s) not in heldout_set]


def _balance_report(labels: np.ndarray, tag: str) -> dict:
    """统计左右两个物体各自的 hue/shape 边际计数。"""
    rep = {}
    for name, col, n in (("left_hue", 0, MO_HUE_N), ("left_shape", 1, MO_SHAPE_N),
                         ("right_hue", 2, MO_HUE_N), ("right_shape", 3, MO_SHAPE_N)):
        cnt = np.bincount(labels[:, col].astype(int), minlength=n)
        rep[name] = [int(c) for c in cnt]
    return {tag: rep}


def _render_many(labels: np.ndarray, res: int, seed: int, tag: str):
    """按 label 行批量渲染成 uint8 图像数组（分块，控制内存）。"""
    n = len(labels)
    out = np.zeros((n, res, res, 3), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    chunk = 512
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        for i in range(s, e):
            lab = labels[i]
            out[i] = (render_scene(int(lab[0]), int(lab[1]), int(lab[2]), int(lab[3]),
                                   res=res, rng=rng) * 255).astype(np.uint8)
    return out


def build_multiobject_split(heldout_pairs=None, n_train: int = 1024, n_val: int = 256,
                            n_test_seen: int = 40, n_test_heldout: int = 40,
                            res: int = 64, seed: int = 0, render_seed: int = 12345):
    """构造 train/val（均只含已见组合）+ 两个评估集（G1 已见 / G2 留出）。

    参数
    ----
    heldout_pairs : list[(hue,shape)]，留出组合。默认 default_heldout_pairs()。
    n_train/n_val : 训练/验证场景数（场景 = 左右两个物体各一个组合）。
    n_test_seen   : G1 评估场景数（左右都用已见组合）。
    n_test_heldout: G2 评估场景数（其中恰好一个物体用留出组合）。
    res, seed     : 分辨率 / 采样种子。

    零泄漏：**任意物体（左或右）都不得出现任何留出组合**。本函数用 allowed 组合池
    枚举/采样场景，并在最后硬断言。

    返回 dict，含 train/val/test_seen/test_heldout 的 imgs(uint8) 与 labels(int64[6])，
    以及 heldout_pairs、覆盖率报告、断言信息。
    """
    if heldout_pairs is None:
        heldout_pairs = default_heldout_pairs()
    heldout_pairs = [(int(h), int(s)) for h, s in heldout_pairs]
    heldout_set = set(heldout_pairs)
    allowed = _allowed_combos(heldout_set)
    if len(allowed) == 0:
        raise ValueError("留出组合覆盖了全部 (hue,shape)，没有可用训练组合")
    A = len(allowed)

    rng = np.random.default_rng(seed)

    # ---- 枚举所有 (left,right) 场景对；保证场景级不重复、可复现 ----
    all_scenes = []
    for lc in allowed:
        for rc in allowed:
            all_scenes.append((lc[0], lc[1], rc[0], rc[1]))
    all_scenes = np.array(all_scenes, dtype=np.int64)          # (A*A, 4)
    n_scenes = len(all_scenes)
    perm = rng.permutation(n_scenes)

    need = n_train + n_val
    if need > n_scenes:
        # 唯一场景不够：用有放回补齐（不同噪声的重复场景）；先取全部唯一再补
        order = np.concatenate([perm, rng.choice(n_scenes, need - n_scenes, replace=True)])
    else:
        order = perm[:need]
    tr_idx = order[:n_train]
    va_idx = order[n_train:n_train + n_val]
    train_rows = all_scenes[tr_idx]                            # (n_train,4)
    val_rows = all_scenes[va_idx]

    def to_label(rows4):
        rows4 = np.asarray(rows4, dtype=np.int64)
        lab = np.zeros((len(rows4), 6), dtype=np.int64)
        lab[:, 0] = rows4[:, 0]
        lab[:, 1] = rows4[:, 1]
        lab[:, 2] = rows4[:, 2]
        lab[:, 3] = rows4[:, 3]
        lab[:, 4] = MO_SCALE
        lab[:, 5] = MO_ORIENT
        return lab

    train_labels = to_label(train_rows)
    val_labels = to_label(val_rows)

    # ---- G1 已见评估集：左右都用 allowed 组合 ----
    seen_pick = rng.choice(n_scenes, size=n_test_seen, replace=(n_test_seen > n_scenes))
    test_seen_labels = to_label(all_scenes[seen_pick])

    # ---- G2 留出评估集：恰好一个物体用留出组合，另一个用 allowed ----
    ho_rows = []
    for k in range(n_test_heldout):
        hp = heldout_pairs[k % len(heldout_pairs)]
        partner = allowed[int(rng.integers(0, A))]
        if k % 2 == 0:      # 留出组合放左边
            ho_rows.append((hp[0], hp[1], partner[0], partner[1]))
        else:               # 放右边
            ho_rows.append((partner[0], partner[1], hp[0], hp[1]))
    test_heldout_labels = to_label(np.array(ho_rows, dtype=np.int64))

    # ---- 硬断言零泄漏 ----
    def _assert_clean(labels, tag):
        bad = 0
        for row in labels:
            if (int(row[0]), int(row[1])) in heldout_set:
                bad += 1
            if (int(row[2]), int(row[3])) in heldout_set:
                bad += 1
        assert bad == 0, f"[零泄漏失败] {tag} 含 {bad} 个留出组合的物体"

    _assert_clean(train_labels, "train")
    _assert_clean(val_labels, "val")
    _assert_clean(test_seen_labels, "test_seen")
    # test_heldout 本来就应该含留出组合，不做 clean 断言

    # ---- 渲染 ----
    train_imgs = _render_many(train_labels, res, render_seed, "train")
    val_imgs = _render_many(val_labels, res, render_seed + 1, "val")
    test_seen_imgs = _render_many(test_seen_labels, res, render_seed + 2, "test_seen")
    test_heldout_imgs = _render_many(test_heldout_labels, res, render_seed + 3, "test_heldout")

    # ---- 覆盖报告 ----
    cov = {}
    cov.update(_balance_report(train_labels, "train"))
    cov.update(_balance_report(val_labels, "val"))
    # 验证集里每个 hue/shape 是否仍出现（覆盖够）
    coverage = {
        "left_hue_covered": int((np.bincount(train_labels[:, 0], minlength=MO_HUE_N) > 0).sum()),
        "left_shape_covered": int((np.bincount(train_labels[:, 1], minlength=MO_SHAPE_N) > 0).sum()),
        "right_hue_covered": int((np.bincount(train_labels[:, 2], minlength=MO_HUE_N) > 0).sum()),
        "right_shape_covered": int((np.bincount(train_labels[:, 3], minlength=MO_SHAPE_N) > 0).sum()),
    }

    return {
        "res": res,
        "heldout_pairs": heldout_pairs,
        "allowed_combos": allowed,
        "train_imgs": train_imgs, "train_labels": train_labels,
        "val_imgs": val_imgs, "val_labels": val_labels,
        "test_seen_imgs": test_seen_imgs, "test_seen_labels": test_seen_labels,
        "test_heldout_imgs": test_heldout_imgs, "test_heldout_labels": test_heldout_labels,
        "n_scenes_unique": int(n_scenes),
        "factor_counts": cov,
        "coverage": coverage,
        "zero_leak": True,
    }


# --------------------------------------------------------------------------
# Oracle judge：用同一渲染器生成候选参考图，做物体区域近邻判级
# --------------------------------------------------------------------------
def _lr_boxes(res: int, cy_norm: float = MO_CY, half_y: int | None = None):
    """左右物体的判级框：在画面中线 x=res/2 处切开，上下以 cy 为中心 ±half_y。

    左右框**互不重叠**（左 x∈[0,res/2)，右 x∈[res/2,res)），且覆盖 scale7 下两个物体
    的全部水平/垂直跨度。half_y 默认按 64² 的 21px 等比缩放到目标分辨率。
    返回 (left_box, right_box)，每个 = (y0,y1,x0,x1)。
    """
    if half_y is None:
        half_y = max(8, int(round(BOX_HALF_Y * res / 64.0)))
    mid = res // 2
    cy = cy_norm * res
    y0 = max(0, int(round(cy - half_y)))
    y1 = min(res, int(round(cy + half_y)))
    return (y0, y1, 0, mid), (y0, y1, mid, res)


class SceneJudge:
    """物体区域近邻判级器。

    原理：两个物体的区域在像素上**互不重叠**（左框 x∈[~4,31]，右框 x∈[~33,60]），
    背景中性固定，所以「左框里的像素」只取决于左物体的 (hue,shape)。因此可以：
      · 对每个候选 (hue,shape) 渲染一张参考图（另一物体固定在某个 dummy 值），
        只取**该物体所在框**内的像素作为该类别的参考模板；
      · 判级时，取生成图对应框内的像素，与 40 个候选模板算 L1 距离，argmin 即为预测。
    因为参考和真值用的是同一个渲染器，把**真值渲染图**当查询喂进来时，距离≈0，
    准确率应≈100%（校准）。

    用另一物体的 dummy 值渲染参考不会污染目标框（框外像素不参与距离）。
    """

    def __init__(self, res: int = 64, dummy=(5, 2), seed: int = 424242):
        self.res = int(res)
        self.dummy = (int(dummy[0]), int(dummy[1]))
        rng_l = np.random.default_rng(seed)
        rng_r = np.random.default_rng(seed + 1)
        self.left_box, self.right_box = _lr_boxes(res, MO_CY)
        y0, y1, lx0, lx1 = self.left_box
        _, _, rx0, rx1 = self.right_box

        # 候选 = 全部 40 个 (hue, shape)
        self.candidates = [(h, s) for h in range(MO_HUE_N) for s in range(MO_SHAPE_N)]
        left_refs = np.empty((len(self.candidates), (y1 - y0) * (lx1 - lx0) * 3), dtype=np.float32)
        right_refs = np.empty_like(left_refs)
        for ci, (h, s) in enumerate(self.candidates):
            # 左物体 = 候选，右物体 = dummy
            img_l = render_scene(h, s, self.dummy[0], self.dummy[1], res=res, rng=rng_l)
            left_refs[ci] = img_l[y0:y1, lx0:lx1].reshape(-1)
            # 右物体 = 候选，左物体 = dummy
            img_r = render_scene(self.dummy[0], self.dummy[1], h, s, res=res, rng=rng_r)
            right_refs[ci] = img_r[y0:y1, rx0:rx1].reshape(-1)
        self.left_refs = left_refs
        self.right_refs = right_refs

    def _region(self, img, box):
        y0, y1, x0, x1 = box
        return np.asarray(img, dtype=np.float32)[y0:y1, x0:x1].reshape(-1)

    def _predict_one_object(self, feat, refs):
        d = np.abs(refs - feat[None, :]).mean(axis=1)   # (40,)
        k = int(d.argmin())
        margin = float(np.sort(d)[1] - d[k]) if len(d) > 1 else 0.0
        return self.candidates[k], margin

    def judge(self, imgs):
        """批量判级。imgs: (N,64,64,3) float∈[0,1] 或 uint8。

        返回 dict：left_hue/left_shape/right_hue/right_shape (N,) int，及 *_margin。
        """
        a = np.asarray(imgs)
        if a.ndim == 3:
            a = a[None]
        if a.dtype == np.uint8 or a.max() > 1.5:
            a = a.astype(np.float32) / 255.0
        else:
            a = a.astype(np.float32)
        n = len(a)
        lh = np.zeros(n, dtype=np.int64); ls = np.zeros(n, dtype=np.int64)
        rh = np.zeros(n, dtype=np.int64); rs = np.zeros(n, dtype=np.int64)
        lm = np.zeros(n, dtype=np.float32); rm = np.zeros(n, dtype=np.float32)
        for i in range(n):
            fl = self._region(a[i], self.left_box)
            (ph, ps), m = self._predict_one_object(fl, self.left_refs)
            lh[i], ls[i], lm[i] = ph, ps, m
            fr = self._region(a[i], self.right_box)
            (qh, qs), m2 = self._predict_one_object(fr, self.right_refs)
            rh[i], rs[i], rm[i] = qh, qs, m2
        return {"left_hue": lh, "left_shape": ls, "right_hue": rh, "right_shape": rs,
                "left_margin": lm, "right_margin": rm}

    def score(self, imgs, labels):
        """判级 + 命中/准确率。labels (N,6) = [lh,ls,rh,rs,_,_]。

        命中口径（每个物体）：
          left_ok  = pred_lh==true_lh 且 pred_ls==true_ls
          right_ok = pred_rh==true_rh 且 pred_rs==true_rs
          both     = left_ok 且 right_ok（G1/G2 主口径："两个物体同时正确"）
        返回 dict 含 preds / per-object 命中 / both 命中 / 各准确率。
        """
        labels = np.asarray(labels, dtype=np.int64)
        pr = self.judge(imgs)
        left_ok = (pr["left_hue"] == labels[:, 0]) & (pr["left_shape"] == labels[:, 1])
        right_ok = (pr["right_hue"] == labels[:, 2]) & (pr["right_shape"] == labels[:, 3])
        both = left_ok & right_ok
        return {
            "preds": pr,
            "left_ok": left_ok.astype(bool),
            "right_ok": right_ok.astype(bool),
            "both_ok": both.astype(bool),
            "left_acc": float(left_ok.mean()) if len(labels) else float("nan"),
            "right_acc": float(right_ok.mean()) if len(labels) else float("nan"),
            "both_acc": float(both.mean()) if len(labels) else float("nan"),
            "left_hue_acc": float((pr["left_hue"] == labels[:, 0]).mean()) if len(labels) else float("nan"),
            "left_shape_acc": float((pr["left_shape"] == labels[:, 1]).mean()) if len(labels) else float("nan"),
            "right_hue_acc": float((pr["right_hue"] == labels[:, 2]).mean()) if len(labels) else float("nan"),
            "right_shape_acc": float((pr["right_shape"] == labels[:, 3]).mean()) if len(labels) else float("nan"),
        }


def calibrate_judge(heldout_pairs=None, res: int = 64, seed: int = 0) -> dict:
    """用**真值渲染图**校准 judge：生成一批场景，把真值图当查询，验证两物体都判对≈100%。"""
    if heldout_pairs is None:
        heldout_pairs = default_heldout_pairs()
    split = build_multiobject_split(heldout_pairs, n_train=60, n_val=20,
                                    n_test_seen=40, n_test_heldout=40, res=res, seed=seed)
    judge = SceneJudge(res=res)
    # 用测试集（seen + heldout）的真值图校准
    imgs = np.concatenate([split["test_seen_imgs"], split["test_heldout_imgs"]], axis=0)
    labels = np.concatenate([split["test_seen_labels"], split["test_heldout_labels"]], axis=0)
    sc = judge.score(imgs, labels)
    return {
        "n": int(len(labels)),
        "both_acc": sc["both_acc"],
        "left_acc": sc["left_acc"],
        "right_acc": sc["right_acc"],
        "left_hue_acc": sc["left_hue_acc"],
        "left_shape_acc": sc["left_shape_acc"],
        "right_hue_acc": sc["right_hue_acc"],
        "right_shape_acc": sc["right_shape_acc"],
        "calibrated_ok": bool(sc["both_acc"] >= 0.99),
    }
