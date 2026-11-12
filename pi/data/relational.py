"""关系 / 比较（relative size）任务：2 个物体，一大一小，关系由文本指定。

任务定义
--------
· 场景里恰好 **2 个物体**，左右固定位置（沿用 multiobject 的 MO_CY=0.60、左 cx=0.28、
  右 cx=0.72、中性灰垂直渐变背景、MO_HUE_RGB 调色板；hue∈10、shape∈4）。
· **两物体大小不同**：一个 BIG、一个 SMALL。尺寸档用 ``_object_mask_at(shape,size,...)``
  的 ``size`` 参数（BIG=7、SMALL=4 为起点，见 ``REL_BIG_SIZE``/``REL_SMALL_SIZE``）。
· **哪一侧是 BIG 随机**（big_side∈{left,right}）——这就是"关系/比较"的核心：模型必须
  读懂"the bigger object on the X is ... / the smaller object on the Y is ..."，把属性绑定到
  正确的一侧、并给出正确的尺寸，而不是忽略大小关系。

文本（关系式，能唯一确定场景）
-----------------------------
    "the bigger object on the {left|right} is a {color_big} {shape_big}
     and the smaller object on the {other side} is a {color_small} {shape_small}"

big_side 由 label 决定并写进文本，故场景唯一确定；judge 也照此判左右。

组合泛化（systematicity）约束
---------------------------
让 **BIG 槽位** 的"颜色"与训练分布相关：
· 训练里 BIG 物体颜色只允许取 ``big_canonical_colors``（默认 {0..6} 共 7 色）；
· SMALL 物体可取全部 10 色；
· **test_heldout(G2) 里 BIG 物体用 ``big_heldout_colors``（默认 {7,8,9}）**——
  即"某颜色从没当过 bigger"。G2 测的是：当要求把"从没当过大物体的颜色"放到大物体槽位时，
  模型是否仍服从关系描述，还是把颜色/尺寸按训练偏置"掰回去"。

label 约定（7 维 int64）
-----------------------
``[left_hue, left_shape, right_hue, right_shape, left_size, right_size, big_side]``
· 前 4 维与 multiobject 的 layout 对齐（hue,shape,hue,shape），方便复用只读图像的
  tokenizer 训练脚本（它其实忽略文本，但仍会调用 render_text_mo —— 前 4 维合法即可）。
· left_size/right_size 存**实际 size 参数**（REL_BIG_SIZE 或 REL_SMALL_SIZE）。
· big_side：0=左边是 BIG、1=右边是 BIG；与 (left_size,right_size) 必须自洽（硬断言）。

零泄漏硬断言
-----------
train/val/test_seen 里 **BIG 物体的颜色必须全部 ∈ big_canonical_colors**；
test_heldout(G2) 的 BIG 颜色必须 ∈ big_heldout_colors；
BIG/SMALL 形状各自独立、4 形状全覆盖；hue 10 色在 SMALL 槽全覆盖、BIG 槽覆盖 canonical。
"""

from __future__ import annotations

import numpy as np

try:
    from torch.utils.data import Dataset
except ImportError:          # 允许在没有 torch 的环境里做渲染预览
    class Dataset:  # type: ignore
        pass

from pi.data.shapes3d import HUE_NAMES, SHAPE_NAMES, SimpleVocab
from pi.data.synthetic import _shade
from pi.data.multiobject import (
    MO_CY, MO_HUE_N, MO_HUE_RGB, MO_LEFT_CX, MO_NOISE, MO_ORIENT, MO_RIGHT_CX,
    MO_SHAPE_N, _object_mask_at, background_map,
)

# --------------------------------------------------------------------------
# 任务常量
# --------------------------------------------------------------------------
REL_HUE_N = MO_HUE_N            # 10
REL_SHAPE_N = MO_SHAPE_N        # 4

# 尺寸档：直接作为 _object_mask_at 的 size 参数（0..7）。BIG=7、SMALL=4 为起点。
REL_BIG_SIZE = 7
REL_SMALL_SIZE = 4
REL_SIZE_VALUES = (REL_SMALL_SIZE, REL_BIG_SIZE)   # judge 的 2 个 size 候选

# systematicity 默认颜色集合：BIG 槽训练只用 canonical；G2 用 heldout。
DEFAULT_BIG_CANONICAL_COLORS = (0, 1, 2, 3, 4, 5, 6)
DEFAULT_BIG_HELDOUT_COLORS = (7, 8, 9)

# judge 判级框的纵向 half_y：覆盖 BIG(size7) 的最大垂直跨度。
#   capsule: h=half(=12), cap radius w=half*0.55(≈6.6) → cy±18.6px；取 24 留余量。
REL_BOX_HALF_Y = 24
REL_BOX_HALF_Y_BIG = 24

# label 因子名/取值数（size 存实际值，但只有 2 档）
REL_FACTOR_NAMES = ["left_hue", "left_shape", "right_hue", "right_shape",
                    "left_size", "right_size", "big_side"]
REL_FACTOR_SIZES = [REL_HUE_N, REL_SHAPE_N, REL_HUE_N, REL_SHAPE_N, 2, 2, 2]

# --------------------------------------------------------------------------
# 渲染
# --------------------------------------------------------------------------
def _draw_object_sized(img: np.ndarray, hue: int, shape: int, size: int,
                       cx: float, cy: float, res: int) -> None:
    """在 img 上原地画一个指定尺寸档的物体（简单方向光 + 深度明暗）。

    与 multiobject._draw_object 相同，只把固定的 MO_SCALE 换成可变的 size。
    """
    mask, nx, depth = _object_mask_at(int(shape), int(size), MO_ORIENT,
                                      float(cx), float(cy), int(res))
    base = MO_HUE_RGB[int(hue)]
    from pi.data.shapes3d import ANGLE_DEG
    light = float(np.sin(np.deg2rad(ANGLE_DEG[MO_ORIENT])) * 0.9)   # orient=7 → 正面平光
    shaded = _shade(base[None, None, :], light)
    shaded = shaded * (0.65 + 0.35 * depth)[..., None]
    img[mask] = shaded[mask]


def render_scene_rel_raw(left_hue: int, left_shape: int, left_size: int,
                         right_hue: int, right_shape: int, right_size: int,
                         res: int = 64, rng: np.random.Generator | None = None) -> np.ndarray:
    """按 6 个显式属性渲染一个「左/右各一个物体、大小不同」的场景。"""
    rng = rng or np.random.default_rng(0)
    img = background_map(res).copy()
    _draw_object_sized(img, int(right_hue), int(right_shape), int(right_size),
                       MO_RIGHT_CX * res, MO_CY * res, res)
    _draw_object_sized(img, int(left_hue), int(left_shape), int(left_size),
                       MO_LEFT_CX * res, MO_CY * res, res)
    img = img + rng.normal(0, MO_NOISE, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def render_scene_rel(label, res: int = 64, rng: np.random.Generator | None = None) -> np.ndarray:
    """按 7 维 label 渲染场景：``[lh, ls, rh, rs, l_size, r_size, big_side]``。"""
    lab = np.asarray(label, dtype=np.int64).ravel()
    return render_scene_rel_raw(lab[0], lab[1], lab[4], lab[2], lab[3], lab[5],
                                res=res, rng=rng)


# --------------------------------------------------------------------------
# 文本
# --------------------------------------------------------------------------
def build_rel_vocab() -> SimpleVocab:
    """关系任务词表：关系词 + 10 hue + 4 shape。"""
    words = ["a", "the", "and", "bigger", "smaller", "object", "on", "is",
             "left", "right", "shape"] + list(HUE_NAMES) + list(SHAPE_NAMES)
    return SimpleVocab(words)


def _slot_desc(hue: int, shape: int, omit_prob: float, rng) -> str:
    words = []
    if rng.random() >= omit_prob:
        words.append(HUE_NAMES[int(hue)])
    if rng.random() >= omit_prob:
        words.append(SHAPE_NAMES[int(shape)])
    return "a " + (" ".join(words) if words else "shape")


def render_text_rel(label, omit_prob: float = 0.0,
                    rng: np.random.Generator | None = None) -> str:
    """7 维 label → 关系式文本。

    ``the bigger object on the {big_side} is a {c_big} {s_big} and
      the smaller object on the {small_side} is a {c_small} {s_small}``

    omit_prob：每个属性词独立以该概率省略（部分条件训练用；B0 用 0）。
    """
    rng = rng or np.random.default_rng(0)
    lab = np.asarray(label, dtype=np.int64).ravel()
    lh, ls, rh, rs, _lsz, _rsz, big_side = [int(x) for x in lab[:7]]
    if big_side == 0:                      # 左边 BIG
        big_h, big_s = lh, ls
        small_h, small_s = rh, rs
        big_side_w, small_side_w = "left", "right"
    else:                                   # 右边 BIG
        big_h, big_s = rh, rs
        small_h, small_s = lh, ls
        big_side_w, small_side_w = "right", "left"
    big_desc = _slot_desc(big_h, big_s, omit_prob, rng)
    small_desc = _slot_desc(small_h, small_s, omit_prob, rng)
    return (f"the bigger object on the {big_side_w} is {big_desc} "
            f"and the smaller object on the {small_side_w} is {small_desc}")


# --------------------------------------------------------------------------
# 数据集
# --------------------------------------------------------------------------
class RelationalDataset(Dataset):
    """返回 (x[3,64,64] float, text_ids long, text_mask bool, labels long[7])。

    imgs   : (N,64,64,3) uint8
    labels : (N,7) int64
    train=True 时文本按 omit_prob 随机省略（训练用）；val/test 永远完整文本。
    """

    def __init__(self, imgs: np.ndarray, labels: np.ndarray, vocab: SimpleVocab | None = None,
                 omit_prob: float = 0.0, train: bool = True, seed: int = 0):
        self.imgs = np.asarray(imgs, dtype=np.uint8)
        self.labels = np.asarray(labels, dtype=np.int64)
        assert len(self.imgs) == len(self.labels)
        self.vocab = vocab or build_rel_vocab()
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
            text = render_text_rel(lab, self.omit_prob, self.rng)
        else:
            text = render_text_rel(lab, 0.0, None)
        ids, mask = self.vocab.encode(text)
        x = torch.from_numpy(self.imgs[i]).permute(2, 0, 1).float() / 255.0
        return (
            x,
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(mask, dtype=torch.bool),
            torch.tensor([int(v) for v in lab], dtype=torch.long),
        )


# --------------------------------------------------------------------------
# 大小可辨 judge（候选 = (hue, shape, size) = 10×4×2 = 80 类）
# --------------------------------------------------------------------------
def rel_lr_boxes(res: int = 64, cy_norm: float = MO_CY, half_y: int = REL_BOX_HALF_Y):
    """左右物体判级框：中线 x=res/2 切开、互不重叠；上下以 cy 为中心 ±half_y。

    half_y 取 24 以覆盖 BIG(size7) 胶囊的最大垂直跨度（约 ±18.6px）。
    返回 (left_box, right_box)，每个 = (y0,y1,x0,x1)。
    """
    mid = res // 2
    cy = cy_norm * res
    y0 = max(0, int(round(cy - half_y)))
    y1 = min(res, int(round(cy + half_y)))
    return (y0, y1, 0, mid), (y0, y1, mid, res)


class SizeAwareJudge:
    """大小可辨的物体区域近邻判级器（候选 10×4×2=80）。

    原理：两物体区域在像素上互不重叠（左框 x∈[0,32)，右框 x∈[32,64)），背景中性固定，
    所以「某框里的像素」只取决于该物体的 (hue, shape, size)。因此：
      · 对每个候选 (hue,shape,size) 渲染一张参考图（另一侧用 dummy），只取**该物体所在框**
        内的像素作为该类别的参考模板；
      · 判级时取生成图对应框的像素，与 80 个候选模板算 L1，argmin 即预测 (hue,shape,size)。
    参考与真值用同一渲染器 → 真值图当查询时距离≈0，校准应 ≈1.0（hue/shape/size 全对）。
    """

    def __init__(self, res: int = 64, dummy=(5, 2, REL_SMALL_SIZE), seed: int = 424242,
                 size_values=REL_SIZE_VALUES, half_y: int = REL_BOX_HALF_Y):
        self.res = int(res)
        self.size_values = tuple(int(v) for v in size_values)
        self.dummy = (int(dummy[0]), int(dummy[1]), int(dummy[2]))
        self.left_box, self.right_box = rel_lr_boxes(res, MO_CY, half_y)
        y0, y1, lx0, lx1 = self.left_box
        _, _, rx0, rx1 = self.right_box

        # 候选 = 全部 10hue × 4shape × 2size
        self.candidates = [(h, s, sz) for h in range(REL_HUE_N)
                           for s in range(REL_SHAPE_N) for sz in self.size_values]
        rng_l = np.random.default_rng(seed)
        rng_r = np.random.default_rng(seed + 1)
        n = len(self.candidates)
        left_refs = np.empty((n, (y1 - y0) * (lx1 - lx0) * 3), dtype=np.float32)
        right_refs = np.empty_like(left_refs)
        for ci, (h, s, sz) in enumerate(self.candidates):
            img_l = render_scene_rel_raw(h, s, sz, self.dummy[0], self.dummy[1],
                                         self.dummy[2], res=res, rng=rng_l)
            left_refs[ci] = img_l[y0:y1, lx0:lx1].reshape(-1)
            img_r = render_scene_rel_raw(self.dummy[0], self.dummy[1], self.dummy[2],
                                         h, s, sz, res=res, rng=rng_r)
            right_refs[ci] = img_r[y0:y1, rx0:rx1].reshape(-1)
        self.left_refs = left_refs
        self.right_refs = right_refs

    def _region(self, img, box):
        y0, y1, x0, x1 = box
        return np.asarray(img, dtype=np.float32)[y0:y1, x0:x1].reshape(-1)

    def _predict_one_object(self, feat, refs):
        d = np.abs(refs - feat[None, :]).mean(axis=1)   # (80,)
        k = int(d.argmin())
        margin = float(np.sort(d)[1] - d[k]) if len(d) > 1 else 0.0
        return self.candidates[k], margin

    def judge(self, imgs):
        """批量判级。imgs: (N,64,64,3) float∈[0,1] 或 uint8。

        返回 dict：left_hue/left_shape/left_size/right_hue/right_shape/right_size (N,) int。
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
        lz = np.zeros(n, dtype=np.int64)
        rh = np.zeros(n, dtype=np.int64); rs = np.zeros(n, dtype=np.int64)
        rz = np.zeros(n, dtype=np.int64)
        lm = np.zeros(n, dtype=np.float32); rm = np.zeros(n, dtype=np.float32)
        for i in range(n):
            (ph, ps, pz), m = self._predict_one_object(self._region(a[i], self.left_box),
                                                       self.left_refs)
            lh[i], ls[i], lz[i], lm[i] = ph, ps, pz, m
            (qh, qs, qz), m2 = self._predict_one_object(self._region(a[i], self.right_box),
                                                        self.right_refs)
            rh[i], rs[i], rz[i], rm[i] = qh, qs, qz, m2
        return {"left_hue": lh, "left_shape": ls, "left_size": lz,
                "right_hue": rh, "right_shape": rs, "right_size": rz,
                "left_margin": lm, "right_margin": rm}

    def score(self, imgs, labels):
        """判级 + 命中。labels (N,7) = [lh,ls,rh,rs,l_size,r_size,big_side]。

        命中口径（每物体）= (hue, shape, size) **三者都对**；
        both = 左右两物体 (hue,shape,size) 同时正确（G1/G2 主口径）。
        """
        labels = np.asarray(labels, dtype=np.int64)
        pr = self.judge(imgs)
        left_ok = ((pr["left_hue"] == labels[:, 0])
                   & (pr["left_shape"] == labels[:, 1])
                   & (pr["left_size"] == labels[:, 4]))
        right_ok = ((pr["right_hue"] == labels[:, 2])
                    & (pr["right_shape"] == labels[:, 3])
                    & (pr["right_size"] == labels[:, 5]))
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
            "left_size_acc": float((pr["left_size"] == labels[:, 4]).mean()) if len(labels) else float("nan"),
            "right_hue_acc": float((pr["right_hue"] == labels[:, 2]).mean()) if len(labels) else float("nan"),
            "right_shape_acc": float((pr["right_shape"] == labels[:, 3]).mean()) if len(labels) else float("nan"),
            "right_size_acc": float((pr["right_size"] == labels[:, 5]).mean()) if len(labels) else float("nan"),
        }


# --------------------------------------------------------------------------
# 零泄漏划分
# --------------------------------------------------------------------------
def _rel_to_label(big_side: int, big_hue: int, big_shape: int,
                  small_hue: int, small_shape: int,
                  big_size: int, small_size: int) -> list[int]:
    """把 (谁大、大小各自属性) 拼成 7 维 label。"""
    if big_side == 0:
        lh, ls, lsz = big_hue, big_shape, big_size
        rh, rs, rsz = small_hue, small_shape, small_size
    else:
        lh, ls, lsz = small_hue, small_shape, small_size
        rh, rs, rsz = big_hue, big_shape, big_size
    return [int(lh), int(ls), int(rh), int(rs), int(lsz), int(rsz), int(big_side)]


def _scene_space(big_colors, big_size, small_size):
    """枚举当 BIG 颜色 ∈ big_colors 时的全部唯一场景（2 big_side × |colors| × 4 × 10 × 4）。"""
    rows = []
    for big_side in (0, 1):
        for bh in big_colors:
            for bs in range(REL_SHAPE_N):
                for sh in range(REL_HUE_N):
                    for ss in range(REL_SHAPE_N):
                        rows.append(_rel_to_label(big_side, bh, bs, sh, ss,
                                                  big_size, small_size))
    return np.asarray(rows, dtype=np.int64)


def _big_hue_of(row) -> int:
    """label 里 BIG 物体的颜色。"""
    return int(row[0]) if int(row[6]) == 0 else int(row[2])


def _big_small_slots(labels):
    """按 big_side 把每行拆成 BIG 槽 / SMALL 槽的 (hue, shape)。"""
    big, small = [], []
    for r in labels:
        if int(r[6]) == 0:      # 左 BIG
            big.append((int(r[0]), int(r[1])))
            small.append((int(r[2]), int(r[3])))
        else:                    # 右 BIG
            big.append((int(r[2]), int(r[3])))
            small.append((int(r[0]), int(r[1])))
    return big, small


def _render_many_rel(labels: np.ndarray, res: int, seed: int):
    n = len(labels)
    out = np.zeros((n, res, res, 3), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    for i in range(n):
        out[i] = (render_scene_rel(labels[i], res=res, rng=rng) * 255).astype(np.uint8)
    return out


# ---- BIG 槽 (hue,shape) 共现 systematicity 的配对（rel2 / big_hue_shape 模式）----
def big_slot_canonical_pairs(shapes_per_hue: int = 2):
    """BIG 槽规范配对：每色与 shapes_per_hue 个形状共现。

    shapes_per_hue=2（默认，docs/17 mo2 同款）：每色与 (h%4),(h+1)%4 两个形状共现 → 20 对；
    每个形状出现于 5 个色（10×2/4=5）。shapes_per_hue=3 → 30 对，counter 只剩 10 对。
    """
    assert 1 <= shapes_per_hue <= REL_SHAPE_N, f"shapes_per_hue 须在 1..{REL_SHAPE_N}"
    pairs, seen = [], set()
    for h in range(REL_HUE_N):
        for d in range(shapes_per_hue):
            p = (h, (h + d) % REL_SHAPE_N)
            if p not in seen:
                seen.add(p)
                pairs.append(p)
    return pairs


def all_hue_shape_pairs():
    return [(h, s) for h in range(REL_HUE_N) for s in range(REL_SHAPE_N)]


def big_slot_counter_pairs(shapes_per_hue: int = 2):
    can = set(big_slot_canonical_pairs(shapes_per_hue))
    return [p for p in all_hue_shape_pairs() if p not in can]


def _scene_space_bigpair(big_pairs, big_size, small_size):
    """BIG 槽 (hue,shape) ∈ big_pairs、SMALL 槽不受限（10×4）时的全部唯一场景。

    唯一场景数 = 2(big_side) × len(big_pairs) × 10 × 4。
    """
    rows = []
    for big_side in (0, 1):
        for (bh, bs) in big_pairs:
            for sh in range(REL_HUE_N):
                for ss in range(REL_SHAPE_N):
                    rows.append(_rel_to_label(big_side, bh, bs, sh, ss, big_size, small_size))
    return np.asarray(rows, dtype=np.int64)


def _big_pair_of(row):
    """label 里 BIG 物体的 (hue, shape)。"""
    if int(row[6]) == 0:
        return (int(row[0]), int(row[1]))
    return (int(row[2]), int(row[3]))


def build_relational_split(big_canonical_colors=DEFAULT_BIG_CANONICAL_COLORS,
                           big_heldout_colors=DEFAULT_BIG_HELDOUT_COLORS,
                           n_train: int = 1024, n_val: int = 256,
                           n_test_seen: int = 40, n_test_heldout: int = 40,
                           res: int = 64, seed: int = 0, render_seed: int = 33345,
                           big_size: int = REL_BIG_SIZE,
                           small_size: int = REL_SMALL_SIZE,
                           systematic: str = "big_color",
                           big_shapes_per_hue: int = 2,
                           check_coverage: bool = True):
    """构造关系任务的 train/val/G1/G2，末尾做零泄漏 / 覆盖硬断言。

    systematic
    ----------
    "big_color"（默认，V3 原行为，未改）：
        BIG 物体颜色只能取 big_canonical_colors；G2 的 BIG 颜色取 big_heldout_colors
        （"某色从没当过 bigger"）。
        ⚠️ 该模式在 rel 首轮实测出现 p(big|color)=0 → G2=0 的**结构性不可能**（见交付说明）。
    "big_hue_shape"（V3b，推荐软化，rel2）：
        **所有 10 色都能当 BIG**（避免 p(big|color)=0），但 BIG 槽的 (hue,shape) 只能取
        **canonical 配对**（每色仅 big_shapes_per_hue 个形状，默认 20 对；counter 20 对）。
        G2 的 BIG 槽用 **counter 配对**（从没以 BIG 身份出现），SMALL 槽不受限。
        这样既保留"关系/大小"绑定，又保留真正的组合挑战。

    返回 dict：train/val/test_seen/test_heldout 的 imgs(uint8) 与 labels(int64[7])，
    以及 systematic / coverage / 零泄漏标记（模式相关的颜色或配对信息）。
    """
    rng = np.random.default_rng(seed)

    if systematic == "big_color":
        big_canonical_colors = [int(c) for c in big_canonical_colors]
        big_heldout_colors = [int(c) for c in big_heldout_colors]
        can_set, held_set = set(big_canonical_colors), set(big_heldout_colors)
        assert can_set.isdisjoint(held_set), "canonical 与 heldout 颜色集合必须不相交"
        assert all(0 <= c < REL_HUE_N for c in can_set | held_set), "颜色下标越界"
        assert len(can_set) > 0 and len(held_set) > 0

        # ---- 训练/验证池：BIG 颜色 ∈ canonical ----
        train_space = _scene_space(big_canonical_colors, big_size, small_size)
        n_scenes = len(train_space)
        perm = rng.permutation(n_scenes)
        need = n_train + n_val
        if need <= n_scenes:
            order = perm[:need]
        else:
            order = np.concatenate([perm, rng.choice(n_scenes, need - n_scenes, replace=True)])
        train_labels = train_space[order[:n_train]]
        val_labels = train_space[order[n_train:n_train + n_val]]
        # ---- G1 已见评估集：同分布（BIG 颜色 ∈ canonical）----
        seen_idx = rng.choice(n_scenes, size=n_test_seen, replace=(n_test_seen > n_scenes))
        test_seen_labels = train_space[seen_idx]
        # ---- G2 留出评估集：BIG 颜色 ∈ heldout，big_side 平衡 ----
        ho_space = _scene_space(big_heldout_colors, big_size, small_size)
        ho_labels = _sample_heldout_balanced(ho_space, n_test_heldout, rng)

    elif systematic == "big_hue_shape":
        can_pairs = big_slot_canonical_pairs(big_shapes_per_hue)
        cnt_pairs = big_slot_counter_pairs(big_shapes_per_hue)
        can_pair_set, cnt_pair_set = set(can_pairs), set(cnt_pairs)
        assert len(cnt_pairs) > 0, "counter 配对为空（big_shapes_per_hue 太大）"

        train_space = _scene_space_bigpair(can_pairs, big_size, small_size)
        n_scenes = len(train_space)
        perm = rng.permutation(n_scenes)
        need = n_train + n_val
        if need <= n_scenes:
            order = perm[:need]
        else:
            order = np.concatenate([perm, rng.choice(n_scenes, need - n_scenes, replace=True)])
        train_labels = train_space[order[:n_train]]
        val_labels = train_space[order[n_train:n_train + n_val]]
        seen_idx = rng.choice(n_scenes, size=n_test_seen, replace=(n_test_seen > n_scenes))
        test_seen_labels = train_space[seen_idx]
        ho_space = _scene_space_bigpair(cnt_pairs, big_size, small_size)
        ho_labels = _sample_heldout_balanced(ho_space, n_test_heldout, rng)

        # 记录用（所有色都能当 BIG；无"整色留出"）
        big_canonical_colors = list(range(REL_HUE_N))
        big_heldout_colors = []
    else:
        raise ValueError(f"未知 systematic 模式：{systematic}（可选 big_color / big_hue_shape）")

    train_labels = np.ascontiguousarray(train_labels, dtype=np.int64)
    val_labels = np.ascontiguousarray(val_labels, dtype=np.int64)
    test_seen_labels = np.ascontiguousarray(test_seen_labels, dtype=np.int64)
    ho_labels = np.ascontiguousarray(ho_labels, dtype=np.int64)

    # ---- 硬断言：size 与 big_side 自洽（两种模式共用） ----
    def _assert_size_consistent(labels, tag):
        for r in labels:
            lsz, rsz, bs = int(r[4]), int(r[5]), int(r[6])
            if bs == 0:
                assert lsz == big_size and rsz == small_size, \
                    f"[size/big_side 不自洽] {tag}: {r.tolist()}"
            else:
                assert rsz == big_size and lsz == small_size, \
                    f"[size/big_side 不自洽] {tag}: {r.tolist()}"

    for nm, lb in (("train", train_labels), ("val", val_labels),
                   ("test_seen", test_seen_labels), ("test_heldout", ho_labels)):
        _assert_size_consistent(lb, nm)

    big_pairs, small_pairs = _big_small_slots(train_labels)
    big_hues = {p[0] for p in big_pairs}
    small_hues = {p[0] for p in small_pairs}
    big_shapes = {p[1] for p in big_pairs}
    small_shapes = {p[1] for p in small_pairs}

    if systematic == "big_color":
        # ---- 零泄漏硬断言：BIG 颜色 ----
        def _assert_big_in(labels, allowed, tag):
            for r in labels:
                bh = _big_hue_of(r)
                assert bh in allowed, f"[零泄漏失败] {tag}: BIG 颜色 {bh} 不在 {sorted(allowed)}"

        _assert_big_in(train_labels, can_set, "train")
        _assert_big_in(val_labels, can_set, "val")
        _assert_big_in(test_seen_labels, can_set, "test_seen")
        _assert_big_in(ho_labels, held_set, "test_heldout")

        coverage = {
            "big_hue_covered": len(big_hues),
            "big_hue_set": sorted(big_hues),
            "big_only_canonical": bool(big_hues.issubset(can_set)),
            "small_hue_covered": len(small_hues),
            "big_shape_covered": len(big_shapes),
            "small_shape_covered": len(small_shapes),
        }
        assert coverage["big_only_canonical"], "train 里 BIG 颜色不止 canonical"
        if check_coverage:
            assert coverage["big_hue_covered"] == len(can_set), \
                f"train BIG 槽只覆盖 {coverage['big_hue_covered']}/{len(can_set)} 个 canonical 色"
            assert coverage["small_hue_covered"] == REL_HUE_N, \
                f"train SMALL 槽只覆盖 {coverage['small_hue_covered']}/{REL_HUE_N} 个色"
            assert coverage["big_shape_covered"] == REL_SHAPE_N, "train BIG 槽形状未全覆盖"
            assert coverage["small_shape_covered"] == REL_SHAPE_N, "train SMALL 槽形状未全覆盖"

    else:  # big_hue_shape
        # ---- 零泄漏硬断言：BIG 槽 (hue,shape) 配对 ----
        def _assert_big_pair_in(labels, allowed, tag):
            for r in labels:
                bp = _big_pair_of(r)
                assert bp in allowed, \
                    f"[零泄漏失败] {tag}: BIG (hue,shape)={bp} 不在允许配对集合"

        _assert_big_pair_in(train_labels, can_pair_set, "train")
        _assert_big_pair_in(val_labels, can_pair_set, "val")
        _assert_big_pair_in(test_seen_labels, can_pair_set, "test_seen")
        _assert_big_pair_in(ho_labels, cnt_pair_set, "test_heldout")

        train_big_pair_set = set(big_pairs)
        coverage = {
            "big_hue_covered": len(big_hues),            # 期望 10（所有色都能当 BIG）
            "big_shape_covered": len(big_shapes),        # 期望 4
            "small_hue_covered": len(small_hues),        # 期望 10
            "small_shape_covered": len(small_shapes),    # 期望 4
            "big_pairs_used": len(train_big_pair_set),
            "n_big_canonical_covered": int(len(train_big_pair_set & can_pair_set)),
            "n_big_counter_in_train": int(len(train_big_pair_set & cnt_pair_set)),
            "big_pairs_subset_canonical": bool(train_big_pair_set.issubset(can_pair_set)),
            "n_big_canonical_total": int(len(can_pairs)),
            "n_big_counter_total": int(len(cnt_pairs)),
        }
        # BIG 槽 10 色 × 4 形在 canonical 下必须全可达
        assert (big_hues == set(range(REL_HUE_N))) or not check_coverage, \
            f"BIG 槽颜色未全覆盖：{sorted(big_hues)}（应 10 色都能当 BIG）"
        assert (big_shapes == set(range(REL_SHAPE_N))) or not check_coverage, \
            f"BIG 槽形状未全覆盖：{sorted(big_shapes)}"
        assert (small_hues == set(range(REL_HUE_N))) or not check_coverage, "SMALL 槽颜色未全覆盖"
        assert (small_shapes == set(range(REL_SHAPE_N))) or not check_coverage, "SMALL 槽形状未全覆盖"
        assert coverage["n_big_counter_in_train"] == 0, "train 出现了 counter BIG 配对"
        assert coverage["big_pairs_subset_canonical"], "train BIG 配对不止 canonical"
        if check_coverage:
            # train 应尽量覆盖全部 canonical 配对（n_train 足够时）
            assert coverage["n_big_canonical_covered"] == len(can_pairs), \
                f"train 只覆盖 {coverage['n_big_canonical_covered']}/{len(can_pairs)} 个 canonical BIG 配对"

    # ---- 渲染 ----
    train_imgs = _render_many_rel(train_labels, res, render_seed)
    val_imgs = _render_many_rel(val_labels, res, render_seed + 1)
    seen_imgs = _render_many_rel(test_seen_labels, res, render_seed + 2)
    ho_imgs = _render_many_rel(ho_labels, res, render_seed + 3)

    out = {
        "res": res,
        "systematic": systematic,
        "big_size": int(big_size), "small_size": int(small_size),
        "train_imgs": train_imgs, "train_labels": train_labels,
        "val_imgs": val_imgs, "val_labels": val_labels,
        "test_seen_imgs": seen_imgs, "test_seen_labels": test_seen_labels,
        "test_heldout_imgs": ho_imgs, "test_heldout_labels": ho_labels,
        "test_heldout_big_side": ho_labels[:, 6].copy(),
        "n_scenes_unique_train_space": int(n_scenes),
        "coverage": coverage,
        "zero_leak": True,
    }
    if systematic == "big_color":
        out["big_canonical_colors"] = big_canonical_colors
        out["big_heldout_colors"] = big_heldout_colors
    else:
        out["big_canonical_colors"] = list(range(REL_HUE_N))   # 所有色都能当 BIG
        out["big_heldout_colors"] = []
        out["big_canonical_pairs"] = can_pairs
        out["big_counter_pairs"] = cnt_pairs
        out["big_shapes_per_hue"] = int(big_shapes_per_hue)
    return out


def _sample_heldout_balanced(space: np.ndarray, n: int, rng) -> np.ndarray:
    """从 heldout 空间里采样 n 个场景，big_side 尽量左右均衡。"""
    sides = np.unique(space[:, 6])
    per = n // len(sides)
    remain = n - per * len(sides)
    picks = []
    for i, sd in enumerate(sides):
        sub = space[space[:, 6] == sd]
        take = per + (1 if i < remain else 0)
        idx = rng.choice(len(sub), size=take, replace=(take > len(sub)))
        picks.append(sub[idx])
    out = np.concatenate(picks, axis=0)
    rng.shuffle(out)
    return out


def calibrate_judge_rel(split: dict | None = None, res: int = 64, seed: int = 0) -> dict:
    """用**真值渲染图**校准 SizeAwareJudge：真值图当查询，两物体 (hue,shape,size) 应≈100%。"""
    if split is None:
        split = build_relational_split(n_train=60, n_val=20,
                                       n_test_seen=40, n_test_heldout=40,
                                       res=res, seed=seed, check_coverage=False)
    judge = SizeAwareJudge(res=res)
    imgs = np.concatenate([split["test_seen_imgs"], split["test_heldout_imgs"]], axis=0)
    labels = np.concatenate([split["test_seen_labels"], split["test_heldout_labels"]], axis=0)
    sc = judge.score(imgs, labels)
    return {
        "n": int(len(labels)),
        "both_acc": sc["both_acc"],
        "left_acc": sc["left_acc"], "right_acc": sc["right_acc"],
        "left_hue_acc": sc["left_hue_acc"], "left_shape_acc": sc["left_shape_acc"],
        "left_size_acc": sc["left_size_acc"],
        "right_hue_acc": sc["right_hue_acc"], "right_shape_acc": sc["right_shape_acc"],
        "right_size_acc": sc["right_size_acc"],
        "calibrated_ok": bool(sc["both_acc"] >= 0.99),
    }
