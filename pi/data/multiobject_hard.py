"""更难的 mo2 组合基准（E-C'）：变量布局 + 尺寸 + 背景干扰物，打掉"固定左右槽"这个拐杖。

与 mo2 的关系
------------
· 复用 mo2 的 (hue×shape) systematicity 标签（canonical/counter 同 docs/27），只把**布局**改难：
  - 两个"被描述"物体：左侧 cx~U(.16,.38)、右侧 cx~U(.62,.84)、cy~U(.50,.68)、size∈{6,7}；
  - **背景干扰物**（50% 图像有）：一个**未被描述**的 hue×shape 物体，放在上方条带 (cy~.16,.30)，
    不与被描述物体重叠；文本不提它 → 模型必须学会忽略干扰、只绑定被描述物体；
  - 背景仍是共享中性灰（与 mo2 同渲染家族），所以**难在布局/干扰/尺寸，不在背景色**。
· 文本：仍是 "a left <hue> <shape> and a right <hue> <shape>"（复用 render_text_mo），只描述左右两物体。

判级（HardJudge）
-----------------
SceneJudge 的"固定左右框 + 固定模板"对变布局失效。这里按**每张图真实的物体位置/尺寸**判：
  对某被描述物体，用 40 个候选 (h,s) 在**该物体真实 (cx,cy,size)** 处替换重渲染（其余物体保持真值参数），
  取该物体邻域框内的像素做 L1 最近邻。真值图校准应 ≈100%。
"""
from __future__ import annotations

import numpy as np

from pi.data.multiobject import (
    MO_CY, MO_HUE_N, MO_HUE_RGB, MO_ORIENT, MO_SHAPE_N,
    _object_mask_at, background_map,
)
from pi.data.synthetic import _shade

MO_NOISE = 0.005
CANDIDATES = [(h, s) for h in range(MO_HUE_N) for s in range(MO_SHAPE_N)]


def _draw_object(img, hue, shape, size, cx, cy, res):
    mask, nx, depth = _object_mask_at(int(shape), int(size), MO_ORIENT,
                                      cx * res, cy * res, res)
    base = MO_HUE_RGB[int(hue)]
    shaded = _shade(base[None, None, :], 0.0) * (0.65 + 0.35 * depth)[..., None]
    img[mask] = shaded[mask]


def render_objs(objs, res: int = 64, bg=None):
    """objs: list of (hue,shape,cx,cy,size)。返回 (res,res,3) float32 ∈[0,1]。"""
    img = (background_map(res).copy() if bg is None else np.array(bg, dtype=np.float32).copy())
    for (h, s, cx, cy, sz) in objs:
        _draw_object(img, h, s, sz, cx, cy, res)
    return np.clip(img, 0, 1).astype(np.float32)


def sample_layout(rng, has_distractor: bool):
    """返回 (left(cx,cy,sz), right(...), distractor(...) or None)。左右 x 不重叠。"""
    lcx = float(rng.uniform(0.16, 0.38)); ly = float(rng.uniform(0.50, 0.68)); lsz = int(rng.choice([6, 7]))
    rcx = float(rng.uniform(0.62, 0.84)); ry = float(rng.uniform(0.50, 0.68)); rsz = int(rng.choice([6, 7]))
    dist = None
    if has_distractor:
        dcx = float(rng.uniform(0.24, 0.76)); dy = float(rng.uniform(0.16, 0.30)); dsz = int(rng.choice([5, 6]))
        dist = (int(rng.integers(0, MO_HUE_N)), int(rng.integers(0, MO_SHAPE_N)), dcx, dy, dsz)
    return (lcx, ly, lsz), (rcx, ry, rsz), dist


def build_hard_split(base_labels, res: int = 64, seed: int = 0, distractor_prob: float = 0.5):
    """由 mo2 的 (N,6) 标签(mo2 布局) 重渲染成 hard 布局。返回 imgs, labels, meta(list)。"""
    N = len(base_labels)
    rng = np.random.default_rng(seed)
    imgs = np.empty((N, res, res, 3), dtype=np.uint8)
    meta = []
    for i in range(N):
        lab = base_labels[i]
        has_d = bool(rng.random() < distractor_prob)
        (lcx, ly, lsz), (rcx, ry, rsz), dist = sample_layout(rng, has_d)
        objs = [(int(lab[0]), int(lab[1]), lcx, ly, lsz),
                (int(lab[2]), int(lab[3]), rcx, ry, rsz)]
        if dist is not None:
            objs.append((dist[0], dist[1], dist[2], dist[3], dist[4]))
        im = render_objs(objs, res)
        imgs[i] = (im * 255).astype(np.uint8)
        meta.append({"left": [lcx, ly, lsz], "right": [rcx, ry, rsz],
                     "dist": None if dist is None else list(dist)})
    return imgs, np.asarray(base_labels, dtype=np.int64), meta


class HardJudge:
    """按每图真实位置/尺寸判级的最近邻 judge（变布局可用）。"""

    def __init__(self, meta, res: int = 64, box_pad: float = 0.10):
        self.meta = meta
        self.res = int(res)
        self.box_pad = float(box_pad)

    def _box(self, cx, cy, size):
        res = self.res
        half = int(round(res * (0.075 + 0.020 * size))) + int(round(self.box_pad * res))
        x0 = max(0, int(round(cx * res - half))); x1 = min(res, int(round(cx * res + half)))
        y0 = max(0, int(round(cy * res - half))); y1 = min(res, int(round(cy * res + half)))
        return y0, y1, x0, x1

    def _scene_with(self, m, lab, side, cand):
        """用真值参数构造场景，side 那个物体（left/right）替换为 cand。"""
        objs = [(int(lab[0]), int(lab[1]), m["left"][0], m["left"][1], m["left"][2]) if side == "left"
                else None,
                (int(lab[2]), int(lab[3]), m["right"][0], m["right"][1], m["right"][2]) if side == "right"
                else None]
        # 填充另一侧与干扰物
        if side == "left":
            objs = [(cand[0], cand[1], m["left"][0], m["left"][1], m["left"][2]),
                    (int(lab[2]), int(lab[3]), m["right"][0], m["right"][1], m["right"][2])]
        else:
            objs = [(int(lab[0]), int(lab[1]), m["left"][0], m["left"][1], m["left"][2]),
                    (cand[0], cand[1], m["right"][0], m["right"][1], m["right"][2])]
        if m["dist"] is not None:
            d = m["dist"]; objs.append((int(d[0]), int(d[1]), d[2], d[3], d[4]))
        return objs

    def _predict(self, img, m, lab, side):
        if side == "left":
            cx, cy, sz = m["left"]
        else:
            cx, cy, sz = m["right"]
        y0, y1, x0, x1 = self._box(cx, cy, sz)
        feat = np.asarray(img, dtype=np.float32)[y0:y1, x0:x1, :].reshape(-1)
        best = None; best_d = 1e18
        for cand in CANDIDATES:
            ref = render_objs(self._scene_with(m, lab, side, cand), self.res)
            rf = ref[y0:y1, x0:x1, :].reshape(-1)
            d = float(np.abs(rf - feat).mean())
            if d < best_d:
                best_d = d; best = cand
        return best

    def score(self, imgs, labels):
        a = np.asarray(imgs)
        if a.max() > 1.5:
            a = a.astype(np.float32) / 255.0
        n = len(a)
        lh = np.zeros(n, np.int64); ls = np.zeros(n, np.int64)
        rh = np.zeros(n, np.int64); rs = np.zeros(n, np.int64)
        for i in range(n):
            (ph, ps) = self._predict(a[i], self.meta[i], labels[i], "left")
            (qh, qs) = self._predict(a[i], self.meta[i], labels[i], "right")
            lh[i], ls[i], rh[i], rs[i] = ph, ps, qh, qs
        left_ok = (lh == np.asarray(labels)[:, 0]) & (ls == np.asarray(labels)[:, 1])
        right_ok = (rh == np.asarray(labels)[:, 2]) & (rs == np.asarray(labels)[:, 3])
        both = left_ok & right_ok
        return {"preds": {"left_hue": lh, "left_shape": ls, "right_hue": rh, "right_shape": rs},
                "left_ok": left_ok, "right_ok": right_ok, "both_ok": both,
                "left_acc": float(left_ok.mean()), "right_acc": float(right_ok.mean()),
                "both_acc": float(both.mean())}
