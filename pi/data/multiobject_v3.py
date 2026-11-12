"""第 2 个组合任务：结构不同、同族的 systematicity 任务（数据构造）。

本文件提供两个同构的 schema，供 Lead 二选一：

1) **side×shape systematicity**（主候选，`build_side_shape_split`）
   · 场景仍是 2 物体，各带 (hue∈10, shape∈4)；渲染 / 文本 / judge 完全复用
     ``pi/data/multiobject.py``（4 维 label 布局 [Lh,Ls,Rh,Rs] + scale/orient）。
   · 训练/val/test_seen 里 **left_shape∈{0,1}、right_shape∈{2,3}**（canonical 侧-形配对），
     hue 两侧自由（0..9 都可出现）。
   · test_heldout：**恰好一个物体用反规范侧-形配对**（左侧出现 shape∈{2,3}，或右侧出现
     shape∈{0,1}），另一个物体 canonical，左右各半，返回 which(0=左为 counter)。

2) **hue×side systematicity**（备选，`build_hue_side_split`）
   · 训练/val/test_seen 里 **left_hue∈{0..4}、right_hue∈{5..9}**（canonical 侧-色配对），
     shape 两侧自由（0..3 都可出现）。
   · test_heldout：恰好一个物体的 hue 出现在错误侧，另一个 canonical，左右各半。

零泄漏硬断言：train/val/test_seen 任何物体都不得违反侧-属性约束；test_heldout 恰好 1 个 counter。
"""

from __future__ import annotations

import numpy as np

from pi.data.multiobject import (  # 复用现有渲染器 / 常量 / judge / Dataset
    MO_HUE_N,
    MO_ORIENT,
    MO_SCALE,
    MO_SHAPE_N,
    MultiObjectDataset,
    SceneJudge,
    _render_many,
    build_mo_vocab,
    render_scene,
    render_text_mo,
)

# --------------------------------------------------------------------------
# 常量：两个 schema 的 canonical 侧-属性取值
# --------------------------------------------------------------------------
# side×shape：左侧 canonical 形状 {0,1}，右侧 canonical 形状 {2,3}
SIDE_SHAPE_LEFT_CANONICAL_SHAPES = (0, 1)
SIDE_SHAPE_RIGHT_CANONICAL_SHAPES = (2, 3)

# hue×side：左侧 canonical hue {0..4}，右侧 canonical hue {5..9}
HUE_SIDE_LEFT_CANONICAL_HUES = tuple(range(0, 5))
HUE_SIDE_RIGHT_CANONICAL_HUES = tuple(range(5, 10))

_SCHEMAS = ("side_shape", "hue_side")


def _to_label(rows4) -> np.ndarray:
    """4 维 [Lh,Ls,Rh,Rs] → 6 维 label（scale/orient 固定，与 v2 完全一致）。"""
    rows4 = np.asarray(rows4, dtype=np.int64)
    lab = np.zeros((len(rows4), 6), dtype=np.int64)
    lab[:, 0] = rows4[:, 0]
    lab[:, 1] = rows4[:, 1]
    lab[:, 2] = rows4[:, 2]
    lab[:, 3] = rows4[:, 3]
    lab[:, 4] = MO_SCALE
    lab[:, 5] = MO_ORIENT
    return lab


def _schema_config(schema: str):
    """返回某个 schema 的 canonical 组合池与 counter 取值。

    返回 dict：
      axis               : 'shape' | 'hue'（被约束/被 heldout 的属性轴）
      left_can / right_can : list[(hue, shape)]，该侧 canonical 组合的全集
      left_cnt_vals / right_cnt_vals : list[int]，该侧 counter 物体在被约束轴上的取值
    """
    if schema == "side_shape":
        left_can = [(h, s) for h in range(MO_HUE_N) for s in SIDE_SHAPE_LEFT_CANONICAL_SHAPES]
        right_can = [(h, s) for h in range(MO_HUE_N) for s in SIDE_SHAPE_RIGHT_CANONICAL_SHAPES]
        return {
            "axis": "shape",
            "left_can": left_can,
            "right_can": right_can,
            "left_cnt_vals": [s for s in range(MO_SHAPE_N)
                              if s not in SIDE_SHAPE_LEFT_CANONICAL_SHAPES],
            "right_cnt_vals": [s for s in range(MO_SHAPE_N)
                               if s not in SIDE_SHAPE_RIGHT_CANONICAL_SHAPES],
        }
    if schema == "hue_side":
        left_can = [(h, s) for h in HUE_SIDE_LEFT_CANONICAL_HUES for s in range(MO_SHAPE_N)]
        right_can = [(h, s) for h in HUE_SIDE_RIGHT_CANONICAL_HUES for s in range(MO_SHAPE_N)]
        return {
            "axis": "hue",
            "left_can": left_can,
            "right_can": right_can,
            "left_cnt_vals": [h for h in range(MO_HUE_N)
                              if h not in HUE_SIDE_LEFT_CANONICAL_HUES],
            "right_cnt_vals": [h for h in range(MO_HUE_N)
                               if h not in HUE_SIDE_RIGHT_CANONICAL_HUES],
        }
    raise ValueError(f"未知 schema：{schema!r}，应为 {_SCHEMAS}")


# --------------------------------------------------------------------------
# 通用 split 构造（两个 schema 同构，仅 canonical 池/被约束轴不同）
# --------------------------------------------------------------------------
def _build_split(schema: str, n_train: int = 600, n_val: int = 80,
                 n_test_seen: int = 40, n_test_heldout: int = 40,
                 res: int = 64, seed: int = 0, render_seed: int = 32345) -> dict:
    cfg = _schema_config(schema)
    axis = cfg["axis"]
    left_can = cfg["left_can"]
    right_can = cfg["right_can"]
    left_can_set = set(left_can)
    right_can_set = set(right_can)
    left_cnt_vals = cfg["left_cnt_vals"]
    right_cnt_vals = cfg["right_cnt_vals"]

    # 全部 canonical×canonical 场景（20 × 20 = 400）
    all_scenes = np.array(
        [(lc[0], lc[1], rc[0], rc[1]) for lc in left_can for rc in right_can],
        dtype=np.int64,
    )
    n_scenes = len(all_scenes)

    rng = np.random.default_rng(seed)

    # ---- val：先从不重复场景里取；train：优先用剩余唯一场景，不够再有放回补 ----
    perm = rng.permutation(n_scenes)
    n_val_take = min(n_val, n_scenes)
    if n_val_take == n_val:
        val_rows = all_scenes[perm[:n_val_take]]
    else:
        val_rows = all_scenes[rng.choice(n_scenes, size=n_val, replace=True)]
    remaining = all_scenes[perm[n_val_take:]]
    if len(remaining) >= n_train:
        tr_rows = remaining[rng.permutation(len(remaining))[:n_train]]
    else:
        extra = n_train - len(remaining)
        tr_rows = np.concatenate(
            [remaining, all_scenes[rng.choice(n_scenes, extra, replace=True)]], axis=0)

    # ---- test_seen：canonical×canonical ----
    seen_rows = all_scenes[rng.choice(n_scenes, size=n_test_seen,
                                      replace=(n_test_seen > n_scenes))]

    # ---- test_heldout：恰好 1 个 counter 物体（左右各半）+ 1 个 canonical partner ----
    def _canonical_obj(side):
        pool = left_can if side == "left" else right_can
        return pool[int(rng.integers(0, len(pool)))]

    def _counter_obj(side, k):
        vals = left_cnt_vals if side == "left" else right_cnt_vals
        v = vals[(k // 2) % len(vals)]          # 轮换覆盖全部 counter 取值
        if axis == "shape":
            hue = int(rng.integers(0, MO_HUE_N))
            return (hue, int(v))
        else:
            shape = int(rng.integers(0, MO_SHAPE_N))
            return (int(v), shape)

    ho_rows, which = [], []
    for k in range(n_test_heldout):
        if k % 2 == 0:              # 左=counter
            ch, cs = _counter_obj("left", k)
            rh, rs = _canonical_obj("right")
            ho_rows.append((ch, cs, rh, rs))
            which.append(0)
        else:                       # 右=counter
            lh, ls = _canonical_obj("left")
            ch, cs = _counter_obj("right", k)
            ho_rows.append((lh, ls, ch, cs))
            which.append(1)
    ho_rows = np.array(ho_rows, dtype=np.int64)
    which = np.array(which, dtype=np.int64)

    train_labels = _to_label(tr_rows)
    val_labels = _to_label(val_rows)
    seen_labels = _to_label(seen_rows)
    ho_labels = _to_label(ho_rows)

    # ---- 零泄漏硬断言：train/val/test_seen 任何物体都必须落在该侧 canonical 集合 ----
    def _n_violations(labels, tag):
        bad = 0
        for row in labels:
            if (int(row[0]), int(row[1])) not in left_can_set:
                bad += 1
            if (int(row[2]), int(row[3])) not in right_can_set:
                bad += 1
        assert bad == 0, f"[零泄漏失败] {tag} 含 {bad} 个违反侧-{axis} canonical 约束的物体"
        return bad

    _n_violations(train_labels, "train")
    _n_violations(val_labels, "val")
    _n_violations(seen_labels, "test_seen")

    # ---- test_heldout 硬断言：恰好 1 个 counter 物体、另 1 个 canonical、which 一致 ----
    for i, row in enumerate(ho_labels):
        left_ok = (int(row[0]), int(row[1])) in left_can_set
        right_ok = (int(row[2]), int(row[3])) in right_can_set
        n_viol = int(not left_ok) + int(not right_ok)
        assert n_viol == 1, f"test_heldout[{i}] 不是恰好 1 个 counter 物体（viol={n_viol}）"
        # counter 物体在左侧 ⇔ 左侧违反；与 which 一致
        assert (which[i] == 0) == (not left_ok), f"test_heldout[{i}] which 与 counter 位置不一致"
        # 另一个物体必须 canonical
        if which[i] == 0:
            assert right_ok, f"test_heldout[{i}] partner(右) 不是 canonical"
        else:
            assert left_ok, f"test_heldout[{i}] partner(左) 不是 canonical"

    # ---- 渲染（复用 multiobject._render_many） ----
    train_imgs = _render_many(train_labels, res, render_seed, "train")
    val_imgs = _render_many(val_labels, res, render_seed + 1, "val")
    seen_imgs = _render_many(seen_labels, res, render_seed + 2, "seen")
    ho_imgs = _render_many(ho_labels, res, render_seed + 3, "heldout")

    # ---- 覆盖计数 ----
    n_bad_train = 0
    for row in train_labels:
        if (int(row[0]), int(row[1])) not in left_can_set:
            n_bad_train += 1
        if (int(row[2]), int(row[3])) not in right_can_set:
            n_bad_train += 1

    coverage = {
        f"train_has_only_canonical_{axis}": bool(n_bad_train == 0),
        f"n_counter_{axis}_in_train": int(n_bad_train),
        "left_hue_covered": int((np.bincount(train_labels[:, 0], minlength=MO_HUE_N) > 0).sum()),
        "left_shape_covered": int((np.bincount(train_labels[:, 1], minlength=MO_SHAPE_N) > 0).sum()),
        "right_hue_covered": int((np.bincount(train_labels[:, 2], minlength=MO_HUE_N) > 0).sum()),
        "right_shape_covered": int((np.bincount(train_labels[:, 3], minlength=MO_SHAPE_N) > 0).sum()),
    }

    return {
        "schema": schema,
        "axis": axis,
        "res": res,
        "left_canonical": sorted(left_can),
        "right_canonical": sorted(right_can),
        "left_counter_values": list(left_cnt_vals),
        "right_counter_values": list(right_cnt_vals),
        "train_imgs": train_imgs, "train_labels": train_labels,
        "val_imgs": val_imgs, "val_labels": val_labels,
        "test_seen_imgs": seen_imgs, "test_seen_labels": seen_labels,
        "test_heldout_imgs": ho_imgs, "test_heldout_labels": ho_labels,
        "test_heldout_which": which,
        "n_scenes_unique": int(n_scenes),
        "coverage": coverage,
        "zero_leak": True,
    }


# --------------------------------------------------------------------------
# 公开入口
# --------------------------------------------------------------------------
def build_side_shape_split(n_train: int = 600, n_val: int = 80,
                           n_test_seen: int = 40, n_test_heldout: int = 40,
                           res: int = 64, seed: int = 0,
                           render_seed: int = 32345) -> dict:
    """side×shape systematicity（主候选）。

    训练/val/test_seen：left_shape∈{0,1}、right_shape∈{2,3}（canonical 侧-形），hue 自由。
    test_heldout：恰好一个物体用反规范侧-形配对（左 shape∈{2,3} 或右 shape∈{0,1}），另一个 canonical。
    返回 dict 结构与 ``pi/data/multiobject_v2.build_systematicity_split`` 对齐，额外含 schema/axis。
    """
    return _build_split("side_shape", n_train=n_train, n_val=n_val,
                        n_test_seen=n_test_seen, n_test_heldout=n_test_heldout,
                        res=res, seed=seed, render_seed=render_seed)


def build_hue_side_split(n_train: int = 600, n_val: int = 80,
                         n_test_seen: int = 40, n_test_heldout: int = 40,
                         res: int = 64, seed: int = 0,
                         render_seed: int = 42345) -> dict:
    """hue×side systematicity（备选）。

    训练/val/test_seen：left_hue∈{0..4}、right_hue∈{5..9}（canonical 侧-色），shape 自由。
    test_heldout：恰好一个物体的 hue 出现在错误侧，另一个 canonical。
    """
    return _build_split("hue_side", n_train=n_train, n_val=n_val,
                        n_test_seen=n_test_seen, n_test_heldout=n_test_heldout,
                        res=res, seed=seed, render_seed=render_seed)


def build_split(schema: str, **kwargs) -> dict:
    """按 schema 名分派到对应构造函数。"""
    if schema == "side_shape":
        return build_side_shape_split(**kwargs)
    if schema == "hue_side":
        return build_hue_side_split(**kwargs)
    raise ValueError(f"未知 schema：{schema!r}，应为 {_SCHEMAS}")


__all__ = [
    "SIDE_SHAPE_LEFT_CANONICAL_SHAPES",
    "SIDE_SHAPE_RIGHT_CANONICAL_SHAPES",
    "HUE_SIDE_LEFT_CANONICAL_HUES",
    "HUE_SIDE_RIGHT_CANONICAL_HUES",
    "build_side_shape_split",
    "build_hue_side_split",
    "build_split",
    "MultiObjectDataset",
    "SceneJudge",
    "build_mo_vocab",
    "render_text_mo",
    "render_scene",
]
