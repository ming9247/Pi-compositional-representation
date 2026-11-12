"""交互型任务 v2：色×形共现相关（systematicity）的数据构造。

设计
----
复用 pi/data/multiobject.py 的渲染器 / 文本 / judge / Dataset（MO_SCALE=7、共享中性渐变
背景、左右固定、hue∈10 × shape∈4）。唯一的区别是**训练分布让色与形相关**：

· 规范配对 canonical_pairs = [(h, h%4)] + [(h, (h+1)%4)]，h=0..9 → 共 20 对。
  每个 hue 只与 2 个 shape 共现；每个 shape 仍出现于 5 个 hue。
· 反规范配对 counter_pairs = 全部 40 − canonical = 20 对，**训练/验证/已见测试里一律不出现**。
· train/val/test_seen：两个物体都从 canonical 抽。
· test_heldout(G2)：恰好一个物体用 counter 配对、另一个用 canonical（左右各半）。

目的：如果模型把"颜色词→形状词"学成**联合映射**（每色只会画它见过的 2 个形状），那么给一个
counter (h,s) 时它可能"色调对、形状掰回见过的形状"→ G2 掉下来；若它仍把 hue/shape 当独立因子，
G2 会≈1（仍太易）。这是真正让因子交互的冒烟。

零泄漏：train/val/test_seen 任何物体的 (hue,shape) 都不得是 counter 配对（硬断言）。
"""

from __future__ import annotations

import numpy as np

from pi.data.multiobject import (  # 复用现有渲染器/常量/judge/Dataset
    MO_HUE_N, MO_ORIENT, MO_SCALE, MO_SHAPE_N, MultiObjectDataset,
    SceneJudge, _render_many, build_mo_vocab, render_scene, render_text_mo,
)


def canonical_pairs(shapes_per_hue: int = 2) -> list[tuple[int, int]]:
    """规范配对：每色与 `shapes_per_hue` 个形状共现。

    shapes_per_hue=2（默认，docs/17 原设定）：每色与 (h%4) 与 ((h+1)%4) 两个形状共现 → 20 对。
    shapes_per_hue=3（验证1「更大 canonical 集」）：每色与 3 个形状共现 → 30 对，counter 只剩 10 对。
    """
    assert 1 <= shapes_per_hue <= MO_SHAPE_N, f"shapes_per_hue 须在 1..{MO_SHAPE_N}"
    pairs = []
    for h in range(MO_HUE_N):
        for d in range(shapes_per_hue):
            pairs.append((h, (h + d) % MO_SHAPE_N))
    # 去重并保持顺序
    seen, out = set(), []
    for p in pairs:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def all_pairs() -> list[tuple[int, int]]:
    return [(h, s) for h in range(MO_HUE_N) for s in range(MO_SHAPE_N)]


def counter_pairs(shapes_per_hue: int = 2) -> list[tuple[int, int]]:
    can = set(canonical_pairs(shapes_per_hue))
    return [p for p in all_pairs() if p not in can]


def _to_label(rows4) -> np.ndarray:
    rows4 = np.asarray(rows4, dtype=np.int64)
    lab = np.zeros((len(rows4), 6), dtype=np.int64)
    lab[:, 0] = rows4[:, 0]
    lab[:, 1] = rows4[:, 1]
    lab[:, 2] = rows4[:, 2]
    lab[:, 3] = rows4[:, 3]
    lab[:, 4] = MO_SCALE
    lab[:, 5] = MO_ORIENT
    return lab


def build_systematicity_split(n_train: int = 600, n_val: int = 80,
                              n_test_seen: int = 40, n_test_heldout: int = 40,
                              res: int = 64, seed: int = 0, render_seed: int = 22345,
                              shapes_per_hue: int = 2):
    """构造 train/val/test_seen（全 canonical）+ test_heldout（一物体 counter）。

    返回 dict：train/val/test_seen/test_heldout 的 imgs(uint8) 与 labels(int64[6])，
    test_heldout 额外返回 which（0=左物体是 counter，1=右物体是 counter），
    以及 canonical_pairs / counter_pairs / 覆盖率 / 零泄漏标记。

    shapes_per_hue：每色共现的形状数（2=docs/17 原设定；3=更大 canonical 集）。
    """
    can = canonical_pairs(shapes_per_hue)
    cnt = counter_pairs(shapes_per_hue)
    can_set = set(can)
    cnt_set = set(cnt)
    A = len(can)                          # 20 或 30
    assert len(cnt) == MO_HUE_N * MO_SHAPE_N - len(can), \
        f"counter 数不对：{len(cnt)}（应为 {MO_HUE_N * MO_SHAPE_N - len(can)}）"
    assert len(cnt) >= 4, "counter 太少，无法构造多样的 test_heldout"

    rng = np.random.default_rng(seed)

    # 全部 canonical×canonical 场景（20×20=400）
    all_scenes = []
    for lc in can:
        for rc in can:
            all_scenes.append((lc[0], lc[1], rc[0], rc[1]))
    all_scenes = np.array(all_scenes, dtype=np.int64)
    n_scenes = len(all_scenes)

    def sample_scenes(n):
        # 可有放回：n 可能 > 400
        idx = rng.choice(n_scenes, size=n, replace=(n > n_scenes))
        return all_scenes[idx]

    # train / val：从 canonical×canonical 抽；为保证 train/val 尽量不相交，先分块
    perm = rng.permutation(n_scenes)
    n_val_take = min(n_val, n_scenes)
    val_rows = all_scenes[perm[:n_val_take]] if n_val_take == n_val else sample_scenes(n_val)
    # train：优先用剩余唯一场景，不够再有放回补
    remaining = all_scenes[perm[n_val_take:]]
    if len(remaining) >= n_train:
        tr_rows = remaining[rng.permutation(len(remaining))[:n_train]]
    else:
        extra = n_train - len(remaining)
        tr_rows = np.concatenate([remaining, all_scenes[rng.choice(n_scenes, extra, replace=True)]], 0)

    # test_seen：canonical×canonical 抽样
    seen_rows = all_scenes[rng.choice(n_scenes, size=n_test_seen, replace=(n_test_seen > n_scenes))]

    # test_heldout：恰好一物体 counter，另一 canonical
    ho_rows, which = [], []
    for k in range(n_test_heldout):
        cp = cnt[k % len(cnt)]
        partner = can[int(rng.integers(0, A))]
        if k % 2 == 0:      # 左=counter
            ho_rows.append((cp[0], cp[1], partner[0], partner[1]))
            which.append(0)
        else:               # 右=counter
            ho_rows.append((partner[0], partner[1], cp[0], cp[1]))
            which.append(1)
    ho_rows = np.array(ho_rows, dtype=np.int64)
    which = np.array(which, dtype=np.int64)

    train_labels = _to_label(tr_rows)
    val_labels = _to_label(val_rows)
    seen_labels = _to_label(seen_rows)
    ho_labels = _to_label(ho_rows)

    # ---- 零泄漏硬断言：train/val/test_seen 任何物体不得是 counter 配对 ----
    def _leak(labels, tag):
        bad = 0
        for row in labels:
            if (int(row[0]), int(row[1])) in cnt_set:
                bad += 1
            if (int(row[2]), int(row[3])) in cnt_set:
                bad += 1
        assert bad == 0, f"[零泄漏失败] {tag} 含 {bad} 个 counter 配对物体"
        return bad

    l_tr = _leak(train_labels, "train")
    l_va = _leak(val_labels, "val")
    l_ts = _leak(seen_labels, "test_seen")
    # test_heldout 断言：恰好 1 个 counter 物体，且它确实是 counter、另一个是 canonical
    for i, row in enumerate(ho_labels):
        c_left = (int(row[0]), int(row[1])) in cnt_set
        c_right = (int(row[2]), int(row[3])) in cnt_set
        assert int(c_left) + int(c_right) == 1, f"test_heldout[{i}] 不是恰好 1 个 counter 物体"
        assert (int(row[0]), int(row[1])) in can_set or c_left
        assert (int(row[2]), int(row[3])) in can_set or c_right
        # 与 which 一致
        assert (which[i] == 0) == c_left, f"test_heldout[{i}] which 与 counter 位置不一致"

    # ---- 渲染 ----
    train_imgs = _render_many(train_labels, res, render_seed, "train")
    val_imgs = _render_many(val_labels, res, render_seed + 1, "val")
    seen_imgs = _render_many(seen_labels, res, render_seed + 2, "seen")
    ho_imgs = _render_many(ho_labels, res, render_seed + 3, "heldout")

    # ---- 覆盖计数（train 里每个 hue 只与它的 canonical shapes 共现） ----
    def _pairs_in(labels):
        s = set()
        for row in labels:
            s.add((int(row[0]), int(row[1])))
            s.add((int(row[2]), int(row[3])))
        return s

    train_pairs_seen = _pairs_in(train_labels)
    coverage = {
        "train_has_only_canonical": bool(train_pairs_seen.issubset(can_set)),
        "n_canonical_covered_train": int(len(train_pairs_seen & can_set)),
        "n_counter_in_train": int(len(train_pairs_seen & cnt_set)),
        "left_hue_covered": int((np.bincount(train_labels[:, 0], minlength=MO_HUE_N) > 0).sum()),
        "left_shape_covered": int((np.bincount(train_labels[:, 1], minlength=MO_SHAPE_N) > 0).sum()),
        "right_hue_covered": int((np.bincount(train_labels[:, 2], minlength=MO_HUE_N) > 0).sum()),
        "right_shape_covered": int((np.bincount(train_labels[:, 3], minlength=MO_SHAPE_N) > 0).sum()),
    }

    return {
        "res": res,
        "canonical_pairs": can,
        "counter_pairs": cnt,
        "train_imgs": train_imgs, "train_labels": train_labels,
        "val_imgs": val_imgs, "val_labels": val_labels,
        "test_seen_imgs": seen_imgs, "test_seen_labels": seen_labels,
        "test_heldout_imgs": ho_imgs, "test_heldout_labels": ho_labels,
        "test_heldout_which": which,
        "n_scenes_unique": int(n_scenes),
        "coverage": coverage,
        "zero_leak": True,
    }
