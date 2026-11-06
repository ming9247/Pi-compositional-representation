"""构造 38,400 张平衡子集（A 类留出组合干净地排除在训练之外）。

A 类留出（预登记口径，见 docs/02 §6 / docs/04 §5.1）：
  10 组 (object_hue, shape) 二元组合**一张都不进训练**。留出的是"组合"
  而非整类 —— 每种颜色、每种形状在训练里仍然出现（因为只留出二元组合）。

构造大纲
-------
1. 枚举全部 480,000 个 (floor_hue, wall_hue, object_hue, scale, shape, orientation)
   （3D Shapes 全笛卡尔积），用 flat 行号索引；grid = ((fl*10+wa)*10+ob)*480
   + (scale*4+shape)*15 + orient（480 = 8 scale × 4 shape × 15 orient）。
2. 用 rng=default_rng(0) 从 40 个 (object_hue, shape) 组合里拉丁式挑 10 组：
   · 每个 color (object_hue) 恰好被覆盖 ≥1 次；
   · 每个 shape 被覆盖 ≥2 次。
3. 候选池 = 全部 − 这 10 组组合的所有行（即该 (object_hue,shape) 落在留出组内的行
   全部排除出训练，无论 fl/wall/scale/orient 怎么变）。
4. 用带配额的随机贪心从候选池挑 38,400 张，使各因子取值尽量均衡
   （目标每值 ≥1200，上限不超过均值 1.6 倍）。
5. 写 runs/heldout/heldout_manifest.json（A 类 10 组、各因子计数、抽取 seed、
   训练行下标数组），并打印硬断言。

用法::

    & $py scripts\\make_heldout_split.py --out D:\\Pi\\runs\\heldout

CPU 上即可运行（只读 h5 标签，不碰 GPU）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import (  # noqa: E402
    FACTOR_NAMES,
    FACTOR_SIZES,
    HUE_NAMES,
    SHAPE_NAMES,
)

DEFAULT_H5 = r"D:\Pi\data\raw\3dshapes.h5"

# 二进制组合留出：二值张量 marked[oh, shape]，True=留出组合
# A 类选择 constrains：


def choose_heldout_combos(rng: np.random.Generator) -> list[tuple[int, int]]:
    """拉丁式挑 10 组 (object_hue, shape)，覆盖每个 color≥1、每个 shape≥2。

    40 = 10 color × 4 shape。方案：先给 10 个 hue 连续分 shape，使各 shape≥2
    （pattern [0,1,2,3,0,1,2,3,0,1] → shape0=3,1=3,2=2,3=2），
    再对 hue 打乱，得到拉丁式覆盖。
    """
    hues = list(range(10))
    rng.shuffle(hues)
    shape_pattern = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]
    combos = [(int(hues[i]), int(shape_pattern[i])) for i in range(10)]
    # 校验覆盖
    from collections import Counter
    n_color = Counter(o for o, _ in combos)
    n_shape = Counter(s for _, s in combos)
    assert len(n_color) == 10 and all(v >= 1 for v in n_color.values()), \
        "A 类必须覆盖每个 color ≥1"
    assert all(v >= 2 for v in n_shape.values()), "A 类必须覆盖每个 shape ≥2"
    return combos


def build_factor_grid() -> np.ndarray:
    """枚举全部 FACTOR_SIZES 个配置 → (N, 6) int 数组（字典序, 快轴=orientation）。"""
    shape = FACTOR_SIZES
    axes = [np.arange(s) for s in shape]
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.stack([m.ravel() for m in mesh], axis=1)


def flat_index(cfg: np.ndarray) -> np.ndarray:
    """(...,6) 因子下标 → h5 行号。grid = ((fl*10+wa)*10+ob)*480 + (sc*4+shape)*15 + orient。"""
    cfg = np.asarray(cfg, dtype=np.int64)
    ob = (cfg[..., 0] * 10 + cfg[..., 1]) * 10 + cfg[..., 2]
    inner = (cfg[..., 3] * 4 + cfg[..., 4]) * 15 + cfg[..., 5]
    return ob * (8 * 4 * 15) + inner


def heldout_mask(grid: np.ndarray, combos: list[tuple[int, int]]) -> np.ndarray:
    """grid (N,6)；返回 bool mask，True 的行其 (object_hue,shape) 落在留出组。"""
    m = np.zeros(len(grid), dtype=bool)
    for oh, sh in combos:
        m |= (grid[:, 2] == oh) & (grid[:, 4] == sh)
    return m


def greedy_balanced(pool_idx: np.ndarray, grid: np.ndarray, n: int,
                    rng: np.random.Generator):
    """带配额的随机贪心：从候选池挑 n 张，各因子取值尽量均衡。

    上限 U[f][v] = ceil(mean_f * 1.6)，其中 mean_f = n/len(f)。
    处理顺序：候选（已洗牌）逐张过；若取某张不会让任一因子取值超过上限则收下，
    直到集满 n 张或候选耗尽。
    """
    n_f = len(FACTOR_SIZES)
    upper = [int(np.ceil(n / FACTOR_SIZES[f] * 1.6)) for f in range(n_f)]
    max_choice = int(np.sum(upper))  # 提示量，实际按逐因子校验
    counts = [np.zeros(FACTOR_SIZES[f], dtype=np.int64) for f in range(n_f)]
    pool = pool_idx[rng.permutation(len(pool_idx))]      # 洗牌候选
    chosen = []
    for idx in pool:
        if len(chosen) >= n:
            break
        cfg = grid[idx]
        ok = True
        for f in range(n_f):
            v = int(cfg[f])
            if counts[f][v] + 1 > upper[f]:
                ok = False
                break
        if ok:
            chosen.append(int(idx))
            for f in range(n_f):
                counts[f][int(cfg[f])] += 1
    return np.array(chosen, dtype=np.int64), counts, upper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\heldout")
    ap.add_argument("--h5", type=str, default=DEFAULT_H5)
    ap.add_argument("--n", type=int, default=38400,
                    help="平衡子集总张数（MVP §5.1 = 38,400）")
    ap.add_argument("--seed", type=int, default=0, help="A 类选择 + 抽取 seed")
    ap.add_argument("--upper-scale", type=float, default=1.6,
                    help="因子计数上限 = 均值 × 上限缩放")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    n = args.n

    # ---- 1) 枚举全笛卡尔积 ----
    grid = build_factor_grid()
    print(f"总组合 = {len(grid)}  (期望 {np.prod(FACTOR_SIZES)})")

    # ---- 2) A 类 10 组 ----
    combos = choose_heldout_combos(rng)
    print("\n【A 类留出组合】 (object_hue, shape) —— 一张都不进训练")
    for oh, sh in combos:
        print(f"  {HUE_NAMES[oh]:>8} × {SHAPE_NAMES[sh]:<8} : (oh={oh}, shape={sh})")

    # ---- 3) 候选池 = 全部 - 留出组合所有行 ----
    ho_mask = heldout_mask(grid, combos)
    keep = ~ho_mask
    pool_idx = np.nonzero(keep)[0]
    n_heldout = int(ho_mask.sum())
    print(f"\n留出组合张数 = {n_heldout} (= {len(combos)} 组合 × {n_heldout // len(combos)} 张/组合)")
    print(f"候选池 = {len(pool_idx)} 张（应 = 480000 − {n_heldout}）")

    # ---- 4) 配额随机贪心挑 n 张 ----
    chosen, counts, upper = greedy_balanced(pool_idx, grid, n, rng)
    chosen = np.sort(chosen)
    print(f"\n已选训练子集 = {len(chosen)} 张（目标 {n}）")
    if len(chosen) != n:
        raise SystemExit(f"贪心只凑到 {len(chosen)} 张，不足 {n} —— 应加大候选池或放宽上限")

    # ---- 5) 校验 + 因子计数表 ----
    sub = grid[chosen]
    print("\n【各因子取值计数】 (目标每值 ≥1200，上限=均值×%.1f)" % args.upper_scale)
    total_cols = 0
    for f in range(len(FACTOR_SIZES)):
        name = FACTOR_NAMES[f]
        vals = FACTOR_SIZES[f]
        mean = n / vals
        cnt = np.bincount(sub[:, f], minlength=vals)
        ok_lo = all(c >= 1200 for c in cnt)
        ok_hi = all(c <= float(np.ceil(mean * args.upper_scale)) for c in cnt)
        total_cols += vals
        line = f"  {name:<12} mean={mean:7.1f} => " + " ".join(f"{c}" for c in cnt)
        line += f"  [lo:1200={'OK' if ok_lo else 'FAIL'}, hi<={np.ceil(mean*args.upper_scale):.0f}:{'OK' if ok_hi else 'FAIL'}]"
        print(line)
    assert all(np.bincount(sub[:, f], minlength=FACTOR_SIZES[f]).min() >= 1200
               for f in range(len(FACTOR_SIZES))), "存在因子取值 <1200"
    for f in range(len(FACTOR_SIZES)):
        mean = n / FACTOR_SIZES[f]
        up = float(np.ceil(mean * args.upper_scale))
        assert np.bincount(sub[:, f], minlength=FACTOR_SIZES[f]).max() <= up, \
            f"因子 {FACTOR_NAMES[f]} 某取值超过上限"

    # ---- 零泄漏断言 ----
    # ① 训练里不含任何 (object_hue, shape) 在留出组内
    tr_oh_sh = set(zip(sub[:, 2], sub[:, 4]))
    leak = tr_oh_sh & set(combos)
    assert not leak, f"训练集泄漏了留出组合: {leak}"
    # ② 每个 color、每个 shape 单独仍出现
    for oh in range(10):
        assert (sub[:, 2] == oh).any(), f"object_hue {oh} 没进训练"
    for sh in range(4):
        assert (sub[:, 4] == sh).any(), f"shape {sh} 没进训练"
    # ③ 总行数
    assert len(chosen) == n, "总行数 != 38400"

    # ---- manifest ----
    manifest = {
        "description": "A 类留出 + 38,400 张平衡子集（MVP §5.1）。训练不包含任何留出组合。",
        "seed": int(args.seed),
        "n_train": int(n),
        "n_total_combs": int(len(grid)),
        "n_heldout_rows": int(n_heldout),
        "upper_scale": float(args.upper_scale),
        "factor_sizes": list(FACTOR_SIZES),
        "factor_names": list(FACTOR_NAMES),
        "heldout_object_shape": [{"object_hue": oh, "shape": sh,
                                  "color": HUE_NAMES[oh], "shape_name": SHAPE_NAMES[sh]}
                                 for oh, sh in combos],
        "factor_counts": {
            name: [int(c) for c in np.bincount(sub[:, f],
                                               minlength=FACTOR_SIZES[f])]
            for f, name in enumerate(FACTOR_NAMES)
        },
        "train_idx_npy": "train_idx_38400_holdout.npy",
    }
    with open(os.path.join(args.out, "heldout_manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # 训练行下标数组（img 直接从 h5 对应行号读，见 load_subset_rows）
    np.save(os.path.join(args.out, manifest["train_idx_npy"]), chosen)

    # 另存 A 类留出组合的所有行号（G2 base 参考 / 校验用；测试主用 RefGrid 取真值图）
    a_rows = np.nonzero(ho_mask)[0]
    np.save(os.path.join(args.out, "heldout_A_rows.npy"), a_rows)

    print("\n【硬断言】")
    print("  ① 训练集不含任何留出 (object_hue,shape) 组合   -> OK" if not leak else "  FAIL")
    print("  ② 每个 color / shape 单独在训练中仍出现        -> OK")
    print("  ③ 总行数 == %d                                    -> OK" % n)
    print(f"\nmanifest: {os.path.join(args.out, 'heldout_manifest.json')}")
    print(f"train idx: {os.path.join(args.out, manifest['train_idx_npy'])}")
    print(f"heldout A rows: {os.path.join(args.out, 'heldout_A_rows.npy')}")


if __name__ == "__main__":
    main()