"""把 A 类留出 manifest 转成训练可直接用的数据 / 入口。

关键点
------
现有训练管线 ShapesConfig(seed=...) 只认"从 h5 随机抽 N 张"。本脚本不破坏它：
- 给 ShapesConfig 新增可选字段 preset_indices（pi/data/shapes3d.py 已加，默认 None）；
- ShapesSubset 若给了 preset_indices 就用它（load_subset_rows 读对应 h5 行号），
  否则完全走原来的 prepare_subset —— 旧调用不受任何影响。

本脚本实际做的事
---------------
1. 从 runs/heldout/heldout_manifest.json 读 38,400 张的**训练行下标数组**，
   → 另存 runs/heldout/train_idx_38400_holdout.npy（manifest 本就把下标数组直接
     存成同名 npy，这里再落一个明确的副本，方便训练脚本直接引用路径）。
2. 另存"含 A 类组合的图像行号数组"（G2 base 参考用；评估主用 RefGrid 从 h5 取
   真值图，见 eval_heldout.py）。
3. 打印可直接喂给训练的训练入口 JSON/路径，供 Lead 排 ②-3。

用法::

    & $py scripts\\prepare_heldout.py --manifest D:\\Pi\\runs\\heldout\\heldout_manifest.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import (  # noqa: E402
    ShapesConfig, ShapesSubset,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str,
                    default=r"D:\Pi\runs\heldout\heldout_manifest.json")
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\heldout")
    args = ap.parse_args()

    with open(args.manifest, encoding="utf-8") as f:
        m = json.load(f)
    os.makedirs(args.out, exist_ok=True)

    train_idx_path = os.path.join(args.out, m["train_idx_npy"])
    if os.path.exists(train_idx_path):
        train_idx = np.load(train_idx_path)
    else:
        raise SystemExit(f"找不到 {train_idx_path}，先跑 make_heldout_split.py")

    print(f"train_idx shape = {train_idx.shape}（目标 [{m['n_train']}]）")
    print(f"A 类留出组合 = {m['heldout_object_shape']}")

    # 另存清晰的副本路径（与 manifest 同内容，路径独立可引用）
    out_train = os.path.join(args.out, "train_idx_38400_holdout.npy")
    np.save(out_train, train_idx)
    print(f"保存 train idx -> {out_train}")

    # A 类组合的图像行号（G2 base 参考；评估主用 RefGrid 从 h5 取真值图）
    a_rows_path = os.path.join(args.out, "heldout_A_rows.npy")
    if os.path.exists(a_rows_path):
        a_rows = np.load(a_rows_path)
        print(f"含 A 类组合的图像行号 = {len(a_rows)} -> {a_rows_path}")
    else:
        print(f"（跳过：未找到 {a_rows_path}，不影响训练；评估主用 RefGrid）")

    # 轻量冒烟：只读**前 512 行**验证 preset 读取路径，绝不加载全部 38,400 张。
    # （旧版这里实例化 ShapesSubset(train=True) 会真的读满 38,400 张，用的是散点
    #  花式索引 → 虚拟内存爆到 26 GiB、拖垮整机。现在 load_subset_rows 已改为
    #  「分段连续切片 + 缓存」，即使全量内存也有界；但冒烟仍只用 512 行。）
    from pi.data.shapes3d import load_subset_rows, decode_labels
    import time
    n_probe = min(512, len(train_idx))
    probe = train_idx[:n_probe]
    t0 = time.time()
    imgs_s, lab_s = load_subset_rows(
        m.get("h5_path") or r"D:\Pi\data\raw\3dshapes.h5", probe, verbose=True)
    print(f"\n[preset 冒烟] 读 {n_probe} 行耗时 {time.time()-t0:.1f}s  "
          f"img {imgs_s.shape} {imgs_s.dtype}")
    print("标签范围:", lab_s.min(0), lab_s.max(0))
    print("因子唯一值:", [int(len(np.unique(lab_s[:, i]))) for i in range(6)])

    # 零泄漏断言：直接用 h5 的 labels（仅 23 MB）核对 38,400 训练池**确实不含**
    # 任何留出 (object_hue, shape) 组合。
    import h5py
    held = {(c["object_hue"], c["shape"]) for c in m["heldout_object_shape"]}
    with h5py.File(r"D:\Pi\data\raw\3dshapes.h5", "r") as f:
        lab_all = decode_labels(np.asarray(f["labels"][train_idx], dtype=np.float64))
    leak = sum(1 for r in lab_all if (int(r[2]), int(r[4])) in held)
    print(f"\n[零泄漏断言] 训练池中含留出(object_hue,shape)组合的行数 = {leak}（必须为 0）")
    assert leak == 0, "训练池泄漏：含有 A 类留出组合！"


if __name__ == "__main__":
    main()