"""准备 3D Shapes 子集，并做一次数据健全性检查（oracle 颜色还原准确率）。"""

from __future__ import annotations

import argparse
import sys

import numpy as np

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import (
    ShapesConfig, prepare_subset, build_palette, color_oracle, decode_labels,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--h5", type=str, default=r"D:\Pi\data\raw\3dshapes.h5")
    args = ap.parse_args()

    cfg = ShapesConfig(h5_path=args.h5, subset_size=args.n, seed=args.seed)
    imgs, labels = prepare_subset(cfg)
    print(f"images {imgs.shape} {imgs.dtype}  labels {labels.shape}")
    print("factor index ranges:", labels.min(0), labels.max(0))
    print("unique values per factor:", [len(np.unique(labels[:, i])) for i in range(6)])

    # 调色板 + oracle 检查：聚类还原出的颜色角色是否与真值一致
    pal = build_palette(imgs, labels, max_samples=min(100, len(imgs)))
    np.save(r"D:\Pi\data\prepared\palette.npy", pal, allow_pickle=True)
    ok_o = ok_f = ok_w = 0
    n = min(100, len(imgs))
    for i in range(n):
        f_, w_, o_ = color_oracle(imgs[i].astype(np.float32) / 255.0, pal)
        ok_f += int(f_ == labels[i][0])
        ok_w += int(w_ == labels[i][1])
        ok_o += int(o_ == labels[i][2])
    print(f"color oracle acc: floor {ok_f/n:.3f}  wall {ok_w/n:.3f}  object {ok_o/n:.3f}")

    # 唯一颜色数量（判断调色板规模）
    flat = imgs[:20].reshape(-1, 3)
    uniq = np.unique(flat, axis=0)
    print("unique colors in first 20 images:", len(uniq))


if __name__ == "__main__":
    main()
