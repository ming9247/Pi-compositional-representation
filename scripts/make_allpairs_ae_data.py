"""为"同 token 数纯生成器隔离"造 AE 训练语料：覆盖全部 40×40 (hue,shape) 场景（含 counter）。

目的：32-token AE 若只在 canonical 600 图上训练，会因 encoder OOD 而无法重建 counter 形状
（roundtrip 仅 0.30），从而无法把"低 G2"干净地归因到生成器。把 AE 训练在**全 40×40 组合**上，
使 counter 形状对 AE 而言是 in-distribution → roundtrip 保真可≈0.95；而**生成器仍只在 canonical
train 上训练**（看不到 counter 组合），因此 G2 的差距只能来自生成器绑定，构成干净的隔离。

输出 data/prepared/allpairs_{train,val}_{imgs,labels}.npy（train 1440 / val 160）。
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import MO_HUE_N, MO_ORIENT, MO_SCALE, MO_SHAPE_N, _render_many  # noqa: E402


def main():
    prep = r"D:\Pi\data\prepared"
    rows = []
    for lh in range(MO_HUE_N):
        for ls in range(MO_SHAPE_N):
            for rh in range(MO_HUE_N):
                for rs in range(MO_SHAPE_N):
                    rows.append((lh, ls, rh, rs))
    rows = np.array(rows, dtype=np.int64)
    lab = np.zeros((len(rows), 6), dtype=np.int64)
    lab[:, :4] = rows
    lab[:, 4] = MO_SCALE
    lab[:, 5] = MO_ORIENT
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(lab))
    n_val = 160
    va = perm[:n_val]
    tr = perm[n_val:]
    print("total", len(lab), "train", len(tr), "val", len(va))
    tr_img = _render_many(lab[tr], 64, 777001, "allpairs_train")
    va_img = _render_many(lab[va], 64, 777002, "allpairs_val")
    np.save(os.path.join(prep, "allpairs_train_imgs.npy"), tr_img)
    np.save(os.path.join(prep, "allpairs_train_labels.npy"), lab[tr])
    np.save(os.path.join(prep, "allpairs_val_imgs.npy"), va_img)
    np.save(os.path.join(prep, "allpairs_val_labels.npy"), lab[va])
    print("saved allpairs_* ->", prep)


if __name__ == "__main__":
    main()
