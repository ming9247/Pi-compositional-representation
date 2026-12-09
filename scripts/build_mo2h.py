"""构建更难的 mo2h 组合基准（变量布局+尺寸+干扰物），并校准 HardJudge。

复用 mo2 的 (hue×shape) systematicity 标签，仅重渲染布局。产物：
  data/prepared/mo2h_{split}_imgs.npy / _labels.npy
  data/prepared/mo2h_meta_{split}.json     (每图 left/right/dist 位置尺寸，供 HardJudge)
  data/prepared/mo2h_test_heldout_which.npy
"""
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject_hard import build_hard_split, HardJudge  # noqa: E402

PREP = r"D:\Pi\data\prepared"
OUT = r"D:\Pi\runs\ec_hard"
RES = 64
SPLITS = {"train": 0, "val": 1, "test_seen": 2, "test_heldout": 3}


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(PREP, exist_ok=True)
    for sp, seed in SPLITS.items():
        lab = np.load(os.path.join(PREP, f"mo2_{sp}_labels.npy"))
        imgs, labels, meta = build_hard_split(lab, res=RES, seed=seed, distractor_prob=0.5)
        np.save(os.path.join(PREP, f"mo2h_{sp}_imgs.npy"), imgs)
        np.save(os.path.join(PREP, f"mo2h_{sp}_labels.npy"), labels)
        json.dump(meta, open(os.path.join(PREP, f"mo2h_meta_{sp}.json"), "w"), ensure_ascii=False)
        print(f"{sp}: imgs {imgs.shape} labels {labels.shape} meta {len(meta)} "
              f"distractor_frac={np.mean([m['dist'] is not None for m in meta]):.2f}")
    # which
    w = np.load(os.path.join(PREP, "mo2_test_heldout_which.npy"))
    np.save(os.path.join(PREP, "mo2h_test_heldout_which.npy"), w)

    # 校准 judge（GT 图应 ≈100%）
    imgs = np.concatenate([np.load(os.path.join(PREP, f"mo2h_test_{s}_imgs.npy")) for s in ("seen", "heldout")], 0)
    labs = np.concatenate([np.load(os.path.join(PREP, f"mo2h_test_{s}_labels.npy")) for s in ("seen", "heldout")], 0)
    meta = (json.load(open(os.path.join(PREP, "mo2h_meta_test_seen.json"))) +
            json.load(open(os.path.join(PREP, "mo2h_meta_test_heldout.json"))))
    judge = HardJudge(meta, res=RES)
    sc = judge.score(imgs, labs)
    print(f"[HardJudge 校准] GT both_acc={sc['both_acc']:.4f} left={sc['left_acc']:.4f} right={sc['right_acc']:.4f}")

    # 目检网格（前 8 张 heldout）
    ho = np.load(os.path.join(PREP, "mo2h_test_heldout_imgs.npy"))[:8]
    rows = [ho[i] for i in range(len(ho))]
    Image.fromarray(np.concatenate(rows, axis=1)).save(os.path.join(OUT, "hard_grid.png"))
    print("saved", os.path.join(OUT, "hard_grid.png"))


if __name__ == "__main__":
    main()
