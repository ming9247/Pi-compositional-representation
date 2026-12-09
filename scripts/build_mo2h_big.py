"""构建校准版 mo2hb（更多训练图 + 干扰物 0.25 + 变布局/尺寸），并校准 HardJudge。

训练集从 canonical 组合**随机采样**（规模可控），heldout 用 counter 组合（零泄漏）。
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject_hard import build_hard_split, HardJudge  # noqa: E402
from pi.data.multiobject_v2 import canonical_pairs, counter_pairs  # noqa: E402

PREP = r"D:\Pi\data\prepared"
RES = 64
DP = 0.25          # 干扰物概率（0.5→0.25，降难度）
N_TRAIN, N_VAL, N_SEEN, N_HELD = 2400, 300, 40, 40


def _maps():
    can, cnt = {}, {}
    for h, s in canonical_pairs(2):
        can.setdefault(h, []).append(s)
    for h, s in counter_pairs(2):
        cnt.setdefault(h, []).append(s)
    return can, cnt


def sample_canonical(rng, n):
    can, _ = _maps()
    out = np.empty((n, 6), np.int64)
    for i in range(n):
        lh = int(rng.integers(0, 10)); rh = int(rng.integers(0, 10))
        out[i] = [lh, int(rng.choice(can[lh])), rh, int(rng.choice(can[rh])), 7, 7]
    return out


def sample_heldout(rng, n):
    can, cnt = _maps()
    out = np.empty((n, 6), np.int64); which = np.empty(n, np.int64)
    for i in range(n):
        lh = int(rng.integers(0, 10)); rh = int(rng.integers(0, 10))
        j = int(rng.integers(0, 2))
        if j == 0:
            ls = int(rng.choice(cnt[lh])); rs = int(rng.choice(can[rh]))
        else:
            ls = int(rng.choice(can[lh])); rs = int(rng.choice(cnt[rh]))
        out[i] = [lh, ls, rh, rs, 7, 7]; which[i] = j
    return out, which


def main():
    os.makedirs(PREP, exist_ok=True)
    rng = np.random.default_rng(2024)
    specs = {
        "train": sample_canonical(rng, N_TRAIN),
        "val": sample_canonical(rng, N_VAL),
        "test_seen": sample_canonical(rng, N_SEEN),
    }
    hl, which = sample_heldout(rng, N_HELD)
    specs["test_heldout"] = hl
    seed = {"train": 10, "val": 11, "test_seen": 12, "test_heldout": 13}
    for sp, lab in specs.items():
        imgs, labels, meta = build_hard_split(lab, res=RES, seed=seed[sp], distractor_prob=DP)
        np.save(os.path.join(PREP, f"mo2hb_{sp}_imgs.npy"), imgs)
        np.save(os.path.join(PREP, f"mo2hb_{sp}_labels.npy"), labels)
        json.dump(meta, open(os.path.join(PREP, f"mo2hb_meta_{sp}.json"), "w"), ensure_ascii=False)
        print(f"{sp}: {imgs.shape} labels {labels.shape} distractor {np.mean([m['dist'] is not None for m in meta]):.2f}")
    np.save(os.path.join(PREP, "mo2hb_test_heldout_which.npy"), which)

    imgs = np.concatenate([np.load(os.path.join(PREP, f"mo2hb_test_{s}_imgs.npy")) for s in ("seen", "heldout")], 0)
    labs = np.concatenate([np.load(os.path.join(PREP, f"mo2hb_test_{s}_labels.npy")) for s in ("seen", "heldout")], 0)
    meta = (json.load(open(os.path.join(PREP, "mo2hb_meta_test_seen.json"))) +
            json.load(open(os.path.join(PREP, "mo2hb_meta_test_heldout.json"))))
    sc = HardJudge(meta, res=RES).score(imgs, labs)
    print(f"[HardJudge校准] GT both_acc={sc['both_acc']:.4f}")


if __name__ == "__main__":
    main()
