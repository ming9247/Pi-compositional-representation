"""P1 tokenizer heldout 数据：200 个 counterfactual 场景（独立渲染种子，零训练污染）。

用途
----
docs/65 §4.2/§5.2 的 tokenizer heldout gate：训练/验证/已见测试（mo2_128_train/val/
test_seen/test_heldout）都不含 counter 配对；本脚本用**独立 render_seed** 额外渲染
200 个「恰好一个物体是 counter 配对、另一个是 canonical 配对」的场景，只用于
tokenizer heldout roundtrip / shape-hue 分解评估。

构造规则（与 build_systematicity_split 的 test_heldout 同构，但更大且 partner 确定）
-------------------------------------------------------------------------------
· k=0..199；counter 配对 = counter_pairs(2)[k % 20]，20 个 counter 配对各出现 10 次；
· partner（另一个物体的 canonical 配对）= canonical_pairs(2)[(k*7+3) % 20]，
  7 与 20 互质 → 每 20 个场景覆盖全部 20 个 canonical 配对（每个 10 次）；
· 偶数 k：counter 在左（which=0）；奇数 k：counter 在右（which=1）→ 左右各 100；
· labels 6 维格式与现有数据一致：[left_hue, left_shape, right_hue, right_shape,
  scale=MO_SCALE, orientation=MO_ORIENT]。

输出
----
data/prepared/mo2_128_tokenheldout_imgs.npy   uint8 (200,128,128,3) NHWC
data/prepared/mo2_128_tokenheldout_labels.npy int64 (200,6)
data/prepared/mo2_128_tokenheldout_which.npy  int64 (200,)  0=左 counter, 1=右 counter
runs/factorization/tokenheldout_manifest.json  统计 / 哈希 / 零训练污染声明

用法::

    & D:\\Pi\\.venv\\Scripts\\python.exe scripts\\make_token_heldout.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, r"D:\Pi")

try:  # Windows 控制台默认 GBK，统一成 UTF-8 避免中文/符号打印报错
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from pi.data.multiobject import (  # noqa: E402
    MO_FACTOR_NAMES,
    MO_FACTOR_SIZES,
    MO_GRAD_AMP,
    MO_ORIENT,
    MO_SCALE,
    _render_many,
)
from pi.data.multiobject_v2 import canonical_pairs, counter_pairs  # noqa: E402
from pi.data.shapes3d import HUE_NAMES, SHAPE_NAMES  # noqa: E402

DEFAULT_RENDER_SEED = 20261121
# 现有 mo2_128 数据的渲染种子（见 runs/controlled_bench/manifests/mo2_128 与
# pi.data.multiobject_v2.build_systematicity_split），heldout 必须不与之重叠。
RESERVED_RENDER_SEEDS = (22345, 22346, 22347, 22348)


def build_token_heldout(n: int = 200, res: int = 128, render_seed: int = DEFAULT_RENDER_SEED,
                        shapes_per_hue: int = 2, existing_label_sets: dict | None = None):
    """构造并渲染 200 个**唯一** counterfactual 场景（纯函数，无副作用）。

    构造（审计修复版）
    -----------------
    for ci in 0..19（counter 索引）:
        for occ in 0..9:
            base partner pi = (ci*7 + occ) % 20；若该 (ci, pi, side) 与现有任意
            split 的完整 4-tuple 冲突，则按确定性顺序向后换 partner，直到不冲突；
            side = occ % 2（0=左 counter, 1=右 counter）。
    这样每个 counter 配对 10 次（左 5/右 5），200 个 (ci, pi, side) 唯一，
    每个 canonical partner 约 10 次，且与 train/val/test_seen/test_heldout 的
    label 4-tuple 交集为 0。
    """
    can = canonical_pairs(shapes_per_hue)
    cnt = counter_pairs(shapes_per_hue)
    assert len(can) == 20, f"canonical_pairs({shapes_per_hue}) 应为 20 对，实际 {len(can)}"
    assert len(cnt) == 20, f"counter_pairs({shapes_per_hue}) 应为 20 对，实际 {len(cnt)}"
    assert n == 200, f"本协议固定 n=200，收到 {n}"
    if render_seed in RESERVED_RENDER_SEEDS:
        raise ValueError(f"render_seed={render_seed} 与现有 train/val/test 种子重叠：{RESERVED_RENDER_SEEDS}")

    can_set, cnt_set = set(can), set(cnt)
    cnt_index = {tuple(p): i for i, p in enumerate(cnt)}
    can_index = {tuple(p): i for i, p in enumerate(can)}

    # 从现有 split 收集 "禁止的 (counter_idx, side, partner_idx)"（完整 4-tuple 冲突）
    forbidden = defaultdict(set)
    if existing_label_sets:
        for split, labels in existing_label_sets.items():
            for row in np.asarray(labels):
                lp = (int(row[0]), int(row[1]))
                rp = (int(row[2]), int(row[3]))
                if lp in cnt_index and rp in can_index:
                    forbidden[cnt_index[lp]].add((0, can_index[rp]))
                elif rp in cnt_index and lp in can_index:
                    forbidden[cnt_index[rp]].add((1, can_index[lp]))
                # canonical×canonical（train/val/test_seen）不可能与"恰好 1 counter"场景冲突

    rows = np.zeros((n, 4), dtype=np.int64)
    which = np.zeros((n,), dtype=np.int64)
    counter_side_counts = {f"{h},{s}": {"left": 0, "right": 0} for h, s in cnt}
    idx = 0
    for ci, cp in enumerate(cnt):
        used = {0: set(), 1: set()}
        for occ in range(10):
            side = occ % 2                      # 0=左 counter, 1=右 counter
            base = (ci * 7 + occ) % len(can)
            pick = None
            for shift in range(len(can)):
                cand = (base + shift) % len(can)
                if cand in used[side]:
                    continue
                if (side, cand) in forbidden.get(ci, set()):
                    continue
                pick = cand
                break
            assert pick is not None, f"counter={ci} occ={occ} 找不到不冲突的 partner"
            used[side].add(pick)
            partner = can[pick]
            key = f"{cp[0]},{cp[1]}"
            if side == 0:      # 偶数 occ：counter 在左
                rows[idx] = (cp[0], cp[1], partner[0], partner[1])
                which[idx] = 0
                counter_side_counts[key]["left"] += 1
            else:              # 奇数 occ：counter 在右
                rows[idx] = (partner[0], partner[1], cp[0], cp[1])
                which[idx] = 1
                counter_side_counts[key]["right"] += 1
            idx += 1
        assert len(used[0]) == 5 and len(used[1]) == 5, \
            f"counter={ci} 左右 partner 数不是 5/5：{len(used[0])}/{len(used[1])}"

    labels = np.zeros((n, 6), dtype=np.int64)
    labels[:, :4] = rows
    labels[:, 4] = MO_SCALE
    labels[:, 5] = MO_ORIENT

    # ---- 构造期硬断言 ----
    assert len(labels) == 200, f"场景数不是 200：{len(labels)}"
    assert np.isfinite(labels.astype(np.float64)).all(), "labels 含 NaN/Inf"
    scene_tuples = [tuple(int(x) for x in row) for row in rows.tolist()]
    assert len(set(scene_tuples)) == 200, \
        f"场景 4-tuple 不唯一：unique={len(set(scene_tuples))}/200"
    for i, row in enumerate(labels):
        lp = (int(row[0]), int(row[1]))
        rp = (int(row[2]), int(row[3]))
        assert lp in can_set or lp in cnt_set, f"scene[{i}] 左物体 {(lp)} 不属于 canonical∪counter"
        assert rp in can_set or rp in cnt_set, f"scene[{i}] 右物体 {(rp)} 不属于 canonical∪counter"
        is_l_cnt = lp in cnt_set
        is_r_cnt = rp in cnt_set
        assert int(is_l_cnt) + int(is_r_cnt) == 1, f"scene[{i}] 不是恰好 1 个 counter 物体"
        assert (which[i] == 0) == is_l_cnt, f"scene[{i}] which 与 counter 位置不一致"
        assert int(row[4]) == MO_SCALE and int(row[5]) == MO_ORIENT
    n_left = int((which == 0).sum())
    n_right = int((which == 1).sum())
    assert n_left == 100 and n_right == 100, f"左右计数不是各 100：{n_left}/{n_right}"
    for key, v in counter_side_counts.items():
        assert v["left"] == 5 and v["right"] == 5, f"counter {key} 左/右计数不是 5/5：{v}"

    # ---- label 4-tuple 与现有 split 的硬断言（审计 MF-2） ----
    label_overlap_by_split = {}
    if existing_label_sets:
        ours = set(scene_tuples)
        for split, labels_ref in existing_label_sets.items():
            ref = {tuple(int(x) for x in row[:4]) for row in np.asarray(labels_ref)}
            overlap = len(ours & ref)
            label_overlap_by_split[split] = overlap
            assert overlap == 0, f"[label 重叠失败] token-heldout 与 {split} 有 {overlap} 个相同 4-tuple 场景"

    # ---- 渲染（独立 rng 流；与现有数据一致的 _render_many） ----
    print(f"[render] n={n} res={res} render_seed={render_seed} ...", flush=True)
    imgs = _render_many(labels, res=res, seed=render_seed, tag="tokenheldout")
    assert imgs.shape == (n, res, res, 3) and imgs.dtype == np.uint8
    assert np.isfinite(imgs.astype(np.float32)).all(), "imgs 含 NaN/Inf"

    # ---- 每个 counter / canonical partner 的计数 ----
    counter_counts = {f"{h},{s}": 0 for h, s in cnt}
    partner_counts = {f"{h},{s}": 0 for h, s in can}
    for i, row in enumerate(labels):
        if int(which[i]) == 0:
            cp = (int(row[0]), int(row[1]))
            pp = (int(row[2]), int(row[3]))
        else:
            cp = (int(row[2]), int(row[3]))
            pp = (int(row[0]), int(row[1]))
        counter_counts[f"{cp[0]},{cp[1]}"] += 1
        partner_counts[f"{pp[0]},{pp[1]}"] += 1
    assert all(v == 10 for v in counter_counts.values()), \
        f"counter 配对计数不均匀：{sorted(set(counter_counts.values()))}"
    assert 8 <= min(partner_counts.values()) and max(partner_counts.values()) <= 12, \
        f"canonical partner 计数不在约 10 次范围（8–12）：{sorted(set(partner_counts.values()))}"

    return {
        "imgs": imgs, "labels": labels, "which": which,
        "canonical_pairs": can, "counter_pairs": cnt,
        "counter_counts": counter_counts, "partner_counts": partner_counts,
        "counter_pair_side_counts": counter_side_counts,
        "unique_scene_count": len(set(scene_tuples)),
        "label_scene_overlap_by_split": label_overlap_by_split,
        "label_scene_overlap": int(sum(label_overlap_by_split.values())),
        "left_counter": n_left, "right_counter": n_right,
        "render_seed": int(render_seed), "res": int(res), "n": int(n),
    }


def _sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _check_no_duplicate_images(imgs: np.ndarray, prep: str, prefix: str) -> dict:
    """与现有 mo2_128 train/val/test_seen/test_heldout 逐图哈希比对（零训练污染证据）。"""
    def hashes(arr):
        arr = np.ascontiguousarray(arr)
        return {hashlib.sha256(arr[i].tobytes()).hexdigest() for i in range(len(arr))}

    held = hashes(imgs)
    report = {}
    for split in ("train", "val", "test_seen", "test_heldout"):
        p = os.path.join(prep, f"{prefix}_{split}_imgs.npy")
        if not os.path.exists(p):
            report[split] = None
            continue
        ref = np.load(p)
        inter = held & hashes(ref)
        report[split] = {"n_ref": int(len(ref)), "exact_duplicate_hashes": int(len(inter))}
        assert len(inter) == 0, f"[零污染失败] token-heldout 与 {p} 有 {len(inter)} 张完全相同图"
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--render-seed", type=int, default=DEFAULT_RENDER_SEED)
    ap.add_argument("--shapes-per-hue", type=int, default=2)
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--prefix", type=str, default="mo2_128_tokenheldout")
    ap.add_argument("--manifest", type=str,
                    default=r"D:\Pi\runs\factorization\tokenheldout_manifest.json")
    args = ap.parse_args()

    # 现有四个 split 的 label（用于完整 4-tuple 重叠硬断言与 partner 过滤）
    base_prefix = args.prefix[:-len("_tokenheldout")] if args.prefix.endswith("_tokenheldout") else "mo2_128"
    existing_label_sets = {}
    for split in ("train", "val", "test_seen", "test_heldout"):
        p = os.path.join(args.prep, f"{base_prefix}_{split}_labels.npy")
        if os.path.exists(p):
            existing_label_sets[split] = np.load(p).astype(np.int64)
    print(f"[check] 载入现有 label split: {sorted(existing_label_sets)}")

    out = build_token_heldout(n=args.n, res=args.res, render_seed=args.render_seed,
                              shapes_per_hue=args.shapes_per_hue,
                              existing_label_sets=existing_label_sets)

    # ---- 打印统计 ----
    print("\n【token-heldout 200 场景统计】")
    print(f"  n = {out['n']}  res = {out['res']}  render_seed = {out['render_seed']}")
    print(f"  unique_scene_count = {out['unique_scene_count']} / {out['n']}")
    print(f"  canonical 配对 = {len(out['canonical_pairs'])}  counter 配对 = {len(out['counter_pairs'])}")
    print(f"  counter 在左 = {out['left_counter']}  counter 在右 = {out['right_counter']}")
    cc = list(out["counter_counts"].values())
    pc = list(out["partner_counts"].values())
    sc = out["counter_pair_side_counts"]
    print(f"  counter 配对计数: min={min(cc)} max={max(cc)} n_pairs={len(cc)}")
    print(f"  counter 配对左右计数: 全部 {set((v['left'], v['right']) for v in sc.values())}")
    print(f"  canonical partner 计数: min={min(pc)} max={max(pc)} n_pairs={len(pc)}")
    print(f"  label 4-tuple 与现有 split 交集: {out['label_scene_overlap_by_split']}")
    print("  断言: 恰好 200 唯一场景 OK；每个物体属于 counter 或 canonical OK；"
          "每场景恰好 1 counter OK；左右各 100 OK；label 交集 0 OK")

    # ---- 落盘 ----
    os.makedirs(args.prep, exist_ok=True)
    os.makedirs(os.path.dirname(args.manifest), exist_ok=True)
    paths = {}
    for key, arr, dtype in (
        ("imgs", out["imgs"], np.uint8),
        ("labels", out["labels"], np.int64),
        ("which", out["which"], np.int64),
    ):
        p = os.path.join(args.prep, f"{args.prefix}_{key}.npy")
        np.save(p, arr)
        paths[key] = p
        print(f"  saved {p}  shape={arr.shape}  dtype={arr.dtype}  "
              f"bytes={os.path.getsize(p)}")

    # ---- 零训练污染交叉检查 ----
    dup = _check_no_duplicate_images(out["imgs"], args.prep, base_prefix)
    print("\n【零训练污染检查】与现有 mo2_128 各 split 无完全相同图像：")
    for split, rep in dup.items():
        print(f"  {split}: {rep}")

    # ---- manifest ----
    files = {}
    for key, p in paths.items():
        arr = out[key]
        with open(p, "rb") as f:
            file_sha = hashlib.sha256(f.read()).hexdigest()
        files[key] = {
            "path": os.path.abspath(p),
            "shape": [int(x) for x in arr.shape],
            "dtype": str(arr.dtype),
            "bytes": int(os.path.getsize(p)),
            "sha256": _sha256_array(arr),
            "file_sha256": file_sha,
        }

    manifest = {
        "description": "P1 tokenizer heldout：200 个**唯一** counterfactual 场景（恰好一个物体为 counter 配对，"
                       "另一个为 canonical 配对；每个 counter 配对左右各 5 次）。仅用于 tokenizer heldout "
                       "roundtrip / shape-hue 分解评估，不参与任何训练。",
        "n": int(out["n"]),
        "unique_scene_count": int(out["unique_scene_count"]),
        "res": int(out["res"]),
        "render_seed": int(out["render_seed"]),
        "reserved_train_val_test_render_seeds": list(RESERVED_RENDER_SEEDS),
        "render_seed_disjoint_from_existing": bool(out["render_seed"] not in RESERVED_RENDER_SEEDS),
        "shapes_per_hue": int(args.shapes_per_hue),
        "prefix": args.prefix,
        "factor_names": list(MO_FACTOR_NAMES),
        "factor_sizes": [int(x) for x in MO_FACTOR_SIZES],
        "hue_names": list(HUE_NAMES),
        "shape_names": list(SHAPE_NAMES),
        "geometry": {"mo_scale": int(MO_SCALE), "mo_orient": int(MO_ORIENT),
                     "bg_grad_amp": float(MO_GRAD_AMP)},
        "canonical_pairs": [{"hue": int(h), "shape": int(s), "color": HUE_NAMES[h],
                             "shape_name": SHAPE_NAMES[s]} for h, s in out["canonical_pairs"]],
        "counter_pairs": [{"hue": int(h), "shape": int(s), "color": HUE_NAMES[h],
                           "shape_name": SHAPE_NAMES[s]} for h, s in out["counter_pairs"]],
        "n_canonical": len(out["canonical_pairs"]),
        "n_counter": len(out["counter_pairs"]),
        "which_definition": {"0": "left object is counter pair", "1": "right object is counter pair"},
        "left_right_counts": {"left_counter": int(out["left_counter"]),
                              "right_counter": int(out["right_counter"])},
        "counter_pair_counts": out["counter_counts"],
        "counter_pair_side_counts": out["counter_pair_side_counts"],
        "canonical_partner_pair_counts": out["partner_counts"],
        "counter_pair_count_min": int(min(cc)), "counter_pair_count_max": int(max(cc)),
        "canonical_partner_count_min": int(min(pc)), "canonical_partner_count_max": int(max(pc)),
        "label_scene_overlap": int(out["label_scene_overlap"]),
        "label_scene_overlap_by_split": out["label_scene_overlap_by_split"],
        "files": files,
        "zero_training_contamination": {
            "statement": "这 200 张图由独立 render_seed=20261121 渲染，只写入 "
                         "data/prepared/mo2_128_tokenheldout_*，从未被任何 tokenizer/AE/generator "
                         "训练脚本读取；与现有 mo2_128 train/val/test 的 render_seed 22345/22346/"
                         "22347/22348 不重叠，且 label 4-tuple 与四个现有 split 交集为 0。",
            "not_used_in_training": True,
            "render_seed_independent": True,
            "label_scene_overlap_by_split": out["label_scene_overlap_by_split"],
            "exact_image_duplicates_vs_existing_splits": dup,
        },
    }
    with open(args.manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\nmanifest -> {args.manifest}")
    print("\nALL TOKEN-HELDOUT CHECKS PASSED")


if __name__ == "__main__":
    main()
