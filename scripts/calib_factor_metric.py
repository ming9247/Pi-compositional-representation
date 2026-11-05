"""只校准因子度量，不加载模型（纯 CPU 即可）。

做三件事：
1. **参考近邻判级的校准**：把真值图当"生成图"喂进 :func:`reference_nn_accuracy`，
   accuracy 必须 ≈1.0（否则距离度量/参考构造有 bug，该度量不可用）；
   另外做一次"nuisance 跨配置"测试（查询来自不同 scale/shape 的真值图），
   给出诚实一点的鲁棒性数字。
2. **数据侧可分性上限**：:func:`factor_separability` 的留一 base 准确率 +
   类间/类内距离比；并对 orientation / scale **按 shape 分开**再报一遍
   （cube/sphere 对尺寸几乎不可分，capsule 最强，必须分开）。
3. **颜色三因子的真实数据上限**：区域取色法的 floor/wall/object 准确率 +
   同色场景单独统计；并用旧的 ``build_palette + color_oracle`` 跑一遍作对照，
   量化"旧 oracle 本身"的准确率。

结果存 ``runs/eval/calib_factors.json``，并打印一张汇总表。

用法::

    & $py scripts\\calib_factor_metric.py
    & $py scripts\\calib_factor_metric.py --n-color 4000 --n-bases 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, r"D:\Pi")

from pi.data.shapes3d import (  # noqa: E402
    FACTOR_NAMES,
    FACTOR_SIZES,
    SHAPE_NAMES,
    decode_labels,
)
from pi.eval import metrics as M  # noqa: E402


def _jsonify(obj):
    """numpy → 原生 python，便于 json.dump。"""
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonify(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, float):
        return None if np.isnan(obj) else obj
    return obj


def read_segments(ds, n_segments: int, seg_len: int, seed: int):
    """读若干"分散的连续段"真实图（h5 连续读比随机单张快 ~40 倍）。

    段起点取 seg_len 的整数倍，保证每段内 (floor,wall,object,scale) 固定、
    shape×orientation 变化；段与段之间因子组合随机分散。
    """
    rng = np.random.default_rng(seed)
    k_max = 480000 // seg_len
    starts = np.sort(rng.choice(k_max, size=n_segments, replace=False) * seg_len)
    idx = np.unique(np.concatenate([np.arange(int(s), int(s) + seg_len) for s in starts]))
    imgs = np.asarray(ds[idx], dtype=np.uint8)
    return imgs, idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", type=str, default=M.DEFAULT_H5)
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\eval\calib_factors.json")
    ap.add_argument("--n-color", type=int, default=3600, help="颜色评估用真实图数量")
    ap.add_argument("--n-bases", type=int, default=6, help="可分性分析的 base 数量")
    ap.add_argument("--downsample", type=int, default=None, help="像素距离池化尺寸（默认不池化）")
    ap.add_argument("--region", type=str, default="full", help="full / object / active")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t_start = time.time()
    grid = M.RefGrid(args.h5)
    out: dict = {
        "meta": {
            "h5": args.h5,
            "n_bases": args.n_bases,
            "region": args.region,
            "downsample": args.downsample,
            "seed": args.seed,
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    }

    # =====================================================================
    # 1) 参考近邻判级：校准（真值图当生成图，必须 ≈1.0）
    # =====================================================================
    print("\n" + "=" * 78)
    print("[1] reference_nn_accuracy 校准：真值图当生成图（strict 必须 ≈1.0）")
    print("=" * 78)
    calib = {}
    base = (0, 3, 6, 4, 0, 7)
    for factor in FACTOR_NAMES:
        nf = FACTOR_SIZES[FACTOR_NAMES.index(factor)]
        refs = grid.refs(base, factor)
        levels = np.arange(nf)
        strict = M.reference_nn_accuracy(refs, base, factor, true_levels=levels,
                                         region=args.region, downsample=args.downsample)
        calib[factor] = {
            "n_levels": nf,
            "strict_accuracy": strict["accuracy"],
            "strict_confusion": strict["confusion"],
        }
        print("  %-12s strict_acc=%.3f (n=%d)" % (factor, strict["accuracy"], nf))
    out["calibration_strict"] = calib

    # nuisance 跨配置：查询来自不同 scale/shape 的真值图，参考仍用 base
    print("\n[1b] nuisance 跨配置测试（查询来自另一配置，参考仍是 base）")
    print("     目的：真实模型不一定完美复现其他因子；这个数字说明度量对 nuisance 的敏感度")
    nuisance_cfgs = {
        "orientation": [(0, 3, 6, 6, 2, 3), (5, 0, 9, 4, 3, 7)],
        "scale": [(0, 3, 6, 0, 1, 0), (5, 0, 9, 0, 3, 14)],
        "shape": [(0, 3, 6, 6, 0, 0), (5, 0, 9, 1, 0, 14)],
        "floor_hue": [(3, 3, 6, 4, 0, 7), (7, 3, 6, 4, 0, 7)],
        "wall_hue": [(0, 6, 6, 4, 0, 7), (0, 9, 6, 4, 0, 7)],
        "object_hue": [(0, 3, 1, 4, 0, 7), (0, 3, 9, 4, 0, 7)],
    }
    nuis = {}
    if args.region != "active":
        for factor, cfgs in nuisance_cfgs.items():
            nf = FACTOR_SIZES[FACTOR_NAMES.index(factor)]
            refs = grid.refs(base, factor)
            accs = []
            for qcfg in cfgs:
                q = grid.refs(qcfg, factor)
                r = M.reference_nn_accuracy(q, base, factor, true_levels=np.arange(nf),
                                            region=args.region, downsample=args.downsample,
                                            refs=refs)
                accs.append(r["accuracy"])
            nuis[factor] = {"per_query_base": [float(a) for a in accs],
                            "mean": float(np.mean(accs))}
            print("  %-12s nuisance_acc=%s  mean=%.3f" % (
                factor, np.round(accs, 3), float(np.mean(accs))))
        out["calibration_nuisance"] = nuis

    # =====================================================================
    # 2) 数据侧可分性上限（留一 base）+ 类间/类内距离比
    # =====================================================================
    print("\n" + "=" * 78)
    print("[2] factor_separability：留一 base 的诚实 ceiling + 类间/类内距离比")
    print("=" * 78)
    sep = {}
    for factor in FACTOR_NAMES:
        t0 = time.time()
        r = M.factor_separability(factor, h5_path=args.h5, n_bases=args.n_bases,
                                  seed=args.seed, region=args.region,
                                  downsample=args.downsample, grid=grid)
        sep[factor] = r
        print("  %-12s nn_self=%.3f  nn_loo=%.3f  between=%.2f  within=%.2f  ratio=%.3f  (%.1fs)" % (
            factor, r["nn_accuracy_self"], r["nn_accuracy_loo"],
            r["between"], r["within"], r["between_within_ratio"], time.time() - t0))
    out["separability"] = sep

    # =====================================================================
    # 2b) orientation / scale 按 shape 分开的 ceiling
    # =====================================================================
    print("\n" + "=" * 78)
    print("[2b] orientation / scale 分 shape 的 ceiling（关键：cube/sphere 对尺寸几乎不可分）")
    print("=" * 78)
    per_shape = {"orientation": {}, "scale": {}}
    color_triples = [(0, 3, 6), (2, 7, 1), (5, 0, 9), (9, 9, 9)]
    for factor, nf in (("orientation", 15), ("scale", 8)):
        for shape in range(4):
            bases = []
            for k, tri in enumerate(color_triples):
                for sc in ((0, 4) if factor == "orientation" else (4,)):
                    for o in ((7,) if factor == "orientation" else (0, 7)):
                        bases.append((tri[0], tri[1], tri[2], sc, shape, o))
            r = M.factor_separability(factor, h5_path=args.h5, bases=bases,
                                      region=args.region, downsample=args.downsample,
                                      seed=args.seed, grid=grid)
            per_shape[factor][SHAPE_NAMES[shape]] = {
                "nn_loo_accuracy": r["nn_accuracy_loo"],
                "nn_self_accuracy": r["nn_accuracy_self"],
                "between": r["between"],
                "within": r["within"],
                "between_within_ratio": r["between_within_ratio"],
                "n_bases": r["n_bases"],
            }
            print("  %-12s shape=%-9s nn_loo=%.3f  between=%.2f within=%.2f ratio=%.3f" % (
                factor, SHAPE_NAMES[shape], r["nn_accuracy_loo"], r["between"],
                r["within"], r["between_within_ratio"]))
    out["per_shape"] = per_shape

    # 2c) 尺寸可分的"物体/背景对比度"依赖：同色 vs 对比色
    print("\n[2c] scale 剖面峰值（0-255）：同色场景 (h,h,h) vs 对比色 (0,3,6)")
    print("     说明：物体和背景同色时，cube/sphere 的尺寸几乎看不出来")
    contrast = {}
    for shape in range(4):
        row = {}
        for tag, tri in (("same_color", (0, 0, 0)), ("distinct", (0, 3, 6))):
            base_c = (tri[0], tri[1], tri[2], 0, shape, 7)
            refs = grid.refs(base_c, "scale")            # (8,64,64,3)
            prof = np.array([np.abs(refs[i] - refs[0]).mean() * 255.0
                             for i in range(len(refs))])
            row[tag] = float(prof.max())
        contrast[SHAPE_NAMES[shape]] = row
        print("  shape=%-9s 同色峰值=%.2f   对比色峰值=%.2f" % (
            SHAPE_NAMES[shape], row["same_color"], row["distinct"]))
    out["scale_contrast_dependence"] = contrast

    # =====================================================================
    # 3) 颜色三因子：真实数据上限 + 同色场景 + 旧 oracle 对照
    # =====================================================================
    print("\n" + "=" * 78)
    print("[3] 颜色三因子：区域取色法 vs 旧 color_oracle（真实图上）")
    print("=" * 78)
    import h5py
    with h5py.File(args.h5, "r") as f:
        ds = f["images"]
        n_seg = max(4, int(np.ceil(args.n_color / 60)))
        imgs_u8, idx = read_segments(ds, n_seg, 60, args.seed)
        labels = decode_labels(f["labels"][idx])
    print("  颜色评估样本 = %d 张（分 %d 段读取）" % (len(imgs_u8), n_seg))
    imgs = imgs_u8.astype(np.float32) / 255.0

    t0 = time.time()
    pal = M.build_hue_palette(grid, base=(0, 3, 6))
    print("  调色板构建完成（%.1fs）" % (time.time() - t0))
    t0 = time.time()
    col_new = M.color_factor_accuracy(imgs, labels, palette=pal, grid=grid, legacy=False)
    print("  区域取色法（%.1fs）：" % (time.time() - t0))
    for role in ("floor_hue", "wall_hue", "object_hue"):
        print("    %-11s acc=%.3f" % (role, col_new["accuracy"][role]))
    sc = col_new["same_color"]
    print("    同色场景：n_all_equal=%d  n_floor_eq_wall=%d  n_floor_eq_obj=%d  n_wall_eq_obj=%d" % (
        sc["n_all_equal"], sc["n_floor_eq_wall"], sc["n_floor_eq_object"], sc["n_wall_eq_object"]))
    for k in ("all_equal", "floor_eq_wall", "floor_eq_object", "wall_eq_object"):
        print("      %-14s floor=%.3f wall=%.3f object=%.3f  (n=%d)" % (
            k, sc[k]["floor_hue"], sc[k]["wall_hue"], sc[k]["object_hue"], sc["n_" + k]))
    print("    object 取不到色回退比例 = %.3f" % col_new["object_fallback_rate"])

    # 旧 oracle 对照（在小一点的样本上跑，extract_colors 慢）
    n_legacy = min(300, len(imgs))
    t0 = time.time()
    col_legacy = M.color_factor_accuracy(imgs[:n_legacy], labels[:n_legacy],
                                         palette=pal, grid=grid, legacy=True)
    print("  旧 build_palette+color_oracle（n=%d, %.1fs）：floor=%.3f wall=%.3f object=%.3f" % (
        n_legacy, time.time() - t0,
        col_legacy["legacy"]["floor_hue"], col_legacy["legacy"]["wall_hue"],
        col_legacy["legacy"]["object_hue"]))
    print("    旧 palette 唯一值数：wall=%d object=%d（=1 说明提取成了常数，oracle 失效）" % (
        col_legacy["legacy"]["palette_unique_wall"],
        col_legacy["legacy"]["palette_unique_object"]))

    out["color"] = {
        "n_samples": int(len(imgs)),
        "region_method": col_new,
        "legacy_oracle": {
            "n_samples": n_legacy,
            **col_legacy["legacy"],
        },
    }

    # =====================================================================
    # 保存 + 汇总
    # =====================================================================
    grid.close()
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(_jsonify(out), f, ensure_ascii=False, indent=2)
    print("\n已保存 %s（总耗时 %.1fs）" % (args.out, time.time() - t_start))

    print("\n" + "=" * 78)
    print("【汇总】数据侧可分性上限（ceiling）")
    print("=" * 78)
    print("%-12s %8s %8s %9s %8s %8s" % ("factor", "strict", "loo_acc", "between", "within", "ratio"))
    for factor in FACTOR_NAMES:
        r = sep[factor]
        print("%-12s %8.3f %8.3f %9.2f %8.2f %8.3f" % (
            factor, r["nn_accuracy_self"], r["nn_accuracy_loo"],
            r["between"], r["within"], r["between_within_ratio"]))
    print("\n【汇总】orientation / scale 分 shape：")
    for factor in ("orientation", "scale"):
        print("  %s:" % factor)
        for shape in SHAPE_NAMES:
            d = per_shape[factor][shape]
            print("    %-9s nn_loo=%.3f  ratio=%.3f" % (
                shape, d["nn_loo_accuracy"], d["between_within_ratio"]))
    print("\n【汇总】颜色 oracle 上限：")
    print("  区域取色法 : floor=%.3f wall=%.3f object=%.3f" % (
        col_new["accuracy"]["floor_hue"], col_new["accuracy"]["wall_hue"],
        col_new["accuracy"]["object_hue"]))
    print("  旧 oracle  : floor=%.3f wall=%.3f object=%.3f  (n=%d)" % (
        col_legacy["legacy"]["floor_hue"], col_legacy["legacy"]["wall_hue"],
        col_legacy["legacy"]["object_hue"], n_legacy))


if __name__ == "__main__":
    main()
