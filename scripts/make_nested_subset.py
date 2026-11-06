"""① 干净数据量归因的前置：构造**嵌套**子集 800 ⊂ 3000，并做覆盖率 / 文本体检。

为什么必须嵌套
--------------
v0.5 的「朝向 0.133 → 0.93–1.00」里同时改了两件事：文本修复 + 数据量。
要把数据量单独拎出来，需要一个「800 张 + 同样修复后的文本」的对照。
如果那 800 张是从 h5 里**重新随机**抽的，那么它和 3000 张的差别就同时包含
「数量」和「内容」两件事，归因仍然不干净。所以这里从**同一个 3000 池子**里
抽出 800 张（真子集），两臂的唯一差别只剩"用了池子里多少张"。

命名约定
--------
产物写成 `img_800_7000.npy` / `lab_800_7000.npy`，即
``ShapesConfig(subset_size=800, seed=7000)``。这样 `prepare_subset()` 会直接
命中缓存文件（它只看文件是否存在），训练脚本用 `--n 800 --pool_seed 7000`
就能拿到这个嵌套池，**不用改任何数据管线**。

⚠️ seed=7000 不是"换个随机种子"，而是一个**登记过的池子代号**：
   7000 = 从 seed=0 的 3000 池里用 default_rng(7000) 抽 800 张。

用法::

    & $py scripts\\make_nested_subset.py            # 构造 + 体检
    & $py scripts\\make_nested_subset.py --check_only
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import (  # noqa: E402
    FACTOR_NAMES, FACTOR_SIZES, HUE_NAMES, ORIENT_NAMES, SHAPE_NAMES, SIZE_NAMES,
    SimpleVocab, build_default_vocab, factor_dict, render_text,
)

CACHE = r"D:\Pi\data\prepared"
PARENT_N, PARENT_SEED = 3000, 0
NEST_N, NEST_SEED = 800, 7000


def pool_path(n, seed):
    return (os.path.join(CACHE, f"img_{n}_{seed}.npy"),
            os.path.join(CACHE, f"lab_{n}_{seed}.npy"))


def build(check_only: bool = False):
    p_img, p_lab = pool_path(PARENT_N, PARENT_SEED)
    n_img, n_lab = pool_path(NEST_N, NEST_SEED)
    lab_parent = np.load(p_lab)
    if os.path.exists(n_img) and os.path.exists(n_lab):
        lab_nest = np.load(n_lab)
        print(f"[cached] {n_lab}  ({len(lab_nest)} rows)")
    else:
        if check_only:
            raise SystemExit(f"嵌套池不存在：{n_lab}（去掉 --check_only 来构造）")
        img_parent = np.load(p_img)
        rng = np.random.default_rng(NEST_SEED)
        idx = np.sort(rng.choice(len(lab_parent), size=NEST_N, replace=False))
        np.save(n_img, img_parent[idx])
        np.save(n_lab, lab_parent[idx])
        np.save(os.path.join(CACHE, f"nestidx_{NEST_N}_{NEST_SEED}.npy"), idx)
        print(f"[built] {n_img}  {n_lab}  idx range {idx.min()}..{idx.max()}")
        lab_nest = lab_parent[idx]
    return lab_parent, lab_nest


def coverage(lab, tag):
    """每个因子每个水平的出现次数（两臂对齐比较用）。"""
    out = {}
    for fi, name in enumerate(FACTOR_NAMES):
        cnts = np.bincount(lab[:, fi], minlength=FACTOR_SIZES[fi])
        out[name] = {
            "min": int(cnts.min()), "max": int(cnts.max()),
            "n_levels_seen": int((cnts > 0).sum()), "n_levels": int(FACTOR_SIZES[fi]),
            "counts": cnts.tolist(),
        }
    print(f"\n== 因子覆盖率 · {tag} (n={len(lab)}) ==")
    print("%-12s %6s %6s %12s" % ("factor", "min", "max", "levels_seen"))
    for name, d in out.items():
        print("%-12s %6d %6d %8d/%-3d" % (name, d["min"], d["max"],
                                          d["n_levels_seen"], d["n_levels"]))
    return out


def text_health(lab, tag, vocab):
    """文本体检：① 无 <unk>；② 全条件文本能唯一确定因子组合；
    ③ eval_factors 那种「只改一个词」的 prompt 在各因子上互不相同。"""
    unk = vocab.stoi["<unk>"]
    n_unk = 0
    texts = {}
    for i in range(len(lab)):
        t = render_text(factor_dict(lab[i]), 0.0, None)
        ids, _ = vocab.encode(t)
        if unk in ids:
            n_unk += 1
        texts.setdefault(t, []).append(i)
    # 只改一个词的扫描，在 6 个因子上是否真的产生不同 token 序列
    base = [0, 3, 6, 4, 0, 7]
    collapse = {}
    for fi, name in enumerate(FACTOR_NAMES):
        sigs = set()
        for lv in range(FACTOR_SIZES[fi]):
            cfg = list(base)
            cfg[fi] = lv
            ids, _ = vocab.encode(render_text(factor_dict(cfg), 0.0, None))
            sigs.add(tuple(i for i in ids if i != 0))
        collapse[name] = {"distinct": len(sigs), "levels": FACTOR_SIZES[fi],
                          "collapsed": len(sigs) < FACTOR_SIZES[fi]}
    print(f"\n== 文本体检 · {tag} ==")
    print(f"  含 <unk> 的文本：{n_unk}/{len(lab)}")
    print(f"  唯一文本数：{len(texts)}/{len(lab)}（碰撞 = 文本无法唯一指定因子组合）")
    for name, d in collapse.items():
        print(f"  单因子扫描 {name:<12s} distinct={d['distinct']:2d}/{d['levels']:2d}"
              f"  {'⚠️ COLLAPSED' if d['collapsed'] else 'ok'}")
    return {"n_unk": n_unk, "n_unique_texts": len(texts), "n": int(len(lab)),
            "single_factor_prompts": collapse}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check_only", action="store_true")
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\attribution\pool_manifest.json")
    args = ap.parse_args()

    lab_parent, lab_nest = build(args.check_only)
    # 嵌套性硬断言：800 池的每一行都必须在 3000 池里出现（按整行匹配）
    key_p = {tuple(int(x) for x in r) for r in lab_parent}
    n_out = sum(1 for r in lab_nest if tuple(int(x) for x in r) not in key_p)
    print(f"\n== 嵌套断言 == 不在父池中的行数 = {n_out}")
    assert n_out == 0, "嵌套失败：800 池有不在 3000 池里的行"

    vocab = build_default_vocab()
    manifest = {
        "parent": {"n": PARENT_N, "seed": PARENT_SEED, "file": f"lab_{PARENT_N}_{PARENT_SEED}.npy"},
        "nested": {"n": NEST_N, "seed": NEST_SEED, "file": f"lab_{NEST_N}_{NEST_SEED}.npy",
                   "draw_rng": f"default_rng({NEST_SEED}) ⊂ parent"},
        "nested_assertion": "all rows present in parent pool",
        "coverage": {"nested_800": coverage(lab_nest, f"nested {NEST_N} in {PARENT_N}"),
                     "parent_3000": coverage(lab_parent, f"parent {PARENT_N}")},
        "text_health": {"nested_800": text_health(lab_nest, f"nested {NEST_N}", vocab),
                        "parent_3000": text_health(lab_parent, f"parent {PARENT_N}", vocab)},
        "vocab": {"size": len(vocab), "has_rot0": "rot0" in vocab.itos,
                  "has_very_small": "very_small" in vocab.itos,
                  "shape_names": SHAPE_NAMES, "size_names": SIZE_NAMES,
                  "hue_names": HUE_NAMES, "orient_names": ORIENT_NAMES[:3] + ["..."]},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("\nmanifest ->", args.out)


if __name__ == "__main__":
    main()
