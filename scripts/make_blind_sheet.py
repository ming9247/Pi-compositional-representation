"""C2 盲看 sheet 生成器（docs/51 M7 / N7）。

从两个生成目录（各含 ``meta.json`` + png，标准为 32 caption x 4 seed = 128 图/臂）
固定抽取 ``16 caption x 4 seed = 64 图/臂``，去掉臂标签后按固定 seed 洗牌，
拼成一张无文字的盲看 sheet PNG，并输出：

- ``blind_sheet.png``  —— 给评审看的盲图（无任何标签）
- ``blind_key.csv``    —— image_id/arm/caption/seed/file，评审结束后揭盲用
- ``blind_scores.csv`` —— 评审模板：reviewer,image_id,recognizable_0_1,notes
- ``blind_manifest.json`` —— 选择参数、caption 列表、计数与 sheet 布局（审计用）

用法::

    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\make_blind_sheet.py ^
        --gen pi=runs\\_review47\\b0_gen\\pi --gen dit=runs\\_review47\\b0_gen\\dit ^
        --out runs\\setgen_prep\\smoke\\blind_sheet ^
        --n_captions 16 --seeds 0,1,2,3 --seed 20240101 --thumb 160
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys

from PIL import Image, ImageOps


def _parse_specs(specs):
    arms = []
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"ERROR: --gen 需要 arm=DIR 格式，收到 {spec!r}")
        arm, d = spec.split("=", 1)
        arm, d = arm.strip(), d.strip()
        if not arm or not d:
            raise SystemExit(f"ERROR: --gen 格式错误: {spec!r}")
        if any(a == arm for a, _ in arms):
            raise SystemExit(f"ERROR: --gen arm 重复: {arm!r}")
        if not os.path.isdir(d):
            raise SystemExit(f"ERROR: 生成目录不存在: {d}")
        arms.append((arm, os.path.abspath(d)))
    return arms


def _load_meta(gen_dir):
    p = os.path.join(gen_dir, "meta.json")
    if not os.path.exists(p):
        raise SystemExit(f"ERROR: 缺少 meta.json: {p}")
    with open(p, encoding="utf-8") as f:
        meta = json.load(f)
    if not isinstance(meta, list) or not meta:
        raise SystemExit(f"ERROR: meta.json 必须是非空 list: {p}")
    for i, m in enumerate(meta):
        if not isinstance(m, dict) or "file" not in m or "caption" not in m:
            raise SystemExit(f"ERROR: meta[{i}] 缺少 file/caption: {p}")
        if "seed" not in m:
            raise SystemExit(f"ERROR: meta[{i}] 缺少 seed: {p}")
        fp = os.path.join(gen_dir, m["file"])
        if not os.path.exists(fp):
            raise SystemExit(f"ERROR: meta 引用的图片不存在: {fp}")
    return meta


def _caption_order(meta):
    """返回 [(group_key, caption_display)] 顺序。

    若所有条目都有 cap_idx，则按 cap_idx 作为分组键（可正确处理重复 caption 文本）；
    否则按 caption 文本分组、首次出现顺序。
    """
    use_cap_idx = all("cap_idx" in m for m in meta)
    order, seen = [], set()
    items = sorted(meta, key=lambda m: int(m["cap_idx"])) if use_cap_idx else meta
    for m in items:
        key = ("cap_idx", int(m["cap_idx"])) if use_cap_idx else ("caption", str(m["caption"]))
        if key not in seen:
            seen.add(key)
            order.append((key, str(m["caption"])))
    return order


def _group_key(m):
    if "cap_idx" in m:
        return ("cap_idx", int(m["cap_idx"]))
    return ("caption", str(m["caption"]))


def _index_dir(meta, gen_dir, arm):
    by_key = {}
    for m in meta:
        key = (_group_key(m), int(m["seed"]))
        if key in by_key:
            raise SystemExit(
                f"ERROR: arm={arm} 存在重复的 (caption-group, seed)={key!r}，"
                f"文件 {by_key[key]['file']!r} 与 {m['file']!r}")
        by_key[key] = m
    return by_key


def _fit_image(path, size):
    with Image.open(path) as im:
        im = im.convert("RGB")
        return ImageOps.fit(im, (size, size), method=Image.Resampling.LANCZOS)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(
        description="从两个生成目录固定抽 16 caption x 4 seed=64 图/臂，去标签洗牌拼盲看 sheet",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--gen", action="append", required=True,
                    help="arm=DIR（恰好两个；DIR 含 meta.json 与 png）")
    ap.add_argument("--out", required=True, help="输出目录（blind_sheet.png / blind_key.csv / blind_scores.csv）")
    ap.add_argument("--n_captions", type=int, default=16, help="抽取的 caption 数")
    ap.add_argument("--seeds", default="0,1,2,3", help="逗号分隔的 seed 列表")
    ap.add_argument("--seed", type=int, default=20240101, help="洗牌随机种子")
    ap.add_argument("--thumb", type=int, default=160, help="每个格子边长（像素）")
    ap.add_argument("--cols", type=int, default=8, help="sheet 列数")
    args = ap.parse_args()

    arm_specs = _parse_specs(args.gen)
    if len(arm_specs) != 2:
        raise SystemExit(f"ERROR: 需要恰好两个 --gen 目录（当前 {len(arm_specs)} 个）")
    if args.n_captions <= 0:
        raise SystemExit("ERROR: --n_captions 必须 > 0")
    if args.thumb < 32 or args.thumb > 1024:
        raise SystemExit("ERROR: --thumb 需在 [32,1024] 内")
    if args.cols <= 0:
        raise SystemExit("ERROR: --cols 必须 > 0")
    seeds = []
    for tok in args.seeds.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            seeds.append(int(tok))
        except ValueError:
            raise SystemExit(f"ERROR: --seeds 含非整数 {tok!r}")
    if not seeds:
        raise SystemExit("ERROR: --seeds 不能为空")
    if len(set(seeds)) != len(seeds):
        raise SystemExit("ERROR: --seeds 含重复值")

    metas, indexes, caption_orders = {}, {}, {}
    for arm, d in arm_specs:
        metas[arm] = _load_meta(d)
        indexes[arm] = _index_dir(metas[arm], d, arm)
        caption_orders[arm] = _caption_order(metas[arm])
        print(f"[{arm}] {d}: {len(metas[arm])} images, {len(caption_orders[arm])} captions", flush=True)

    # 两臂 caption 分组必须同集合（一般顺序也一致；顺序以第一臂为准）
    cap_sets = [set(k for k, _ in v) for v in caption_orders.values()]
    if any(s != cap_sets[0] for s in cap_sets[1:]):
        only = {arm: sorted(map(str, cap_sets[0] ^ s))[:3] for arm, s in zip(caption_orders, cap_sets)}
        raise SystemExit(f"ERROR: 两臂 caption 分组不一致（示例差异: {only}）")
    primary_arm = arm_specs[0][0]
    all_groups = caption_orders[primary_arm]
    if len(all_groups) < args.n_captions:
        raise SystemExit(f"ERROR: 只有 {len(all_groups)} 个 caption 分组，不足 --n_captions={args.n_captions}")
    chosen_groups = all_groups[:args.n_captions]

    # 固定抽 16 caption x 4 seed = 64/臂，缺一张都报错
    items = []
    missing = []
    for arm, d in arm_specs:
        for key, cap in chosen_groups:
            for s in seeds:
                m = indexes[arm].get((key, s))
                if m is None:
                    missing.append((arm, key, s))
                else:
                    items.append({"arm": arm, "caption": cap, "seed": s,
                                  "path": os.path.join(d, m["file"]),
                                  "src_file": m["file"]})
    if missing:
        raise SystemExit(
            f"ERROR: 缺 {len(missing)} 张目标图（臂, caption前缀, seed）示例: {missing[:5]}")

    rng = random.Random(args.seed)
    rng.shuffle(items)
    for i, it in enumerate(items, 1):
        it["image_id"] = f"img_{i:03d}"

    # 拼 sheet：无任何文字/标签
    gap, margin = 6, 8
    cols = min(args.cols, len(items))
    rows = math.ceil(len(items) / cols)
    cell = args.thumb
    W = margin * 2 + cols * cell + (cols - 1) * gap
    H = margin * 2 + rows * cell + (rows - 1) * gap
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    for k, it in enumerate(items):
        r, c = divmod(k, cols)
        x = margin + c * (cell + gap)
        y = margin + r * (cell + gap)
        sheet.paste(_fit_image(it["path"], cell), (x, y))

    os.makedirs(args.out, exist_ok=True)
    sheet_path = os.path.join(args.out, "blind_sheet.png")
    sheet.save(sheet_path)

    key_path = os.path.join(args.out, "blind_key.csv")
    with open(key_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "arm", "caption", "seed", "file"])
        for it in items:
            w.writerow([it["image_id"], it["arm"], it["caption"], it["seed"], it["path"]])

    scores_path = os.path.join(args.out, "blind_scores.csv")
    with open(scores_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["reviewer", "image_id", "recognizable_0_1", "notes"])
        for it in items:
            w.writerow(["", it["image_id"], "", ""])

    instructions_path = os.path.join(args.out, "blind_instructions.md")
    with open(instructions_path, "w", encoding="utf-8") as f:
        f.write(
            "# 盲看评分说明\n\n"
            f"- 共 {len(items)} 张图（{len(chosen_groups)} caption x {len(seeds)} seed，两臂混合洗牌）。\n"
            "- 对每一行 `blind_scores.csv`：`recognizable_0_1` 填 1 表示“能辨认出 caption 描述的主体/场景”，0 表示不能。\n"
            "- 请勿查看 `blind_key.csv`（揭盲表），评分完成后再由统计方合并。\n"
            f"- sheet 布局：{cols} 列 x {rows} 行，每格 {cell}x{cell}，行优先。\n")

    manifest = {
        "schema_version": "c2_blind_sheet_v1",
        "arms": [{"arm": a, "dir": d, "n_meta": len(metas[a]),
                  "n_captions_total": len(caption_orders[a])} for a, d in arm_specs],
        "selection": {
            "n_captions": args.n_captions,
            "caption_rule": "按 meta cap_idx 顺序（缺失则首次出现顺序）取前 N 条",
            "captions": [cap for _, cap in chosen_groups],
            "seeds": seeds,
            "n_images_per_arm": args.n_captions * len(seeds),
            "n_images_total": len(items),
        },
        "shuffle": {"seed": args.seed},
        "sheet": {"path": sheet_path, "width": W, "height": H, "cols": cols, "rows": rows,
                  "cell": cell, "gap": gap, "margin": margin, "sha256": _sha256(sheet_path)},
        "outputs": {"blind_key": key_path, "blind_scores_template": scores_path},
    }
    with open(os.path.join(args.out, "blind_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"sheet: {sheet_path}  {W}x{H}  ({cols} cols x {rows} rows, {len(items)} images)")
    print(f"key: {key_path}\nscores template: {scores_path}")
    print("done make_blind_sheet")


if __name__ == "__main__":
    main()
