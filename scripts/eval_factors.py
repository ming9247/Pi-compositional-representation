"""因子可解码性的**模型评估入口**：对每个因子做"只改一个词"的定量扫描。

对每个因子 f：
  1. 用 ``scripts/sample.py`` 的 :func:`sample` 生成"只改 f、其余因子固定"的序列
     （每 level × 多个种子）；
  2. 用 :func:`pi.eval.metrics.reference_nn_accuracy` 判级（参考真值图近邻）；
  3. 用 :func:`pi.eval.metrics.profile_monotonicity` 算距离剖面单调性；
  4. 输出 JSON + 一张网格图（生成图 / 最近参考图 / 预测 level / 真值 level）。

用法::

    & $py scripts\\eval_factors.py --ckpt D:\\Pi\\runs\\gen_800\\gen.pt `
        --tokenizer D:\\Pi\\runs\\tokenizer_800\\tokenizer.pt `
        --outdir D:\\Pi\\runs\\eval\\gen_800 `
        --factors orientation scale shape floor_hue wall_hue object_hue

注意
----
* ``orientation`` / ``scale`` 默认**按 shape 分开各扫一遍**（``--no-per-shape`` 关闭），
  因为 cube/sphere 对尺寸、朝向的像素可分性远弱于 capsule，平均掉会误导。
* prompt 统一由 ``pi.data.shapes3d.render_text`` 构造（朝向用 ``orientation_phrase``
  的离散 token ``rot_i``），本脚本不硬编码任何文本格式。
* 脚本会检测"prompt 是否退化"：如果 ckpt 的旧词表没有 ``rot0..rot14``（v0.4 就是
  这种情况），15 个朝向会全部编码成 ``<unk>``，朝向根本没进文本——这时结果会
  明确标注 ``prompt_collapse``，不能当成"模型学不会朝向"的证据。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\Pi")

from pi.data.shapes3d import (  # noqa: E402
    ANGLE_DEG,
    FACTOR_NAMES,
    FACTOR_SIZES,
    HUE_NAMES,
    SHAPE_NAMES,
    SIZE_NAMES,
    factor_dict,
    render_text,
)
from pi.eval import metrics as M  # noqa: E402
from pi.utils.common import device, set_seed  # noqa: E402
from scripts.sample import decode, load_models, sample  # noqa: E402

try:  # 朝向短语：优先用 pi.data.shapes3d 的统一实现（Lead 会维护）
    from pi.data.shapes3d import orientation_phrase  # noqa: F401
except ImportError:  # pragma: no cover - 兜底，待 Lead 统一
    def orientation_phrase(i: int) -> str:
        """本地兜底（待 Lead 统一）：朝向 → 离散 token 短语。"""
        return f"facing rot{int(i)}"

# prompt 风格：'rot' = 新离散 token（facing rotN）；'legacy' = v0.3/v0.4 训练时的老写法
# （facing <小数> degrees，小数会被 SimpleVocab 变成 <unk>）。评估某个 ckpt 时必须用
# 它训练时的格式，否则测的是分布偏移而不是因子可控性。
_PROMPT_STYLE = "auto"


def resolve_prompt_style(style: str, vocab) -> str:
    """auto → 词表有 rot0 就用 rot，否则用 legacy（兼容 v0.4 旧 checkpoint）。"""
    if style != "auto":
        return style
    itos = getattr(vocab, "itos", [])
    return "rot" if "rot0" in itos else "legacy"


def _legacy_text(f: dict) -> str:
    """v0.3/v0.4 训练时的 prompt 格式（朝向是角度小数）。"""
    obj = [SIZE_NAMES[f["scale"]], HUE_NAMES[f["object_hue"]], SHAPE_NAMES[f["shape"]]]
    parts = ["a " + " ".join(obj)]
    parts.append(f"on a {HUE_NAMES[f['floor_hue']]} floor")
    parts.append(f"in front of a {HUE_NAMES[f['wall_hue']]} wall")
    parts.append(f"facing {ANGLE_DEG[f['orientation']]} degrees")
    return " ".join(parts)


def _jsonify(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonify(v) for v in obj.tolist()]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, float):
        return None if np.isnan(obj) else obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def build_prompt(cfg) -> str:
    """6 因子配置 → 完整文本（含所有因子）。按 _PROMPT_STYLE 选择朝向格式。"""
    f = factor_dict(cfg)
    if _PROMPT_STYLE == "legacy":
        return _legacy_text(f)
    return render_text(f, omit_prob=0.0, rng=None)


def prompt_signature(vocab, cfg) -> tuple:
    ids, _ = vocab.encode(build_prompt(cfg), max_len=64)
    nz = tuple(i for i in ids if i != 0)
    return nz


def gen_sweep(tok, model, vocab, mu_s, sd_s, dev, base_cfg, factor, levels,
              steps, cfg_scale, seeds):
    """生成"只改 factor"的序列。返回 imgs (S*N_f,64,64,3) float32（seed-major）"""
    import torch
    fi = M.factor_index(factor)
    per_seed = []
    with torch.no_grad():
        for s in seeds:
            prompts, cfgs = [], []
            for lv in levels:
                cfg = list(base_cfg)
                cfg[fi] = int(lv)
                cfgs.append(cfg)
                prompts.append(build_prompt(cfg))
            z = sample(model, vocab, prompts, mu_s, sd_s, dev, steps=steps,
                       cfg_scale=cfg_scale, seed=int(s))
            imgs = decode(tok, z, 64)                          # (n,3,64,64)
            arr = imgs.permute(0, 2, 3, 1).float().cpu().numpy()
            per_seed.append(arr)
    return np.concatenate(per_seed, axis=0)


def _pil_grid(rows, path, cell=96, label_h=14, pad=3):
    """把 [(label, [img(H,W,3) float])] 拼成一张竖直网格图。"""
    from PIL import Image, ImageDraw
    ncol = max(len(imgs) for _, imgs in rows) if rows else 1
    W = ncol * (cell + pad) - pad
    H = len(rows) * (cell + label_h + pad) - pad
    canvas = Image.new("RGB", (max(W, 10), max(H, 10)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for r, (label, imgs) in enumerate(rows):
        y = r * (cell + label_h + pad)
        draw.text((2, y), label, fill=(0, 0, 0))
        for c, im in enumerate(imgs):
            x = c * (cell + pad)
            arr = (np.clip(np.asarray(im, dtype=np.float32), 0, 1) * 255).astype(np.uint8)
            pil = Image.fromarray(arr).resize((cell, cell), Image.NEAREST)
            canvas.paste(pil, (x, y + label_h))
    canvas.save(path)


def make_grid(res_nn, refs, out_path, factor, shape_tag=None, n_seeds=1):
    """每个 level 一行：[生成图(各种子)] + [最近参考图]；标注预测/真值 level。"""
    nf = res_nn["n_levels"]
    preds = res_nn["preds"]
    gen = res_nn.get("_gen_imgs")
    rows = []
    for l in range(nf):
        row_imgs = []
        if gen is not None:
            for s in range(n_seeds):
                row_imgs.append(gen[s * nf + l])
        pred0 = preds[l] if l < len(preds) else -1
        row_imgs.append(refs[pred0] if 0 <= pred0 < len(refs) else np.zeros((64, 64, 3)))
        tag = f"{factor}" + (f"[{shape_tag}]" if shape_tag else "")
        label = f"{tag} true={l:02d} pred={pred0:02d} {'OK' if pred0 == l else 'X'}"
        rows.append((label, row_imgs))
    _pil_grid(rows, out_path)


def run_one_factor(tok, model, vocab, mu_s, sd_s, dev, grid, base_cfg, factor,
                   steps, cfg_scale, seeds, outdir, per_shape_tag=None,
                   palette=None):
    """对单个 (factor, base_cfg) 完成生成 + 两个度量 + 出图，返回结果 dict。"""
    fi = M.factor_index(factor)
    nf = FACTOR_SIZES[fi]
    levels = list(range(nf))

    # prompt 退化检测（朝向：旧词表没有 rotN）
    sigs = set()
    for lv in levels:
        cfg = list(base_cfg)
        cfg[fi] = int(lv)
        sigs.add(prompt_signature(vocab, cfg))
    distinct_prompts = len(sigs)

    imgs = gen_sweep(tok, model, vocab, mu_s, sd_s, dev, base_cfg, factor, levels,
                     steps, cfg_scale, seeds)
    true_levels = np.tile(np.arange(nf), len(seeds))

    res_nn = M.reference_nn_accuracy(imgs, base_cfg, factor, true_levels=true_levels,
                                     grid=grid)
    res_nn["_gen_imgs"] = imgs   # 临时，出图后删除

    profile = None
    if FACTOR_NAMES[fi] in ("scale", "orientation"):
        profile = M.profile_monotonicity(imgs, base_cfg, factor, grid=grid)
        profile["profile_meaningful"] = True
    else:
        profile = M.profile_monotonicity(imgs, base_cfg, factor, grid=grid)
        profile["profile_meaningful"] = False   # 名义因子无自然连续轴，只看 real_profile

    color_acc = None
    if FACTOR_NAMES[fi] in M.COLOR_FACTORS:
        cols = M.classify_colors(imgs, palette=palette, grid=grid,
                                 base=tuple(base_cfg[:3]))
        role = FACTOR_NAMES[fi]
        color_acc = {
            "region_method_accuracy": float((cols[role] == true_levels).mean()),
            "object_fallback_rate": float(cols["object_fallback"].mean())
            if role == "object_hue" else None,
        }

    refs = grid.refs(base_cfg, factor)
    tag = per_shape_tag
    fname = f"factor_{FACTOR_NAMES[fi]}" + (f"_shape{tag}" if tag else "") + ".png"
    make_grid(res_nn, refs, os.path.join(outdir, fname),
              FACTOR_NAMES[fi], shape_tag=tag, n_seeds=len(seeds))

    result = {
        "factor": FACTOR_NAMES[fi],
        "base_cfg": list(base_cfg),
        "levels": levels,
        "n_seeds": len(seeds),
        "steps": steps,
        "cfg": cfg_scale,
        "prompt_distinct": int(distinct_prompts),
        "prompt_collapse": bool(distinct_prompts < nf),
        "reference_nn": {k: v for k, v in res_nn.items() if not k.startswith("_")},
        "profile": profile,
        "color_region_method": color_acc,
        "grid": fname,
    }
    del res_nn["_gen_imgs"]
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=r"D:\Pi\runs\gen_800\gen.pt")
    ap.add_argument("--tokenizer", type=str, default=r"D:\Pi\runs\tokenizer_800\tokenizer.pt")
    ap.add_argument("--outdir", type=str, default=r"D:\Pi\runs\eval\gen_800")
    ap.add_argument("--factors", nargs="+",
                    default=["orientation", "scale", "shape", "floor_hue", "wall_hue", "object_hue"])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--base-config", type=str, default="0,3,6,4,0,7",
                    help="逗号分隔的 6 因子 base 配置 floor,wall,object,scale,shape,orientation")
    ap.add_argument("--no-per-shape", action="store_true",
                    help="关闭 orientation/scale 的分 shape 扫描")
    ap.add_argument("--h5", type=str, default=M.DEFAULT_H5)
    ap.add_argument("--seed", type=int, default=0, help="全局随机种子")
    ap.add_argument("--prompt-style", choices=["auto", "rot", "legacy"], default="auto",
                    help="朝向 prompt 格式：auto 按 ckpt 词表自动选 rot/legacy")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    base_cfg = [int(x) for x in args.base_config.split(",")]
    if len(base_cfg) != 6:
        raise SystemExit("--base-config 必须是 6 个整数")
    set_seed(args.seed)
    dev = device()
    print(f"device = {dev}")
    tok, model, vocab, mu_s, sd_s, dcfg = load_models(args.ckpt, args.tokenizer, dev)

    global _PROMPT_STYLE
    _PROMPT_STYLE = resolve_prompt_style(args.prompt_style, vocab)
    print(f"prompt_style = {_PROMPT_STYLE}  (vocab_size={len(vocab)}, rot0={'rot0' in vocab.itos})")

    grid = M.RefGrid(args.h5)
    # 颜色调色板只建一次
    palette = M.build_hue_palette(grid, base=tuple(base_cfg[:3]))

    factors = [f for f in args.factors if f in FACTOR_NAMES]
    unknown = [f for f in args.factors if f not in FACTOR_NAMES]
    if unknown:
        print("跳过未知因子:", unknown)

    results = []
    for factor in factors:
        name = FACTOR_NAMES[M.factor_index(factor)]
        fi = M.factor_index(factor)
        if name in ("scale", "orientation") and not args.no_per_shape:
            for shape in range(4):
                cfg = list(base_cfg)
                cfg[4] = shape
                print(f"\n=== {name} / shape={SHAPE_NAMES[shape]} ===")
                r = run_one_factor(tok, model, vocab, mu_s, sd_s, dev, grid, cfg,
                                   name, args.steps, args.cfg, args.seeds,
                                   args.outdir, per_shape_tag=SHAPE_NAMES[shape],
                                   palette=palette)
                r["shape"] = shape
                results.append(r)
                _print_result(r)
        else:
            print(f"\n=== {name} ===")
            r = run_one_factor(tok, model, vocab, mu_s, sd_s, dev, grid, base_cfg,
                               name, args.steps, args.cfg, args.seeds, args.outdir,
                               palette=palette)
            results.append(r)
            _print_result(r)

    payload = {
        "meta": {
            "ckpt": args.ckpt,
            "tokenizer": args.tokenizer,
            "base_cfg": base_cfg,
            "steps": args.steps,
            "cfg": args.cfg,
            "seeds": args.seeds,
            "factors": factors,
            "device": str(dev),
            "prompt_style": _PROMPT_STYLE,
        },
        "results": results,
    }
    out_json = os.path.join(args.outdir, "factors.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(_jsonify(payload), f, ensure_ascii=False, indent=2)
    grid.close()

    # 汇总
    print("\n" + "=" * 78)
    print("【汇总】参考近邻判级准确率（v0.4 定量基线）")
    print("=" * 78)
    print("%-22s %10s %10s %8s" % ("factor", "nn_acc", "prompt_dist", "collapse"))
    for r in results:
        tag = r["factor"] + (f"/{SHAPE_NAMES[r['shape']]}" if "shape" in r else "")
        print("%-22s %10.3f %10d %8s" % (
            tag, r["reference_nn"]["accuracy"], r["prompt_distinct"],
            "YES" if r["prompt_collapse"] else ""))
    print("\nJSON: %s" % out_json)


def _print_result(r):
    nn = r["reference_nn"]
    msg = "  nn_acc=%.3f  prompt_distinct=%d" % (nn["accuracy"], r["prompt_distinct"])
    if r["prompt_collapse"]:
        msg += "  [WARN prompt 退化：%d 个 level 只编码出 %d 种 token]" % (
            nn["n_levels"], r["prompt_distinct"])
    p = r["profile"]
    if p is not None:
        msg += "\n  profile: spearman_vs_real=%s  spearman_vs_ideal=%s  response=%.2f" % (
            _f(p["spearman_vs_real"]), _f(p["spearman_vs_ideal"]), p["response"])
    print(msg)


def _f(x):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else "%.3f" % x


if __name__ == "__main__":
    main()
