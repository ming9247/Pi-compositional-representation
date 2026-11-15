"""C3 正式生成对照指标（docs/51 M8-M12）。

主判据：**CMMD** —— CLIP-L 图像特征上的 RBF-kernel **有偏（非负）MMD^2**，
        带宽 sigma 固定为参考集内 pairwise 欧氏距离的中位数。
附录：  **KID-CLIP** —— 同一 CLIP-L 特征上的 degree-3 多项式核 **有偏** MMD^2
         （数值不可与 Inception-KID 直接比较，仅作附录）。

统计：按 caption 分组的 paired bootstrap（同一组索引同时用于两臂；参考图固定
在对应 val 位置），另报 reference-resampled 敏感性。CMMD_G < 1e-8 时比值置
null 并输出绝对差兜底（可用 --cmmd_abs_delta 给出预注册 delta 以判定）。

用法（ComfyUI python，需 transformers/CLIP）::

    D:\\ComfyUI-aki-v1.4\\ComfyUI-aki-v1.4\\python\\python.exe scripts\\eval_f1_generator.py ^
        --gen setgen=runs\\f1_setgen\\gen\\setgen --gen dit=runs\\f1_setgen\\gen\\dit ^
        --images_npy runs\\c2_go_no_go\\images_256.npy ^
        --split_json runs\\real\\qwen15k\\split_v2.json ^
        --ref_offset 256 --ref_limit 512 ^
        --clip_dir D:\\Pi\\.cache\\clip-vit-large-patch14 ^
        --n_boot 1000 ^
        --out runs\\setgen_prep\\smoke\\eval_f1_smoke.json

注意：``pi/eval/metrics.py`` 是 3D Shapes 因子度量，**不参与**本脚本；本脚本
只使用 CLIP-L 图像特征。
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys
import time
from collections import OrderedDict, defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CLIP_LOCAL = r"D:\Pi\.cache\clip-vit-large-patch14"
CMMD_G_FLOOR = 1e-8


# ---------------------------------------------------------------------------
# CLI / IO helpers
# ---------------------------------------------------------------------------
def _resolve(path: str, base: str | None = None) -> str:
    if not path:
        return path
    base = base or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return path if os.path.isabs(path) else os.path.abspath(os.path.join(base, path))


def _parse_gen_specs(specs: list[str]) -> list[tuple[str, str]]:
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
    if len(arms) != 2:
        raise SystemExit(f"ERROR: 需要恰好两个 --gen 目录（当前 {len(arms)} 个）：setgen=... dit=...")
    return arms


def _open_rgb(path: str) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB").copy()


def _load_gen_entries(arm: str, gdir: str) -> list[dict]:
    mp = os.path.join(gdir, "meta.json")
    if not os.path.exists(mp):
        raise SystemExit(f"ERROR: arm={arm} 缺少 meta.json: {mp}")
    with open(mp, encoding="utf-8") as f:
        meta = json.load(f)
    if not isinstance(meta, list) or not meta:
        raise SystemExit(f"ERROR: arm={arm} meta.json 必须是非空 list")
    out = []
    for i, m in enumerate(meta):
        if not isinstance(m, dict) or "file" not in m or "caption" not in m:
            raise SystemExit(f"ERROR: arm={arm} meta[{i}] 缺少 file/caption")
        fp = os.path.join(gdir, m["file"])
        if not os.path.exists(fp):
            raise SystemExit(f"ERROR: arm={arm} 图片不存在: {fp}")
        out.append({
            "file": fp,
            "caption": str(m["caption"]),
            "seed": int(m.get("seed", 0)),
            "cap_idx": m.get("cap_idx"),
            "ref_pos": m.get("ref_pos"),
            "ref_idx": m.get("ref_idx"),
        })
    return out


def _load_reference(args) -> tuple[list[Image.Image], np.ndarray, list[str], list[int]]:
    with open(args.split_json, encoding="utf-8") as f:
        sp = json.load(f)
    val = list(sp.get("val", []))
    if not val:
        raise SystemExit(f"ERROR: split_json 无 val: {args.split_json}")
    if args.ref_offset < 0 or args.ref_limit <= 0:
        raise SystemExit("ERROR: --ref_offset 必须 >=0 且 --ref_limit >0")
    if args.ref_offset + args.ref_limit > len(val):
        raise SystemExit(
            f"ERROR: --ref_offset({args.ref_offset}) + --ref_limit({args.ref_limit}) "
            f"超过 val 长度 {len(val)}")
    ref_global = [int(x) for x in val[args.ref_offset:args.ref_offset + args.ref_limit]]

    caps_path = args.caps_json or os.path.join(os.path.dirname(args.split_json), "caps_v2.json")
    if not os.path.exists(caps_path):
        raise SystemExit(f"ERROR: --caps_json 不存在: {caps_path}（caption 映射需要 caps_v2.json）")
    with open(caps_path, encoding="utf-8") as f:
        all_caps = json.load(f)
    if len(all_caps) <= max(ref_global):
        raise SystemExit(f"ERROR: caps_json 长度 {len(all_caps)} <= 最大索引 {max(ref_global)}")
    ref_caps = [str(all_caps[i]) for i in ref_global]

    z = np.load(args.images_npy, mmap_mode="r")
    if z.ndim != 4 or z.shape[1:] != (256, 256, 3):
        raise SystemExit(f"ERROR: --images_npy 形状异常: {z.shape}（期望 (N,256,256,3) uint8）")
    if max(ref_global) >= z.shape[0]:
        raise SystemExit(f"ERROR: val 索引越界: max={max(ref_global)} >= N={z.shape[0]}")
    arr = np.asarray(z[ref_global])
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    imgs = [Image.fromarray(x) for x in arr]
    return imgs, np.asarray(ref_global, dtype=np.int64), ref_caps, list(range(args.ref_limit))


# ---------------------------------------------------------------------------
# CLIP features
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_images(clip, image_processor, images, dev, bs=32):
    outs = []
    for i in range(0, len(images), bs):
        batch = images[i:i + bs]
        inputs = image_processor(images=batch, return_tensors="pt")
        px = inputs["pixel_values"].to(dev)
        feats = clip.get_image_features(pixel_values=px)
        outs.append(feats.detach().float().cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def encode_texts(clip, tokenizer, captions, dev, bs=64):
    outs = []
    for i in range(0, len(captions), bs):
        enc = tokenizer(captions[i:i + bs], padding="max_length", truncation=True,
                        max_length=77, return_tensors="pt").to(dev)
        feats = clip.get_text_features(input_ids=enc["input_ids"],
                                       attention_mask=enc["attention_mask"])
        outs.append(feats.detach().float().cpu())
    return torch.cat(outs, dim=0)


# ---------------------------------------------------------------------------
# kernels / MMD
# ---------------------------------------------------------------------------
def _sqdist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * a).sum(1).unsqueeze(1) + (b * b).sum(1).unsqueeze(0) - 2.0 * (a @ b.t())


def rbf_kernel(a: torch.Tensor, b: torch.Tensor, sigma: float) -> torch.Tensor:
    return torch.exp(-_sqdist(a, b) / (2.0 * sigma * sigma))


def poly_kernel(a: torch.Tensor, b: torch.Tensor, degree: int = 3) -> torch.Tensor:
    d = a.shape[1]
    return (a @ b.t() / float(d) + 1.0) ** degree


def mmd2_from_kernels(K_gg: np.ndarray, K_rr: np.ndarray, K_gr: np.ndarray,
                      gi: np.ndarray, ri: np.ndarray) -> float:
    """有偏 MMD^2 = mean(k(x,x')) + mean(k(y,y')) - 2 mean(k(x,y))，按索引取子矩阵。"""
    gi = np.asarray(gi, dtype=np.int64)
    ri = np.asarray(ri, dtype=np.int64)
    if gi.size == 0 or ri.size == 0:
        return float("nan")
    kxx = K_gg[np.ix_(gi, gi)].mean(dtype=np.float64)
    kyy = K_rr[np.ix_(ri, ri)].mean(dtype=np.float64)
    kxy = K_gr[np.ix_(gi, ri)].mean(dtype=np.float64)
    v = float(kxx + kyy - 2.0 * kxy)
    return max(0.0, v)  # 有偏 MMD^2 理论非负；clamp 仅为消除浮点负零


def point_mmd(K_gg, K_rr, K_gr, ref_eval_idx):
    return mmd2_from_kernels(K_gg, K_rr, K_gr, np.arange(K_gg.shape[0]), ref_eval_idx)


# ---------------------------------------------------------------------------
# caption grouping
# ---------------------------------------------------------------------------
def _entry_ref_positions(entry: dict, ref_cap_map: dict[str, list[int]], ref_limit: int):
    """单条生成图像的参考图位置（ref slice 内 0..ref_limit-1）。"""
    if entry.get("ref_pos") is not None:
        p = int(entry["ref_pos"])
        return [p] if 0 <= p < ref_limit else []
    if entry.get("ref_idx") is not None:
        # ref_idx 允许是 ref slice 内位置或全局索引两种约定；只接受落在 ref slice 的全局索引用调用方转换
        p = int(entry["ref_idx"])
        return [p] if 0 <= p < ref_limit else []
    return list(ref_cap_map.get(entry["caption"], []))


def build_groups(entries_by_arm: dict[str, list[dict]], ref_caps: list[str],
                 ref_limit: int, allow_missing_groups: bool, allow_unmatched_ref: bool):
    """按 caption 分组构建 bootstrap 单元。

    优先用 meta.cap_idx 作为分组键 + 参考位置（要求 ``ref_caps[cap_idx] == caption``，
    这正是 ``sample_v3 --caps_file <val[256:768] caps>`` 的约定，可正确处理重复 caption）；
    否则回退到 caption 字符串匹配。返回 groups, warnings, 统计信息。
    """
    arm_names = list(entries_by_arm.keys())

    # 判断 cap_idx 是否可用作「分组键 = 参考图位置」
    use_cap_idx = True
    for a in arm_names:
        for e in entries_by_arm[a]:
            ci = e.get("cap_idx")
            if ci is None or not isinstance(ci, (int, np.integer)):
                use_cap_idx = False
                break
            if not (0 <= int(ci) < ref_limit) or ref_caps[int(ci)] != e["caption"]:
                use_cap_idx = False
                break
        if not use_cap_idx:
            break

    def _key(e):
        return ("cap_idx", int(e["cap_idx"])) if use_cap_idx else ("caption", e["caption"])

    caption_order = []
    seen = set()
    for e in entries_by_arm[arm_names[0]]:
        k = _key(e)
        if k not in seen:
            seen.add(k)
            caption_order.append(k)
    key_sets = {a: {_key(e) for e in entries_by_arm[a]} for a in arm_names}
    common = set.intersection(*key_sets.values())
    missing = {a: sorted(k[1] for k in key_sets[a] - common) for a in arm_names}
    warnings = []
    if any(missing.values()):
        if not allow_missing_groups:
            raise SystemExit(
                "ERROR: 两臂 caption 分组不一致（示例: " +
                "; ".join(f"{a} 独有 {v[:2]}" for a, v in missing.items() if v) +
                "）；如确需继续请加 --allow_missing_groups")
        warnings.append("两臂 caption 分组不一致，仅使用交集分组")
    caption_order = [k for k in caption_order if k in common]
    if not caption_order:
        raise SystemExit("ERROR: 两臂没有共同 caption 分组")

    ref_cap_map = defaultdict(list)
    for i, c in enumerate(ref_caps):
        ref_cap_map[c].append(i)

    idx_by_arm = {}
    for a in arm_names:
        m = defaultdict(list)
        for i, e in enumerate(entries_by_arm[a]):
            k = _key(e)
            if k in common:
                m[k].append(i)
        idx_by_arm[a] = m

    # 显示用 caption（每个 key 第一次出现的 caption）
    display_cap = {}
    for a in arm_names:
        for e in entries_by_arm[a]:
            display_cap.setdefault(_key(e), e["caption"])

    groups = []
    n_unmatched = 0
    for k in caption_order:
        cap = display_cap[k]
        if use_cap_idx:
            ref_pos = [int(k[1])]
        else:
            ref_pos = list(ref_cap_map.get(cap, []))
            if not ref_pos:
                for a in arm_names:
                    for i in idx_by_arm[a][k]:
                        ref_pos += _entry_ref_positions(entries_by_arm[a][i], ref_cap_map, ref_limit)
                ref_pos = sorted(set(ref_pos))
        if not ref_pos:
            n_unmatched += 1
            if not allow_unmatched_ref:
                raise SystemExit(
                    f"ERROR: caption 在参考集 val[{ref_limit}] 中找不到对应图，例如 {cap[:60]!r}；"
                    f"共 {sum(1 for kk in caption_order if not ref_cap_map.get(display_cap[kk]))} 组未匹配。"
                    f"正式 C3 应使用 val 区间 caption 生成；如需冒烟请加 --allow_unmatched_ref")
            ref_pos = []
        groups.append({
            "caption": cap,
            "key": k,
            "ref_idx": np.asarray(ref_pos, dtype=np.int64),
            "gen_idx": {a: np.asarray(idx_by_arm[a][k], dtype=np.int64) for a in arm_names},
        })
    return groups, warnings, {
        "n_groups": len(groups),
        "n_unmatched_ref_groups": n_unmatched,
        "grouping_key": "cap_idx" if use_cap_idx else "caption",
    }


# ---------------------------------------------------------------------------
# latent quality floor (C2 口径, 与 scripts/_b0_quality_floor.py 一致)
# ---------------------------------------------------------------------------
def _pairwise_rms(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, np.float32) - np.asarray(b, np.float32)) ** 2)))


def _pairwise_rms_values(x: np.ndarray) -> np.ndarray:
    """(n,d) -> 上三角 pairwise RMS 向量（向量化，避免 512x512 的 Python 双重循环）。"""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or len(x) < 2:
        return np.zeros(0, dtype=np.float64)
    d = x.shape[1]
    sq = np.einsum("ij,ij->i", x, x)
    dist2 = sq[:, None] + sq[None, :] - 2.0 * (x @ x.T)
    dist2 = np.maximum(dist2, 0.0).astype(np.float64)
    rms = np.sqrt(dist2 / float(d))
    iu = np.triu_indices(len(x), 1)
    return rms[iu]


def _stats(values):
    if not values:
        return {"n": 0}
    a = np.asarray(values, dtype=np.float64)
    return {"n": int(a.size), "min": float(a.min()), "p10": float(np.percentile(a, 10)),
            "median": float(np.median(a)), "mean": float(a.mean()),
            "p90": float(np.percentile(a, 90)), "max": float(a.max())}


def latent_quality_floor(gdir: str, entries: list[dict]):
    p = os.path.join(gdir, "latents.npy")
    if not os.path.exists(p):
        return None
    lat = np.load(p).astype(np.float32)
    if lat.ndim == 3:
        lat = lat.reshape(len(lat), -1)
    if lat.ndim != 2:
        return {"error": f"latents.npy 形状异常 {lat.shape}"}
    lm_path = os.path.join(gdir, "latents_meta.json")
    if os.path.exists(lm_path):
        with open(lm_path, encoding="utf-8") as f:
            lm = json.load(f)
        if isinstance(lm, list) and lm and isinstance(lm[0], dict) and "file" in lm[0]:
            fmap = {x["file"]: int(x["index"]) for x in lm if "file" in x and "index" in x}
            order = [fmap.get(os.path.basename(e["file"])) for e in entries]
            if any(x is None or x >= len(lat) for x in order):
                return {"error": "latents_meta.json 与 meta.json 文件对不上"}
            lat = lat[[int(x) for x in order]]
    elif len(lat) != len(entries):
        return {"error": f"latents {len(lat)} != meta {len(entries)} 且无 latents_meta.json"}

    caps = [e["caption"] for e in entries]
    seeds = [int(e["seed"]) for e in entries]
    grouped = defaultdict(list)
    for i, c in enumerate(caps):
        grouped[c].append(i)
    same = []
    for idxs in grouped.values():
        same.extend(_pairwise_rms_values(lat[idxs]).tolist())
    by_seed = defaultdict(list)
    for i, s in enumerate(seeds):
        by_seed[s].append(i)
    cross = []
    for s, idxs in by_seed.items():
        cross.extend(_pairwise_rms_values(lat[idxs]).tolist())
    same_stats, cross_stats = _stats(same), _stats(cross)
    ratio = (float(cross_stats["median"] / same_stats["median"])
             if same_stats.get("median") else None)
    return {
        "n_latents": int(len(lat)),
        "n_captions": len(grouped),
        "seeds": sorted(by_seed.keys()),
        "same_caption_seed_rms": same_stats,
        "cross_caption_rms": cross_stats,
        "R": ratio,
        "verdict": ("ERROR" if ratio is None else
                    "PASS" if ratio >= 0.50 else "GRAY" if ratio >= 0.30 else "FAIL"),
        "note": "复刻 scripts/_b0_quality_floor.py:32-75 的口径；本脚本仅作点估计，不做 bootstrap",
    }


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------
def _concat_group_indices(groups, sel, key):
    return np.concatenate([groups[g][key] for g in sel]) if len(sel) else np.zeros(0, np.int64)


def run_bootstrap(groups, arm_names, Kgg, Krr, Kgr, Kgg_kid, Krr_kid, Kgr_kid,
                  group_sum, group_cnt, group_div, n_ref_full, n_boot, seed, mode):
    """按 caption 分组重采样。

    mode="primary": 参考图固定在对应 val 位置（组内 ref_idx）。
    mode="reference_resampled": 每轮额外从整个参考集重采样同尺寸参考子集（敏感性）。
    返回 {arm: {cmmd, kid, clip, div}} 的 bootstrap 数组 dict。
    """
    rng = np.random.default_rng(seed)
    n_groups = len(groups)
    out = {a: {k: np.full(n_boot, np.nan) for k in ("cmmd", "kid", "clip", "div")}
           for a in arm_names}
    all_ref = np.arange(n_ref_full, dtype=np.int64)
    for b in range(n_boot):
        sel = rng.integers(0, n_groups, size=n_groups)
        if mode == "reference_resampled":
            rp = rng.integers(0, n_ref_full, size=n_ref_full)
        else:
            rp = None
        for a in arm_names:
            gi = np.concatenate([groups[g]["gen_idx"][a] for g in sel])
            if mode == "reference_resampled":
                ri = rp
            else:
                ri = np.concatenate([groups[g]["ref_idx"] if groups[g]["ref_idx"].size
                                     else all_ref for g in sel])
            out[a]["cmmd"][b] = mmd2_from_kernels(Kgg[a], Krr, Kgr[a], gi, ri)
            out[a]["kid"][b] = mmd2_from_kernels(Kgg_kid[a], Krr_kid, Kgr_kid[a], gi, ri)
            num = sum(float(group_sum[a][g]) for g in sel)
            den = sum(int(group_cnt[a][g]) for g in sel)
            out[a]["clip"][b] = num / max(den, 1)
            dv = [group_div[a][g] for g in sel if not math.isnan(group_div[a][g])]
            out[a]["div"][b] = float(np.mean(dv)) if dv else float("nan")
    return out


def _ci95(arr):
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def _ratio_stats(s_vals, g_vals, floor=CMMD_G_FLOOR):
    s = np.asarray(s_vals, dtype=np.float64)
    g = np.asarray(g_vals, dtype=np.float64)
    valid = np.isfinite(s) & np.isfinite(g) & (g > floor)
    ratios = s[valid] / g[valid]
    return {
        "n_valid": int(valid.sum()),
        "n_boot": int(s.size),
        "ratio_ci95": ([float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))]
                       if ratios.size else None),
        "abs_diff_ci95": _ci95(s - g),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="C3 正式指标：CMMD(有偏 RBF MMD^2，主) + KID-CLIP(有偏多项式 MMD^2，附录)"
                    " + CLIP-score + 多样性 + caption-grouped paired bootstrap + 比值 CI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--gen", action="append", required=True,
                    help="arm=DIR（恰好两个；第 1 个为 S 臂、第 2 个为 G 臂）")
    ap.add_argument("--images_npy", default=r"runs\c2_go_no_go\images_256.npy",
                    help="原图参考集 (N,256,256,3) uint8")
    ap.add_argument("--split_json", default=r"runs\real\qwen15k\split_v2.json")
    ap.add_argument("--caps_json", default="", help="全量 caption 列表（默认 split_json 同目录 caps_v2.json）")
    ap.add_argument("--ref_offset", type=int, default=256, help="参考集在 split['val'] 内的偏移")
    ap.add_argument("--ref_limit", type=int, default=512, help="参考集图像数")
    ap.add_argument("--clip_dir", default=CLIP_LOCAL, help="本地 CLIP-L 权重目录")
    ap.add_argument("--n_boot", type=int, default=1000, help="按 caption 分组 bootstrap 次数")
    ap.add_argument("--seed", type=int, default=20240101, help="bootstrap 随机种子")
    ap.add_argument("--cmmd_abs_delta", type=float, default=None,
                    help="CMMD_G<1e-8 时使用的预注册绝对非劣界 delta（不传则只报绝对差）")
    ap.add_argument("--allow_missing_groups", action="store_true", help="两臂 caption 集合不同时只用交集")
    ap.add_argument("--allow_unmatched_ref", action="store_true",
                    help="允许 caption 在参考集无对应图（回退到全参考池；仅冒烟用）")
    ap.add_argument("--batch_size", type=int, default=32, help="CLIP 前向 batch")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--out", required=True, help="输出 JSON")
    args = ap.parse_args()

    if args.n_boot <= 0:
        ap.error("--n_boot 必须 > 0")
    if args.batch_size <= 0:
        ap.error("--batch_size 必须 > 0")
    if not os.path.exists(args.images_npy):
        ap.error(f"--images_npy 不存在: {args.images_npy}")
    if not os.path.isdir(args.clip_dir):
        ap.error(f"--clip_dir 不存在: {args.clip_dir}")
    if args.cmmd_abs_delta is not None and args.cmmd_abs_delta < 0:
        ap.error("--cmmd_abs_delta 必须 >= 0")

    t0 = time.time()
    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        ap.error("--device cuda 但 torch.cuda.is_available()==False")

    arm_specs = _parse_gen_specs(args.gen)
    arm_names = [a for a, _ in arm_specs]

    print(f"[ref] loading images_npy[{args.ref_offset}:{args.ref_offset + args.ref_limit}] ...", flush=True)
    ref_images, ref_global, ref_caps, _ = _load_reference(args)
    print(f"[ref] {len(ref_images)} images, {len(set(ref_caps))} unique captions", flush=True)

    entries_by_arm = {}
    for arm, d in arm_specs:
        entries_by_arm[arm] = _load_gen_entries(arm, d)
        print(f"[{arm}] {len(entries_by_arm[arm])} images, "
              f"{len({e['caption'] for e in entries_by_arm[arm]})} captions, dir={d}", flush=True)

    groups, warnings, group_info = build_groups(
        entries_by_arm, ref_caps, args.ref_limit,
        args.allow_missing_groups, args.allow_unmatched_ref)
    n_groups = len(groups)
    print(f"[group] {n_groups} caption groups (key={group_info['grouping_key']}); "
          f"unmatched_ref={group_info['n_unmatched_ref_groups']}", flush=True)

    # 参考集评估子集：formal 512x1 -> 全部 512；部分 caption 时 -> 对应参考图
    if all(g["ref_idx"].size for g in groups):
        ref_eval_idx = np.unique(np.concatenate([g["ref_idx"] for g in groups]))
    else:
        ref_eval_idx = np.arange(len(ref_images), dtype=np.int64)
        warnings.append("存在未匹配参考的 caption，点估计使用整个参考池")
    print(f"[ref] eval subset {len(ref_eval_idx)} images", flush=True)

    # --- CLIP ---
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer
    print(f"[clip] loading {args.clip_dir} ...", flush=True)
    clip = CLIPModel.from_pretrained(args.clip_dir, local_files_only=True).to(dev).eval()
    image_processor = CLIPImageProcessor.from_pretrained(args.clip_dir, local_files_only=True)
    tokenizer = CLIPTokenizer.from_pretrained(args.clip_dir, local_files_only=True)

    ref_feat = F.normalize(encode_images(clip, image_processor, ref_images, dev, args.batch_size).to(dev), dim=-1)
    print(f"[clip] ref features {tuple(ref_feat.shape)}", flush=True)
    ref_eval_feat = ref_feat[torch.as_tensor(ref_eval_idx, device=dev)]
    sigma = float(torch.pdist(ref_eval_feat, p=2).median().clamp_min(1e-8))
    print(f"[cmmd] sigma = median pairwise distance of ref subset = {sigma:.6f}", flush=True)
    Krr = rbf_kernel(ref_feat, ref_feat, sigma).detach().cpu().numpy().astype(np.float32)
    Krr_kid = poly_kernel(ref_feat, ref_feat, 3).detach().cpu().numpy().astype(np.float32)

    # 文本特征（所有分组 caption）
    group_caps = [g["caption"] for g in groups]
    text_feat = F.normalize(encode_texts(clip, tokenizer, group_caps, dev).to(dev), dim=-1)
    text_by_cap = {c: text_feat[i] for i, c in enumerate(group_caps)}

    arms_out = OrderedDict()
    Kgg, Kgr, Kgg_kid, Kgr_kid = {}, {}, {}, {}
    group_sum, group_cnt, group_div = {}, {}, {}
    gen_feats = {}
    for arm, d in arm_specs:
        entries = entries_by_arm[arm]
        images = [_open_rgb(e["file"]) for e in entries]
        feat = F.normalize(encode_images(clip, image_processor, images, dev, args.batch_size).to(dev), dim=-1)
        gen_feats[arm] = feat
        Kgg[arm] = rbf_kernel(feat, feat, sigma).detach().cpu().numpy().astype(np.float32)
        Kgr[arm] = rbf_kernel(feat, ref_feat, sigma).detach().cpu().numpy().astype(np.float32)
        Kgg_kid[arm] = poly_kernel(feat, feat, 3).detach().cpu().numpy().astype(np.float32)
        Kgr_kid[arm] = poly_kernel(feat, ref_feat, 3).detach().cpu().numpy().astype(np.float32)
        print(f"[{arm}] features {tuple(feat.shape)}", flush=True)

        # CLIP-score / 多样性（多样性按 caption 分组单元计算，与 bootstrap 单元一致）
        clip_scores = np.array([float(feat[i] @ text_by_cap[entries[i]["caption"]])
                                for i in range(len(entries))], dtype=np.float64)
        bycap = defaultdict(list)
        for i, e in enumerate(entries):
            bycap[e["caption"]].append(i)
        div_group_vals = []
        for g in groups:
            ids = g["gen_idx"][arm]
            if len(ids) >= 2:
                v = feat[torch.as_tensor(ids, device=dev)]
                sim = v @ v.t()
                iu = torch.triu_indices(len(ids), len(ids), offset=1, device=dev)
                div_group_vals.append(float((1.0 - sim[iu[0], iu[1]]).mean()))
            else:
                div_group_vals.append(float("nan"))
        group_div[arm] = np.array(div_group_vals, dtype=np.float64)
        group_sum[arm] = np.array(
            [float(clip_scores[g["gen_idx"][arm]].sum()) for g in groups], dtype=np.float64)
        group_cnt[arm] = np.array(
            [int(len(g["gen_idx"][arm])) for g in groups], dtype=np.int64)

        # 全局多样性（所有生成图两两 1-cos，避免 512x1 时 same-caption 多样性不可定义）
        n = feat.shape[0]
        if n >= 2:
            sim = feat @ feat.t()
            iu = torch.triu_indices(n, n, offset=1, device=dev)
            div_global = float((1.0 - sim[iu[0], iu[1]]).mean())
        else:
            div_global = None

        cmmd = point_mmd(Kgg[arm], Krr, Kgr[arm], ref_eval_idx)
        kid = point_mmd(Kgg_kid[arm], Krr_kid, Kgr_kid[arm], ref_eval_idx)
        lat = latent_quality_floor(d, entries)
        div_arr = group_div[arm]
        div_valid = div_arr[np.isfinite(div_arr)]
        arms_out[arm] = {
            "dir": d,
            "n_images": int(len(entries)),
            "n_captions": len(bycap),
            "n_caption_groups": n_groups,
            "n_seeds": len({e["seed"] for e in entries}),
            "cmmd": cmmd,
            "cmmd_sigma": sigma,
            "kid_clip": kid,
            "clip_score": float(clip_scores.mean()),
            "clip_score_std": float(clip_scores.std(ddof=0)),
            "diversity_clip_same_caption": (float(div_valid.mean()) if div_valid.size else None),
            "diversity_clip_global": div_global,
            "latent_quality_floor": lat,
        }
        print(f"[{arm}] n={len(entries)} CMMD={cmmd:.6f} KID={kid:.6f} "
              f"CLIP={arms_out[arm]['clip_score']:.4f} div_global={div_global}", flush=True)

    # --- bootstrap primary ---
    print(f"[boot] primary caption-grouped paired bootstrap n={args.n_boot} ...", flush=True)
    boot = run_bootstrap(groups, arm_names, Kgg, Krr, Kgr, Kgg_kid, Krr_kid, Kgr_kid,
                         group_sum, group_cnt, group_div, len(ref_images),
                         args.n_boot, args.seed, mode="primary")
    print(f"[boot] reference-resampled sensitivity n={args.n_boot} ...", flush=True)
    boot_rr = run_bootstrap(groups, arm_names, Kgg, Krr, Kgr, Kgg_kid, Krr_kid, Kgr_kid,
                            group_sum, group_cnt, group_div, len(ref_images),
                            args.n_boot, args.seed + 1, mode="reference_resampled")

    for arm in arm_names:
        rec = arms_out[arm]
        rec["cmmd_ci95"] = _ci95(boot[arm]["cmmd"])
        rec["cmmd_ci95_reference_resampled"] = _ci95(boot_rr[arm]["cmmd"])
        rec["kid_clip_ci95"] = _ci95(boot[arm]["kid"])
        rec["kid_clip_ci95_reference_resampled"] = _ci95(boot_rr[arm]["kid"])
        rec["clip_score_ci95"] = _ci95(boot[arm]["clip"])
        rec["diversity_clip_same_caption_ci95"] = _ci95(boot[arm]["div"])

    s_arm, g_arm = arm_names[0], arm_names[1]
    cmmd_s = arms_out[s_arm]["cmmd"]
    cmmd_g = arms_out[g_arm]["cmmd"]
    kid_s = arms_out[s_arm]["kid_clip"]
    kid_g = arms_out[g_arm]["kid_clip"]

    cmmd_ratio = (cmmd_s / cmmd_g) if cmmd_g > CMMD_G_FLOOR else None
    cmmd_abs = cmmd_s - cmmd_g
    rstat = _ratio_stats(boot[s_arm]["cmmd"], boot[g_arm]["cmmd"])
    kid_ratio = (kid_s / kid_g) if kid_g > CMMD_G_FLOOR else None
    kstat = _ratio_stats(boot[s_arm]["kid"], boot[g_arm]["kid"])

    g1 = {
        "main_metric": "CMMD_biased_rbf_mmd2",
        "cmmd_s": cmmd_s,
        "cmmd_g": cmmd_g,
        "cmmd_ratio_s_over_g": cmmd_ratio,
        "cmmd_ratio_ci95": rstat["ratio_ci95"] if cmmd_ratio is not None else None,
        "cmmd_abs_diff_s_minus_g": cmmd_abs,
        "cmmd_abs_diff_ci95": rstat["abs_diff_ci95"],
        "cmmd_g_floor": CMMD_G_FLOOR,
        "cmmd_abs_delta": args.cmmd_abs_delta,
        "ratio_note": ("比值判据为平方量比 CMMD_S/CMMD_G；CI 为 caption-grouped paired bootstrap 95%"),
        "status": None,
    }
    if cmmd_ratio is None:
        if args.cmmd_abs_delta is None:
            g1["status"] = "REVIEW_ABS_DIFF_NO_DELTA"
        else:
            g1["status"] = "PASS_ABS_DIFF" if cmmd_abs <= args.cmmd_abs_delta else "FAIL_ABS_DIFF"
    else:
        g1["status"] = "PASS_RATIO" if (rstat["ratio_ci95"] and rstat["ratio_ci95"][1] <= 1.10) else "FAIL_RATIO"

    contrast = {
        "s_arm": s_arm,
        "g_arm": g_arm,
        "cmmd_s_over_g": {
            "ratio": cmmd_ratio,
            "ratio_ci95": rstat["ratio_ci95"] if cmmd_ratio is not None else None,
            "abs_diff": cmmd_abs,
            "abs_diff_ci95": rstat["abs_diff_ci95"],
            "n_boot_valid_ratio": rstat["n_valid"],
            "g1_status": g1["status"],
        },
        "kid_clip_s_over_g": {
            "ratio": kid_ratio,
            "ratio_ci95": kstat["ratio_ci95"] if kid_ratio is not None else None,
            "abs_diff": kid_s - kid_g,
            "abs_diff_ci95": kstat["abs_diff_ci95"],
            "n_boot_valid_ratio": kstat["n_valid"],
            "note": "附录指标，不作为 G1 门；数值不可与 Inception-KID 直接比较",
        },
    }

    # reference-resampled 敏感性中的比值
    rr_s, rr_g = boot_rr[s_arm]["cmmd"], boot_rr[g_arm]["cmmd"]
    rrstat = _ratio_stats(rr_s, rr_g)
    sensitivity = {
        "mode": "reference_resampled",
        "description": "每轮从整个参考池有放回重采样 512 张参考图（两臂共用同一组参考索引），生成图的 caption 分组不变",
        "cmmd_s_ci95": _ci95(rr_s),
        "cmmd_g_ci95": _ci95(rr_g),
        "cmmd_ratio_ci95": rrstat["ratio_ci95"],
        "kid_clip_ratio_ci95": _ratio_stats(boot_rr[s_arm]["kid"], boot_rr[g_arm]["kid"])["ratio_ci95"],
    }

    out = {
        "schema_version": "f1_eval_generator_v1",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "metric_definitions": {
            "cmmd": "CLIP-L image features (L2-normalized), biased RBF-kernel MMD^2, "
                    "sigma = median pairwise Euclidean distance within reference subset",
            "kid_clip": "CLIP-L image features, biased degree-3 polynomial-kernel MMD^2 (appendix only)",
            "clip_score": "cosine(CLIP image feature, CLIP text feature of its caption)",
            "diversity_clip_same_caption": "mean over caption groups of mean pairwise 1-cos (needs >=2 seeds)",
            "diversity_clip_global": "mean pairwise 1-cos over all generated images",
            "bootstrap": "caption-grouped paired bootstrap: same group resample indices for both arms; "
                         "reference fixed at corresponding val positions (primary)",
        },
        "inputs": {
            "arms": [{"arm": a, "dir": d} for a, d in arm_specs],
            "images_npy": os.path.abspath(args.images_npy),
            "split_json": os.path.abspath(args.split_json),
            "ref_offset": args.ref_offset,
            "ref_limit": args.ref_limit,
            "ref_global_index_first_last": [int(ref_global[0]), int(ref_global[-1])],
            "n_ref": len(ref_images),
            "n_ref_eval": int(len(ref_eval_idx)),
            "clip_dir": os.path.abspath(args.clip_dir),
        },
        "grouping": {
            "unit": "caption",
            "grouping_key": group_info["grouping_key"],
            "n_groups": n_groups,
            "n_unmatched_ref_groups": group_info["n_unmatched_ref_groups"],
            "warnings": warnings,
        },
        "reference": {
            "cmmd_sigma": sigma,
            "cmmd_sigma_definition": "median pairwise Euclidean distance on L2-normalized CLIP-L features of reference eval subset",
            "kid_poly_degree": 3,
        },
        "arms": arms_out,
        "contrast": contrast,
        "g1": g1,
        "bootstrap": {
            "n_boot": args.n_boot,
            "seed": args.seed,
            "unit": "caption",
            "paired": True,
            "reference_mode": "fixed_corresponding_val_position",
            "reference_resampled_seed": args.seed + 1,
        },
        "sensitivity_reference_resampled": sensitivity,
        "device": str(dev),
        "torch_version": torch.__version__,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n=== summary ===")
    print(f"ref n={len(ref_images)} eval={len(ref_eval_idx)} sigma={sigma:.6f}")
    for a in arm_names:
        r = arms_out[a]
        print(f"{a:>8}: n={r['n_images']} CMMD={r['cmmd']:.6f} KID={r['kid_clip']:.6f} "
              f"CLIP={r['clip_score']:.4f} div_global={r['diversity_clip_global']}")
    print(f"CMMD ratio S/G = {cmmd_ratio} CI={g1['cmmd_ratio_ci95']} status={g1['status']}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
