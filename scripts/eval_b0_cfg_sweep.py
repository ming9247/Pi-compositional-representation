"""Stage 0 生成地板前置筛查：对单个 DiT ckpt 在多个 CFG 下采样并计算 R。

封装 scripts/sample_v3.py（需 ComfyUI python：diffusers 解码 + CLIP）与
scripts/_b0_quality_floor.py 完全相同的 R 公式：
    R = median(同 seed 跨 caption latent RMS) / median(同 caption 换 seed latent RMS)

用法（本机）：
  D:\\Pi\\.venv\\Scripts\\python.exe scripts\\eval_b0_cfg_sweep.py ^
    --ckpt dit=D:\\Pi\\runs\\genfloor\\dit_base_s0\\model_best.pt ^
    --caps_file D:\\Pi\\runs\\real\\qwen15k\\eval_caps_v2.json ^
    --seeds 0,1,2,3 --steps 40 --cfgs 1.0,1.5,2.5,3.0 ^
    --out D:\\Pi\\runs\\genfloor\\s0_cfg

判据（docs/53 Stage 0）：
  R>=0.30 且 same-caption seed RMS >= 0.90x CFG1.0 基线 且 盲看>=50%（人工，不由本脚本判）
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np


def _stats(values):
    if not values:
        return {"n": 0}
    a = np.asarray(values, dtype=np.float64)
    return {
        "n": int(a.size),
        "median": float(np.median(a)),
        "mean": float(a.mean()),
        "p10": float(np.percentile(a, 10)),
        "p90": float(np.percentile(a, 90)),
    }


def _pairwise_rms(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, np.float32) - np.asarray(b, np.float32)) ** 2)))


def arm_metrics(arm_dir):
    """与 _b0_quality_floor.arm_metrics 同公式。"""
    lat = np.load(os.path.join(arm_dir, "latents.npy")).astype(np.float32)
    meta = json.load(open(os.path.join(arm_dir, "meta.json"), encoding="utf-8"))
    if len(meta) != len(lat):
        raise SystemExit(f"{arm_dir}: meta {len(meta)} != latents {len(lat)}")
    caps = [m["caption"] for m in meta]
    seeds = [int(m["seed"]) for m in meta]
    grouped = {}
    for i, cap in enumerate(caps):
        grouped.setdefault(cap, []).append(i)
    same = []
    for idxs in grouped.values():
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                same.append(_pairwise_rms(lat[idxs[i]], lat[idxs[j]]))
    by_seed = {}
    for i, s in enumerate(seeds):
        by_seed.setdefault(s, []).append(i)
    cross = []
    for s, idxs in by_seed.items():
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                cross.append(_pairwise_rms(lat[idxs[i]], lat[idxs[j]]))
    same_s, cross_s = _stats(same), _stats(cross)
    ratio = float(cross_s["median"] / same_s["median"]) if same_s.get("median") else None
    return {"n_images": int(len(lat)), "n_captions": int(len(grouped)),
            "same_caption_seed_rms": same_s, "cross_caption_rms": cross_s, "R": ratio}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="arm=path")
    ap.add_argument("--caps_file", required=True)
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--cfgs", default="1.0,1.5,2.5,3.0")
    ap.add_argument("--limit_caps", type=int, default=0, help=">0 时只取前 K 条 caption（快速验证用）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpy", default=r"D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\python\python.exe")
    ap.add_argument("--sample_script", default="scripts/sample_v3.py")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(args.out, exist_ok=True)
    arm, _path = args.ckpt.split("=", 1)

    caps_file = args.caps_file
    if args.limit_caps > 0:
        caps = json.load(open(args.caps_file, encoding="utf-8"))[: args.limit_caps]
        caps_file = os.path.join(args.out, f"_caps_first{args.limit_caps}.json")
        json.dump(caps, open(caps_file, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    cfgs = [float(x) for x in args.cfgs.split(",") if x.strip()]
    results = {}
    for cfg in cfgs:
        outdir = os.path.join(args.out, f"cfg{cfg}")
        cmd = [args.cpy, "-u", os.path.join(root, args.sample_script),
               "--ckpt", args.ckpt, "--caps_file", caps_file,
               "--n", str(args.n), "--seeds", args.seeds, "--steps", str(args.steps),
               "--cfg", str(cfg), "--save_latents", "--out", outdir]
        print(f"\n===== CFG {cfg} -> {outdir} =====", flush=True)
        r = subprocess.run(cmd, cwd=root)
        if r.returncode != 0:
            raise SystemExit(f"sample_v3 failed (cfg={cfg}, rc={r.returncode})")
        d = arm_metrics(os.path.join(outdir, arm))
        d["cfg"] = cfg
        results[str(cfg)] = d
        _r = d["R"]
        print(f"[CFG {cfg}] R={('%.4f' % _r) if _r is not None else 'NA'} "
              f"sameRMS={d['same_caption_seed_rms'].get('median')} "
              f"crossRMS={d['cross_caption_rms'].get('median')}", flush=True)

    # seed 多样性守卫：相对 CFG1.0 基线
    base = results.get("1.0")
    base_same = base["same_caption_seed_rms"]["median"] if base else None
    out = {"ckpt": args.ckpt, "caps_file": args.caps_file, "limit_caps": args.limit_caps,
           "seeds": args.seeds, "steps": args.steps, "arms": results,
           "guard_ref_cfg1.0_same_rms": base_same}
    jp = os.path.join(args.out, "s0_cfg_r.json")
    json.dump(out, open(jp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    lines = ["# Stage 0 · 生成地板 CFG 扫描", "",
             "| CFG | R | same-caption seed RMS median | cross-caption RMS median | seed守卫(≥0.90) | 判定(R≥0.30 & 守卫) |",
             "|---|---:|---:|---:|---|---|"]
    def _f(x, nd=4):
        return f"{x:.{nd}f}" if isinstance(x, (int, float)) else "—"

    for cfg in cfgs:
        d = results[str(cfg)]
        guard = (d["same_caption_seed_rms"]["median"] / base_same) if base_same else None
        guard_ok = (guard is not None and guard >= 0.90)
        r_ok = d["R"] is not None and d["R"] >= 0.30
        verdict = "过门候选" if (r_ok and guard_ok) else "未过"
        lines.append(f"| {cfg} | {_f(d['R'])} | {_f(d['same_caption_seed_rms'].get('median'))} | "
                     f"{_f(d['cross_caption_rms'].get('median'))} | {_f(guard,3)} | {verdict} |")
    lines += ["", "- 过门还需盲看 ≥50% 可辨认（人工，见 docs/53）。", ""]
    open(jp.replace(".json", ".md"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n" + "\n".join(lines))
    print(f"\nsaved {jp}")


if __name__ == "__main__":
    main()
