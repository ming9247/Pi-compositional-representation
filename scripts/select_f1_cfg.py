"""F1 CFG 选择（docs/51 §0.3 G 阶段，防泄漏规则）。

在 **test split 前 32 条 caption × seeds 0–3 × 40 步** 上，对 CFG ∈ {1.0,1.5,2.5}
分别生成两臂图像，用 **两臂共用的同一分数 mean CLIP-score** 选出对两臂相同的 CFG。
禁止在 val[256:768] 上重选。

用法（~/pi 下）：
  python3 scripts/select_f1_cfg.py --gen dir=LABEL ... --caps_json ... --clip_dir ... --out ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def parse_gen(specs):
    out = []
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"--gen 需要 label=DIR 格式: {spec!r}")
        label, d = spec.split("=", 1)
        out.append((label.strip(), d.strip()))
    return out


def load_entries(d):
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    return meta


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="append", required=True, help="label=DIR（每个 DIR 含 meta.json + png）")
    ap.add_argument("--caps_json", required=True, help="caption 全量列表（按 cap_idx 索引）")
    ap.add_argument("--clip_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    clip = CLIPModel.from_pretrained(args.clip_dir, local_files_only=True).to(dev).eval()
    proc = CLIPImageProcessor.from_pretrained(args.clip_dir, local_files_only=True)
    tok = CLIPTokenizer.from_pretrained(args.clip_dir, local_files_only=True)

    all_caps = json.load(open(args.caps_json, encoding="utf-8"))
    text_cache = {}

    def text_feat(cap):
        if cap not in text_cache:
            enc = tok([cap], padding="max_length", truncation=True, max_length=77, return_tensors="pt").to(dev)
            f = clip.get_text_features(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            text_cache[cap] = torch.nn.functional.normalize(f.float(), dim=-1)[0].cpu()
        return text_cache[cap]

    results = {}
    for label, d in args.gen:
        meta = load_entries(d)
        scores = []
        for i in range(0, len(meta), args.batch_size):
            chunk = meta[i:i + args.batch_size]
            imgs = [Image.open(os.path.join(d, m["file"])).convert("RGB") for m in chunk]
            px = proc(images=imgs, return_tensors="pt")["pixel_values"].to(dev)
            f = clip.get_image_features(pixel_values=px).float()
            f = torch.nn.functional.normalize(f, dim=-1).cpu()
            for j, m in enumerate(chunk):
                tf = text_feat(str(m["caption"]))
                scores.append(float(f[j] @ tf))
        arr = np.asarray(scores, dtype=np.float64)
        results[label] = {
            "n": int(arr.size),
            "mean_clip_score": float(arr.mean()),
            "std": float(arr.std(ddof=0)),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }
        print(f"[{label}] n={arr.size} mean CLIP-score={arr.mean():.6f}", flush=True)

    # 两臂共用的同一分数 = 各臂 mean CLIP-score 的平均（等权）
    shared = {label: (v["mean_clip_score"] + v["mean_clip_score"]) / 2 for label, v in results.items()}
    # 实际：所有臂的 mean 取平均
    shared = float(np.mean([v["mean_clip_score"] for v in results.values()]))
    best_dir = os.path.dirname(os.path.abspath(args.gen[0][1]))
    # 每个 CFG 目录一个 out（调用方按 CFG 分目录），本脚本只报告本目录的分数
    out = {
        "dir": best_dir,
        "per_arm": results,
        "shared_score": shared,
        "note": "shared_score = 各臂 mean CLIP-score 的等权平均；本脚本按 CFG 目录分别运行，最终由调用方在三个 CFG 结果中取最大者",
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"saved {args.out} shared_score={shared:.6f}")


if __name__ == "__main__":
    main()
