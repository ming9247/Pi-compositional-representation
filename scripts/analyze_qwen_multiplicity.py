"""0-GPU 先导：qwen 全量 multiplicity（同 caption 多图）画像。

回答 docs/86 §2.4 的第一个问题：
  1) qwen 160k 全量「每 caption 图数」分布，分 subset 统计；
  2) 是否存在天然的多图 caption（决定 M3/M6 是否需自行构造）；
  3) 用已有 qwen30k latents 度量「同 caption 图之间的 latent 相似度」vs 随机图对，
     作为「多图带来多少新信息 / 是否只是近似重复」的机制读数；
  4) 复核 qwen30k train 的 1.01 图/cap 口径。

不训练、不生成、仅读元数据 + 已缓存 latents。
输出：runs/paper/qwen_multiplicity_profile.json
"""
from __future__ import annotations

import collections
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CAPS = ROOT / "data" / "qwen_image" / "meta" / "image_captions.jsonl"
QWEN30K = ROOT / "runs" / "real" / "qwen30k"
QWEN15K = ROOT / "runs" / "real" / "qwen15k"
OUT = ROOT / "runs" / "paper" / "qwen_multiplicity_profile.json"


def group_size_hist(counts: collections.Counter) -> dict:
    """caption 图数 -> 该尺寸的 caption 组数；并给出 '图落在多图 caption 的比例'。"""
    hist = collections.Counter(counts.values())
    n_groups = len(counts)
    n_images = sum(counts.values())
    multi_groups = sum(1 for v in counts.values() if v >= 2)
    multi_images = sum(v for v in counts.values() if v >= 2)
    ge = {k: sum(1 for v in counts.values() if v >= k) for k in (2, 3, 4, 5, 6, 8, 10, 20)}
    # 组大小的分位/长尾
    sizes = sorted(counts.values(), reverse=True)
    return {
        "n_images": int(n_images),
        "n_unique_captions": int(n_groups),
        "images_per_caption": round(n_images / max(1, n_groups), 4),
        "unique_ratio": round(n_groups / max(1, n_images), 4),
        "hist_size_to_ngroups": {str(k): int(v) for k, v in sorted(hist.items())},
        "max_group": int(sizes[0]) if sizes else 0,
        "n_multi_image_groups": int(multi_groups),
        "n_images_in_multi_groups": int(multi_images),
        "frac_images_in_multi_groups": round(multi_images / max(1, n_images), 4),
        "n_groups_with_at_least": {str(k): int(v) for k, v in ge.items()},
        "top_sizes": sizes[:12],
    }


def scan_full_jsonl(path: Path):
    """流式扫描全量 jsonl：按 subset 与全量统计 english_short_description 的重复。"""
    per_subset = collections.defaultdict(collections.Counter)  # subset -> Counter(caption->n)
    total = collections.Counter()
    n_lines = 0
    n_missing = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_lines += 1
            try:
                d = json.loads(line)
            except Exception:
                n_missing += 1
                continue
            ip = d.get("image_path", "") or ""
            subset = ip.split("/")[0] if "/" in ip else "(root)"
            cap = (d.get("english_short_description") or "").strip()
            if not cap:
                n_missing += 1
                continue
            per_subset[subset][cap] += 1
            total[cap] += 1
            if n_lines % 20000 == 0:
                print(f"  [scan] {n_lines} lines, uniq(all)={len(total)}", flush=True)
    return per_subset, total, n_lines, n_missing


def same_caption_latent_similarity(latents_path: Path, caps: list[str], idx: list[int],
                                   seed: int = 0, max_groups: int = 4000) -> dict:
    """在给定索引集合内，找同 caption>=2 的组，计算组内 pairwise 余弦/RMS，
    与随机图对基线对比。返回统计量（余弦越接近随机基线=越多样；越接近1=越重复）。"""
    L = np.load(latents_path, mmap_mode="r")
    groups = collections.defaultdict(list)
    for i in idx:
        groups[caps[i]].append(i)
    multi = [(c, v) for c, v in groups.items() if len(v) >= 2]
    print(f"  [sim] idx={len(idx)} groups={len(groups)} multi(groups>=2)={len(multi)}", flush=True)
    if not multi:
        return {"n_multi_groups": 0, "note": "no multi-image captions in this index set"}

    def flat(i):
        return np.asarray(L[i], dtype=np.float32).reshape(-1)

    def cos(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    def rms(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    multi_cos, multi_rms = [], []
    for c, v in multi[:max_groups]:
        for a in range(len(v)):
            fa = flat(v[a])
            for b in range(a + 1, len(v)):
                fb = flat(v[b])
                multi_cos.append(cos(fa, fb))
                multi_rms.append(rms(fa, fb))

    rng = random.Random(seed)
    rand_cos, rand_rms = [], []
    m = min(5000, len(idx) * 4)
    for _ in range(m):
        i, j = rng.sample(idx, 2)
        fa, fb = flat(i), flat(j)
        rand_cos.append(cos(fa, fb))
        rand_rms.append(rms(fa, fb))

    def summ(x):
        x = np.asarray(x)
        return {"mean": round(float(x.mean()), 4), "median": round(float(np.median(x)), 4),
                "p10": round(float(np.percentile(x, 10)), 4), "p90": round(float(np.percentile(x, 90)), 4),
                "n": int(x.size)}

    return {
        "n_multi_groups": len(multi),
        "n_multi_groups_used": min(len(multi), max_groups),
        "same_caption_pair_cos": summ(multi_cos),
        "random_pair_cos": summ(rand_cos),
        "same_caption_pair_rms": summ(multi_rms),
        "random_pair_rms": summ(rand_rms),
        "cos_gap_same_minus_random": round(float(np.mean(multi_cos) - np.mean(rand_cos)), 4),
    }


def main():
    print(f"[input] {CAPS} ({CAPS.stat().st_size/1e6:.0f} MB)", flush=True)
    per_subset, total, n_lines, n_missing = scan_full_jsonl(CAPS)

    result = {
        "source": "DiffSynth-Studio/Qwen-Image-Self-Generated-Dataset",
        "caption_field": "english_short_description",
        "n_records_scanned": n_lines,
        "n_missing_caption": n_missing,
        "full": group_size_hist(total),
        "per_subset": {},
        "qwen30k_train_check": {},
        "latent_similarity_qwen30k": {},
    }
    # 只保留有意义的 subset（>=50 图）
    for subset, counter in sorted(per_subset.items(), key=lambda kv: -sum(kv[1].values())):
        if sum(counter.values()) < 50:
            continue
        result["per_subset"][subset] = group_size_hist(counter)

    print("\n[full]", json.dumps(result["full"], ensure_ascii=False, indent=1), flush=True)
    for s, h in result["per_subset"].items():
        print(f"  [{s}] imgs={h['n_images']} uniq={h['n_unique_captions']} "
              f"img/cap={h['images_per_caption']} max={h['max_group']} "
              f"multi%={h['frac_images_in_multi_groups']}", flush=True)

    # ---- 复核训练集 1.01 口径（本地有 qwen15k；qwen30k 仅在云端）----
    ddir = QWEN30K if (QWEN30K / "caps_v2.json").exists() else QWEN15K
    dname = ddir.name
    if (ddir / "caps_v2.json").exists() and (ddir / "split_v2.json").exists():
        print(f"[check] using dataset dir: {dname}", flush=True)
        caps = json.load(open(ddir / "caps_v2.json", encoding="utf-8"))
        split = json.load(open(ddir / "split_v2.json", encoding="utf-8"))
        tr = split["train"]
        tr_caps = collections.Counter(caps[i] for i in tr)
        result["qwen30k_train_check"] = {
            "dataset_dir": dname,
            "n_train_images": len(tr),
            "n_unique_train_captions": len(tr_caps),
            "images_per_caption": round(len(tr) / max(1, len(tr_caps)), 4),
            "n_multi_groups": sum(1 for v in tr_caps.values() if v >= 2),
            "frac_images_in_multi": round(sum(v for v in tr_caps.values() if v >= 2) / max(1, len(tr)), 4),
            "hist": {str(k): int(v) for k, v in sorted(collections.Counter(tr_caps.values()).items())},
        }
        print("\n[qwen30k train]", json.dumps(result["qwen30k_train_check"], ensure_ascii=False), flush=True)

        # ---- 同 caption latent 相似度（用已有 latents，仅在 train 内）----
        try:
            result["latent_similarity_qwen30k"] = same_caption_latent_similarity(
                ddir / "latents.npy", caps, tr)
            print("[latent sim]", json.dumps(result["latent_similarity_qwen30k"], ensure_ascii=False, indent=1), flush=True)
        except Exception as e:
            result["latent_similarity_qwen30k"] = {"error": f"{type(e).__name__}: {e}"}
            print("[latent sim] ERROR", e, flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n[done] -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
