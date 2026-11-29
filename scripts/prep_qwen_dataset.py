"""从 Qwen-Image 官方自生成数据集构建可直接训练的 qwen15k 数据目录。

数据源：DiffSynth-Studio/Qwen-Image-Self-Generated-Dataset（Apache-2.0）
  - 160k 张 1024×1024，由 Qwen-Image 生成；本脚本只取 diffusion_db 子集的前 N 张。
  - caption 用 Qwen2.5-VL-72B 标注，本脚本取 english_short_description（均值约 13 词）。

产物（--out）：
  latents.npy       (N,4,32,32) float16，SD1.5 VAE 编码
  caps_v2.json      N 条英文短 caption，顺序与 latents 一致
  caps_full.json    N 条完整中英标注（便于以后换 caption）
  text_emb.npz      emb/pooled/mask + null_*（CLIP ViT-L/14）
  manifest.json     路径、尺寸、latent 均值方差、来源与 license
  split_v2.json     8:1:1 train/val/test（seed 0）
  dedup_report.json 去重/过滤/覆盖统计
  eval_caps_v2.json 32 条 val caption（生成评测固定提示词）
  sample_grid.png   16 张样例（如可解码）
  _recon.png        8 组原图 vs VAE 重建

必须用 ComfyUI 的 python（diffusers + transformers 都装好）：
  D:\\ComfyUI-aki-v1.4\\ComfyUI-aki-v1.4\\python\\python.exe scripts\\prep_qwen_dataset.py --n 15000
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import os
import random
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CLIP_LOCAL = os.environ.get("PI_CLIP_LOCAL", r"D:\Pi\.cache\clip-vit-large-patch14")
DEFAULT_TAR = ROOT / "data" / "qwen_image" / "tars" / "diffusion_db.tar.part_aa"
DEFAULT_CAPS = ROOT / "data" / "qwen_image" / "meta" / "image_captions.jsonl"
DEFAULT_IMAGES = ROOT / "data" / "qwen_image" / "images"
DEFAULT_OUT = ROOT / "runs" / "real" / "qwen15k"


def md5_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def write_json(path: Path, obj, indent=None):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


def extract_images(tar_path: Path, images_dir: Path, n_target: int, max_scan: int,
                   force: bool = False, skip_n: int = 0) -> dict:
    """按 tar 顺序抽取前 n_target 张有效图，边抽边做内容 MD5 精确去重。
    skip_n>0 时先跳过前 skip_n 个图片成员（用于从大 tar 的后续段取另一批图）。"""
    out_dir = images_dir / "diffusion_db"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = images_dir / "extract_report.json"
    if report_path.exists() and not force:
        old = json.loads(report_path.read_text(encoding="utf-8"))
        if old.get("n_final", 0) >= n_target and len(list(out_dir.glob("*.png"))) >= n_target:
            print(f"[extract] skip, already {old['n_final']} images", flush=True)
            return old

    t0 = time.time()
    seen: dict[str, str] = {}
    records: list[dict] = []
    n_scan = n_dup = n_bad = n_small = 0
    n_skip = skip_n
    with tarfile.open(tar_path, mode="r|") as tf:
        try:
            for m in tf:
                if not m.isfile() or not m.name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                    continue
                if n_skip > 0:
                    n_skip -= 1
                    continue
                n_scan += 1
                f = tf.extractfile(m)
                if f is None:
                    continue
                data = f.read()
                h = md5_bytes(data)
                if h in seen:
                    n_dup += 1
                    continue
                try:
                    im = Image.open(io.BytesIO(data))
                    w, hgt = im.size
                except Exception:
                    n_bad += 1
                    continue
                if min(w, hgt) < 512:
                    n_small += 1
                    continue
                name = os.path.basename(m.name)
                dst = out_dir / name
                if dst.exists():
                    # 同名但内容不同：加哈希前缀避免覆盖
                    dst = out_dir / f"{h[:10]}_{name}"
                dst.write_bytes(data)
                seen[h] = str(dst)
                records.append({"name": name, "path": str(dst), "md5": h,
                                "width": int(w), "height": int(hgt), "bytes": len(data)})
                if len(records) >= n_target:
                    break
                if n_scan % 500 == 0:
                    print(f"  [extract] scanned={n_scan} kept={len(records)} "
                          f"dup={n_dup} bad={n_bad} small={n_small} "
                          f"({time.time()-t0:.0f}s)", flush=True)
        except Exception as e:  # tar 分片末尾会 ReadError，已读到的成员有效
            print(f"[extract] tar stop: {type(e).__name__}: {e}", flush=True)

    report = {
        "tar": str(tar_path), "n_scan": n_scan, "n_kept": len(records),
        "n_exact_dup": n_dup, "n_bad": n_bad, "n_too_small": n_small,
        "n_final": len(records), "elapsed_sec": round(time.time() - t0, 1),
        "records": records,
    }
    write_json(report_path, report, indent=2)
    print(f"[extract] done kept={len(records)} scan={n_scan} dup={n_dup} bad={n_bad} "
          f"small={n_small} ({time.time()-t0:.0f}s)", flush=True)
    return report


def load_captions(caps_path: Path, wanted: set[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with open(caps_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            ip = d.get("image_path", "")
            if ip in wanted:
                out[ip] = d
    return out


def build_records(extract: dict, caps_path: Path) -> tuple[list[dict], dict]:
    recs = extract["records"]
    wanted = {f"diffusion_db/{r['name']}" for r in recs}
    caps = load_captions(caps_path, wanted)
    kept, n_missing_cap = [], 0
    for r in recs:
        d = caps.get(f"diffusion_db/{r['name']}")
        short = (d or {}).get("english_short_description") or ""
        long = (d or {}).get("english_long_description") or ""
        if not short.strip():
            n_missing_cap += 1
            continue
        rr = dict(r)
        rr.update({
            "caption": short.strip(),
            "caption_zh": (d or {}).get("chinese_short_description", ""),
            "caption_long": long.strip(),
            "caption_zh_long": (d or {}).get("chinese_long_description", ""),
        })
        kept.append(rr)
    stats = {
        "n_in": len(recs), "n_out": len(kept),
        "n_missing_or_empty_caption": n_missing_cap,
        "caption_coverage": (len(recs) - n_missing_cap) / max(1, len(recs)),
    }
    return kept, stats


def make_split(caps: list[str], seed: int) -> dict:
    """按 caption 完全相同分组：同一 prompt 的生成图整组进同一 split（prompt-disjoint）。"""
    n = len(caps)
    groups: dict[str, list[int]] = collections.defaultdict(list)
    for i, c in enumerate(caps):
        groups[c].append(i)
    items = [(c, ix) for c, ix in groups.items()]
    rng = random.Random(seed)
    rng.shuffle(items)

    n_train = int(n * 0.8)
    n_rest = n - n_train
    n_val = n_rest // 2
    targets = [n_train, n_val, n - n_train - n_val]
    splits: list[list[int]] = [[], [], []]
    for _c, ix in items:
        rem = [targets[j] - len(splits[j]) for j in range(3)]
        j = max(range(3), key=lambda k: (rem[k], -k))
        splits[j].extend(ix)
    names = ["train", "val", "test"]
    out = {"seed": int(seed), "n": int(n),
           "rule": "group by exact caption (prompt-disjoint), 8:1:1 floor"}
    for nm, ix in zip(names, splits):
        out[nm] = sorted(int(i) for i in ix)
    assert len(set(out["train"]) | set(out["val"]) | set(out["test"])) == n
    return out


def encode_all(records: list[dict], out: Path, size: int, batch: int, device: str,
               skip_vae: bool = False) -> dict:
    from pi.data.real_images import load_image_tensor
    from pi.models.vae_io import load_sd_vae

    lat_path = out / "latents.npy"
    if skip_vae and lat_path.exists():
        L = np.load(lat_path)
        mean = L.astype(np.float32).mean(axis=(0, 2, 3))
        std = L.astype(np.float32).std(axis=(0, 2, 3), ddof=1).clip(1e-4)
        meta = {
            "scaling_factor": 0.18215, "latent_shape": list(L.shape[1:]),
            "latent_channel_mean": mean.tolist(), "latent_channel_std": std.tolist(),
            "recon_psnr_mean": None, "n": int(L.shape[0]),
        }
        print(f"[vae] skip_vae: reuse {L.shape} from {lat_path}", flush=True)
        return meta

    vae, sf = load_sd_vae(device)
    print(f"[vae] loaded scaling_factor={sf}", flush=True)
    latents: list[np.ndarray] = []
    recon_x, recon_r = [], []
    psnr: list[float] = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(records), batch):
            paths = [r["path"] for r in records[i:i + batch]]
            x = torch.stack([load_image_tensor(p, size) for p in paths]).to(device)
            x = x * 2 - 1
            z = vae.encode(x).latent_dist.mode() * sf
            latents.append(z.to(torch.float16).cpu().numpy())
            if len(recon_x) < 8:
                rec = vae.decode(z / sf).sample.clamp(-1, 1)
                mse = torch.mean((rec - x) ** 2, dim=(1, 2, 3))
                psnr += [float(10 * torch.log10(4.0 / mse).mean())]
                for j in range(min(8 - len(recon_x), x.shape[0])):
                    recon_x.append(x[j].cpu())
                    recon_r.append(rec[j].cpu())
            if i % (batch * 20) == 0:
                print(f"  [vae] {i}/{len(records)} ({time.time()-t0:.0f}s)", flush=True)
    L = np.concatenate(latents, axis=0)
    np.save(out / "latents.npy", L)
    mean = L.astype(np.float32).mean(axis=(0, 2, 3))
    std = L.astype(np.float32).std(axis=(0, 2, 3), ddof=1).clip(1e-4)
    # montage
    rows = [torch.cat([(a.clamp(-1, 1) + 1) / 2, (b.clamp(-1, 1) + 1) / 2], dim=2)
            for a, b in zip(recon_x, recon_r)]
    stack = torch.cat(rows, dim=1)
    Image.fromarray((stack.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype("uint8")).save(out / "_recon.png")
    meta = {
        "scaling_factor": float(sf),
        "latent_shape": list(L.shape[1:]),
        "latent_channel_mean": mean.tolist(),
        "latent_channel_std": std.tolist(),
        "recon_psnr_mean": float(np.mean(psnr)) if psnr else None,
        "n": int(L.shape[0]),
    }
    print(f"[vae] saved {L.shape} {L.dtype} mean={mean.tolist()} std={std.tolist()} "
          f"PSNR≈{meta['recon_psnr_mean']:.2f} dB ({time.time()-t0:.0f}s)", flush=True)
    return meta


def encode_text(records: list[dict], out: Path, batch: int = 128) -> dict:
    from pi.models.text_encoder_clip import FrozenCLIPText
    cliper = FrozenCLIPText(local_path=CLIP_LOCAL, device="cuda")
    embs, pools, masks = [], [], []
    t0 = time.time()
    caps = [r["caption"] for r in records]
    for i in range(0, len(caps), batch):
        e, p, m = cliper.encode(caps[i:i + batch])
        embs.append(e.to(torch.float16).cpu().numpy())
        pools.append(p.to(torch.float16).cpu().numpy())
        masks.append(m.cpu().numpy())
        if i % (batch * 10) == 0:
            print(f"  [clip] {i}/{len(caps)} ({time.time()-t0:.0f}s)", flush=True)
    ne, np_, nm = cliper.encode([""])
    payload = dict(
        emb=np.concatenate(embs, 0), pooled=np.concatenate(pools, 0), mask=np.concatenate(masks, 0),
        null_emb=ne.to(torch.float16).cpu().numpy(), null_pooled=np_.to(torch.float16).cpu().numpy(),
        null_mask=nm.cpu().numpy(),
    )
    np.savez(out / "text_emb.npz", **payload)
    print(f"[clip] saved emb={payload['emb'].shape} pooled={payload['pooled'].shape} "
          f"({time.time()-t0:.0f}s)", flush=True)
    return {k: list(v.shape) for k, v in payload.items()}


def make_grid(records: list[dict], out: Path, n: int = 16, thumb: int = 256, cols: int = 4):
    rows = (n + cols - 1) // cols
    canvas = Image.new("RGB", (thumb * cols, thumb * rows), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for i, r in enumerate(records[:n]):
        try:
            im = Image.open(r["path"]).convert("RGB").resize((thumb, thumb), Image.BICUBIC)
        except Exception:
            continue
        x, y = (i % cols) * thumb, (i // cols) * thumb
        canvas.paste(im, (x, y))
        d.text((x + 4, y + 4), r["name"], fill=(255, 255, 255))
    canvas.save(out / "sample_grid.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", default=str(DEFAULT_TAR))
    ap.add_argument("--captions", default=str(DEFAULT_CAPS))
    ap.add_argument("--images", default=str(DEFAULT_IMAGES))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--n", type=int, default=15000)
    ap.add_argument("--max_scan", type=int, default=40000)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--skip_vae", action="store_true", help="复用已有 latents.npy，跳过 VAE 编码（仅重算 text_emb/manifest）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip_n_images", type=int, default=0, help="跳过前 N 个图片成员后再抽取（大 tar 分段取图）")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tar_path = Path(args.tar); caps_path = Path(args.captions); images = Path(args.images)
    if not tar_path.exists():
        raise SystemExit(f"tar 不存在: {tar_path}")
    if not caps_path.exists():
        raise SystemExit(f"captions 不存在: {caps_path}")

    t_all = time.time()
    # 先多抽 3% 作为 caption 缺失/坏图的余量，再截到目标 n
    raw_target = args.n + max(200, int(args.n * 0.03))
    extract = extract_images(tar_path, images, raw_target, args.max_scan, args.force,
                             skip_n=args.skip_n_images)
    records, cap_stats = build_records(extract, caps_path)
    print(f"[caps] {cap_stats}", flush=True)
    if len(records) < min(1000, args.n):
        raise SystemExit(f"有效样本太少: {len(records)}")
    if len(records) > args.n:
        records = records[:args.n]
        print(f"[trim] keep first {args.n} after caption check", flush=True)

    # 再次按 caption 完全相同的 prompt 计数（只报告，不丢）
    dup_caps = collections.Counter(r["caption"] for r in records)
    cap_dup_groups = sum(1 for v in dup_caps.values() if v > 1)
    cap_dup_extra = sum(v - 1 for v in dup_caps.values() if v > 1)

    write_json(out / "caps_v2.json", [r["caption"] for r in records])
    write_json(out / "caps_full.json", [
        {"image": r["name"], "caption": r["caption"], "caption_long": r["caption_long"],
         "caption_zh": r["caption_zh"], "caption_zh_long": r["caption_zh_long"]}
        for r in records
    ], indent=2)

    split = make_split([r["caption"] for r in records], args.seed)
    write_json(out / "split_v2.json", split)
    val_caps = [records[i]["caption"] for i in split["val"]]
    step = max(1, len(val_caps) // 32)
    write_json(out / "eval_caps_v2.json", val_caps[::step][:32])

    meta = encode_all(records, out, args.size, args.batch, "cuda", skip_vae=args.skip_vae)
    text_shapes = encode_text(records, out)
    make_grid(records, out)

    # 哈希校验：按原始字节 md5 + latent md5
    raw_hashes = [r["md5"] for r in records]
    lat = np.load(out / "latents.npy", mmap_mode="r")
    lat_hashes = [hashlib.md5(np.ascontiguousarray(lat[i]).tobytes()).hexdigest() for i in range(len(records))]

    def split_overlap(idxs_a, idxs_b):
        return len({raw_hashes[i] for i in idxs_a} & {raw_hashes[i] for i in idxs_b})

    ov = {
        "train_val": split_overlap(split["train"], split["val"]),
        "train_test": split_overlap(split["train"], split["test"]),
        "val_test": split_overlap(split["val"], split["test"]),
    }
    cap_sets = {nm: {records[i]["caption"] for i in split[nm]} for nm in ("train", "val", "test")}
    cap_ov = {
        "train_val": len(cap_sets["train"] & cap_sets["val"]),
        "train_test": len(cap_sets["train"] & cap_sets["test"]),
        "val_test": len(cap_sets["val"] & cap_sets["test"]),
    }
    cap_words = [len(r["caption"].split()) for r in records]
    report = {
        "source": {
            "dataset": "DiffSynth-Studio/Qwen-Image-Self-Generated-Dataset",
            "url": "https://www.modelscope.cn/datasets/DiffSynth-Studio/Qwen-Image-Self-Generated-Dataset",
            "license": "Apache License 2.0",
            "subset": "diffusion_db",
            "generator_model": "Qwen-Image",
            "note": "model-generated 1024x1024 images; captions by Qwen2.5-VL-72B-Instruct",
        },
        "extract": {k: extract[k] for k in ("n_scan", "n_kept", "n_exact_dup", "n_bad", "n_too_small")},
        "captions": cap_stats,
        "caption_dup": {"n_duplicate_groups": cap_dup_groups, "n_extra_copies": cap_dup_extra},
        "caption_words": {"mean": round(float(np.mean(cap_words)), 2),
                          "median": int(np.median(cap_words)), "min": int(min(cap_words)),
                          "max": int(max(cap_words))},
        "n_final": len(records),
        "splits": {"train": len(split["train"]), "val": len(split["val"]), "test": len(split["test"])},
        "split_rule": split["rule"],
        "cross_split_hash_overlap": ov,
        "caption_overlap": cap_ov,
        "caption_groups": {
            "n_groups": len(dup_caps),
            "n_multi_image_groups": cap_dup_groups,
            "max_group": max(dup_caps.values()),
        },
        "latent_hashes_unique": len(set(lat_hashes)),
        "image_size": {"width": int(records[0]["width"]), "height": int(records[0]["height"])},
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    write_json(out / "dedup_report.json", report, indent=2)
    manifest = {
        "folder": str(images / "diffusion_db"),
        "n": len(records), "size": args.size, "seed": args.seed,
        "scaling_factor": meta["scaling_factor"],
        "latent_shape": meta["latent_shape"],
        "latent_channel_mean": meta["latent_channel_mean"],
        "latent_channel_std": meta["latent_channel_std"],
        "recon_psnr_mean": meta["recon_psnr_mean"],
        "paths": [r["path"] for r in records],
        "source_dataset": "DiffSynth-Studio/Qwen-Image-Self-Generated-Dataset",
        "source_subset": "diffusion_db",
        "source_license": "Apache-2.0",
        "generator_model": "Qwen-Image",
        "caption_field": "english_short_description",
        "text_emb_shapes": text_shapes,
    }
    write_json(out / "manifest.json", manifest, indent=2)
    print(f"[done] {out} n={len(records)} train/val/test="
          f"{len(split['train'])}/{len(split['val'])}/{len(split['test'])} "
          f"overlap={ov} total={time.time()-t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
