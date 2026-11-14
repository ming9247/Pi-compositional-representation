# -*- coding: utf-8 -*-
"""qwen15k 数据完整性独立审计（只读；CPU）。结果打印为 JSON。"""
from __future__ import annotations

import hashlib
import json
import os
import zipfile

import numpy as np

ROOT = r"D:\Pi\runs\real\qwen15k"
OUT = {}


def conv(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def jprint(name, obj):
    print(f"## {name}")
    print(json.dumps(obj, ensure_ascii=False, indent=1, default=conv))
    print()


# ---------------- split ----------------
sp = json.load(open(os.path.join(ROOT, "split_v2.json"), encoding="utf-8"))
split = {k: np.asarray(sp[k], dtype=np.int64) for k in ("train", "val", "test")}
n_total = int(sp.get("n", 15000))
cov = np.zeros(n_total, dtype=np.int64)
for k, v in split.items():
    cov[v] += 1
pair = {}
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    pair[f"{a}_{b}"] = int(len(np.intersect1d(split[a], split[b], assume_unique=False)))
split_res = {
    "keys": {k: int(len(v)) for k, v in split.items()},
    "n_field": n_total,
    "min_max": {k: [int(v.min()), int(v.max())] for k, v in split.items()},
    "unique_counts": {k: int(len(np.unique(v))) for k, v in split.items()},
    "out_of_range": {k: int(((v < 0) | (v >= n_total)).sum()) for k, v in split.items()},
    "pairwise_overlap": pair,
    "union_size": int(np.count_nonzero(cov)),
    "union_coverage_all_15000": bool(np.all(cov == 1)),
    "indices_with_count_gt1": int(np.count_nonzero(cov > 1)),
    "indices_with_count_eq0": int(np.count_nonzero(cov == 0)),
}
OUT["split"] = split_res
jprint("split", split_res)

# ---------------- caps ----------------
caps = json.load(open(os.path.join(ROOT, "caps_v2.json"), encoding="utf-8"))
words = [len(c.split()) for c in caps]
uniq, counts = np.unique(np.asarray(caps, dtype=object), return_counts=True)
cap_sets = {k: {caps[i] for i in v.tolist()} for k, v in split.items()}
cap_ov = {f"{a}_{b}": len(cap_sets[a] & cap_sets[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
# caption group consistency: no exact caption may span >1 split
cap_to_splits = {}
for k, v in split.items():
    for i in v.tolist():
        cap_to_splits.setdefault(caps[i], set()).add(k)
spanning = sum(1 for s in cap_to_splits.values() if len(s) > 1)
caps_res = {
    "n": len(caps),
    "n_empty_or_whitespace": int(sum(1 for c in caps if not str(c).strip())),
    "all_str": bool(all(isinstance(c, str) for c in caps)),
    "words_mean_round2": round(float(np.mean(words)), 2),
    "words_median": int(np.median(words)),
    "words_min": int(min(words)),
    "words_max": int(max(words)),
    "unique_captions": int(len(uniq)),
    "duplicate_groups": int(np.sum(counts > 1)),
    "extra_copies": int(np.sum(counts[counts > 1] - 1)),
    "cross_split_caption_overlap": cap_ov,
    "caption_groups_spanning_splits": int(spanning),
}
OUT["caps"] = caps_res
jprint("caps", caps_res)

# eval_caps
eval_caps = json.load(open(os.path.join(ROOT, "eval_caps_v2.json"), encoding="utf-8"))
val_caps = [caps[i] for i in split["val"].tolist()]
step = max(1, len(val_caps) // 32)
expect_eval = val_caps[::step][:32]
eval_res = {
    "n": len(eval_caps),
    "equals_val_caps_slice": bool(eval_caps == expect_eval),
    "all_in_val_caption_set": bool(all(c in cap_sets["val"] for c in eval_caps)),
}
OUT["eval_caps"] = eval_res
jprint("eval_caps", eval_res)

# ---------------- caps_full / manifest ----------------
caps_full = json.load(open(os.path.join(ROOT, "caps_full.json"), encoding="utf-8"))
man = json.load(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8"))
names = [r.get("image") for r in caps_full]
man_paths = man.get("paths", [])
man_base = [os.path.basename(p) for p in man_paths]
cf_res = {
    "caps_full_n": len(caps_full),
    "caps_full_unique_images": len(set(names)),
    "caps_full_caption_equals_caps_v2": bool([r["caption"] for r in caps_full] == caps),
    "manifest_paths_n": len(man_paths),
    "manifest_basenames_unique": len(set(man_base)),
    "caps_full_images_equal_manifest_basenames": bool(set(names) == set(man_base)),
    "manifest_n_field": man.get("n"),
}
OUT["caps_full_manifest"] = cf_res
jprint("caps_full_manifest", cf_res)

# ---------------- latents ----------------
lat_path = os.path.join(ROOT, "latents.npy")
L = np.load(lat_path, mmap_mode="r")
lat_res = {"shape": list(L.shape), "dtype": str(L.dtype), "file_bytes": os.path.getsize(lat_path)}
lat_res["expected_shape_ok"] = bool(L.shape == (15000, 4, 32, 32))
samp = np.asarray(L[::500], dtype=np.float32)
lat_res["sample_rows"] = int(samp.shape[0])
lat_res["sample_finite"] = bool(np.isfinite(samp).all())
lat_res["sample_min"] = float(samp.min())
lat_res["sample_max"] = float(samp.max())
# global channel mean/std (float32 accumulation)
acc = np.zeros(4, dtype=np.float64)
acc2 = np.zeros(4, dtype=np.float64)
cnt = 0
for i in range(0, L.shape[0], 1000):
    a = np.asarray(L[i:i + 1000], dtype=np.float32).transpose(0, 2, 3, 1).reshape(-1, 4)
    acc += a.sum(0, dtype=np.float64)
    acc2 += (a.astype(np.float64) ** 2).sum(0)
    cnt += a.shape[0]
mean = acc / cnt
var = acc2 / cnt - mean ** 2
std = np.sqrt(np.maximum(var, 0))
lat_res["channel_mean"] = [round(float(x), 6) for x in mean]
lat_res["channel_std"] = [round(float(x), 6) for x in std]
lat_res["manifest_mean"] = [round(float(x), 6) for x in man.get("latent_channel_mean", [])]
lat_res["manifest_std"] = [round(float(x), 6) for x in man.get("latent_channel_std", [])]
lat_res["mean_max_absdiff_vs_manifest"] = float(np.max(np.abs(mean - np.array(man["latent_channel_mean"]))))
lat_res["std_max_absdiff_vs_manifest"] = float(np.max(np.abs(std - np.array(man["latent_channel_std"]))))
# latent hash uniqueness
hashes = set()
for i in range(L.shape[0]):
    hashes.add(hashlib.md5(np.ascontiguousarray(L[i]).tobytes()).hexdigest())
lat_res["latent_unique_hashes"] = len(hashes)
OUT["latents"] = lat_res
jprint("latents", lat_res)

# ---------------- text_emb ----------------
npz_path = os.path.join(ROOT, "text_emb.npz")
with zipfile.ZipFile(npz_path) as zf:
    entries = [n for n in zf.namelist() if n.endswith(".npy")]
    heads = {}
    for n in entries:
        with zf.open(n) as f:
            ver = np.lib.format.read_magic(f)
            if ver == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
            else:
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
            heads[n[:-4]] = {"shape": list(shape), "dtype": str(dtype)}
te_res = {"file_bytes": os.path.getsize(npz_path), "members": heads}
with np.load(npz_path) as z:
    mask = z["mask"]
    pooled = z["pooled"]
    null_mask = z["null_mask"]
    null_pooled = z["null_pooled"]
    te_res["emb_shape"] = list(z["emb"].shape)
    te_res["emb_dtype"] = str(z["emb"].dtype)
    te_res["mask_dtype"] = str(mask.dtype)
    te_res["mask_rowsum_min"] = int(mask.sum(1).min())
    te_res["mask_rowsum_max"] = int(mask.sum(1).max())
    te_res["null_mask_shape"] = list(null_mask.shape)
    te_res["null_mask_rowsum"] = int(null_mask.sum())
    te_res["null_pooled_shape"] = list(null_pooled.shape)
    te_res["null_pooled_finite"] = bool(np.isfinite(null_pooled).all())
    # mask vs tokenizer(caps)
    from transformers import CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained(r"D:\Pi\.cache\clip-vit-large-patch14")
    enc = tok(caps, padding="max_length", truncation=True, max_length=77, return_tensors="np")
    calc = enc["attention_mask"].astype(bool)
    te_res["mask_matches_tokenizer_all_rows"] = bool(np.array_equal(calc, mask))
    te_res["mask_mismatch_rows"] = int(np.count_nonzero(np.any(calc != mask, axis=1)))
    # token length distribution check
    te_res["token_len_max"] = int(calc.sum(1).max())
    # null mask vs tokenizer("")
    enc0 = tok([""], padding="max_length", truncation=True, max_length=77, return_tensors="np")
    te_res["null_mask_matches_tokenizer_empty"] = bool(np.array_equal(enc0["attention_mask"].astype(bool), null_mask))
    # pooled == masked mean of emb (sample every 37th row + first/last)
    emb = z["emb"]
    idx = np.unique(np.concatenate([np.arange(0, 15000, 37), [0, 14999]]))
    max_diff = 0.0
    for i in idx:
        e = emb[int(i)].astype(np.float32)
        m = mask[int(i)].astype(np.float32)[:, None]
        calc_p = (e * m).sum(0) / max(float(m.sum()), 1.0)
        max_diff = max(max_diff, float(np.max(np.abs(calc_p - pooled[int(i)].astype(np.float32)))))
    te_res["pooled_vs_embmaskedmean_sample_n"] = int(len(idx))
    te_res["pooled_max_absdiff_sample"] = max_diff
    # emb finite sample
    es = emb[::2000].astype(np.float32)
    te_res["emb_sample_rows"] = int(es.shape[0])
    te_res["emb_sample_finite"] = bool(np.isfinite(es).all())
    te_res["emb_sample_absmax"] = float(np.abs(es).max())
    te_res["emb_sample_mean"] = float(es.mean())
    te_res["emb_sample_std"] = float(es.std())
OUT["text_emb"] = te_res
jprint("text_emb", te_res)

# ---------------- dedup report ----------------
dr = json.load(open(os.path.join(ROOT, "dedup_report.json"), encoding="utf-8"))
dr_res = {
    "n_final": dr.get("n_final"),
    "splits": dr.get("splits"),
    "cross_split_hash_overlap": dr.get("cross_split_hash_overlap"),
    "caption_overlap": dr.get("caption_overlap"),
    "latent_hashes_unique": dr.get("latent_hashes_unique"),
    "matches_recomputed_sizes": dr.get("splits") == {k: int(len(v)) for k, v in split.items()},
    "matches_recomputed_caption_overlap": dr.get("caption_overlap") == cap_ov,
    "matches_recomputed_latent_unique": dr.get("latent_hashes_unique") == len(hashes),
}
OUT["dedup_report"] = dr_res
jprint("dedup_report", dr_res)

print("## summary")
fails = []
if not split_res["union_coverage_all_15000"]:
    fails.append("split union not exactly 0..14999")
if cap_ov != {"train_val": 0, "train_test": 0, "val_test": 0}:
    fails.append("caption overlap nonzero")
if spanning:
    fails.append("caption groups span splits")
if not lat_res["expected_shape_ok"]:
    fails.append("latents shape")
if lat_res["latent_unique_hashes"] != 15000:
    fails.append("latent hashes not unique")
if not te_res["mask_matches_tokenizer_all_rows"]:
    fails.append("text_emb mask not aligned with caps_v2")
print(json.dumps({"fails": fails}, ensure_ascii=False))
