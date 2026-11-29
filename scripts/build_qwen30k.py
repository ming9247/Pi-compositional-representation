"""合并 qwen15k(A=part_aa) + qwen30k_b(B=part_ab) → qwen30k（30k，prompt-disjoint 重切分）。

低内存：emb/latents 用 np.memmap 流式拼接，避免在 15.7GB 机器上把 3.5GB emb 翻倍。
输入：runs/real/qwen15k/{latents.npy,text_emb.npz,caps_v2.json,split_v2.json,manifest.json}
      runs/real/qwen30k_b/{同结构}
输出：runs/real/qwen30k/{latents.npy,text_emb.npz,caps_v2.json,split_v2.json,manifest.json,dedup_report.json}
"""
import argparse
import collections
import json
import os
import random

import numpy as np


def load_json(p):
    return json.load(open(p, encoding="utf-8"))


def make_split(caps, seed=0):
    n = len(caps)
    groups = collections.defaultdict(list)
    for i, c in enumerate(caps):
        groups[c].append(i)
    items = list(groups.items())
    rng = random.Random(seed)
    rng.shuffle(items)
    n_train = int(n * 0.8)
    n_rest = n - n_train
    n_val = n_rest // 2
    targets = [n_train, n_val, n - n_train - n_val]
    splits = [[], [], []]
    for _c, ix in items:
        rem = [targets[j] - len(splits[j]) for j in range(3)]
        j = max(range(3), key=lambda k: (rem[k], -k))
        splits[j].extend(ix)
    return {"train": sorted(splits[0]), "val": sorted(splits[1]), "test": sorted(splits[2])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=r"D:\Pi\runs\real\qwen15k")
    ap.add_argument("--b", default=r"D:\Pi\runs\real\qwen30k_b")
    ap.add_argument("--out", default=r"D:\Pi\runs\real\qwen30k")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # ---- latents (memmap) ----
    La = np.load(os.path.join(args.a, "latents.npy"), mmap_mode="r")
    Lb = np.load(os.path.join(args.b, "latents.npy"), mmap_mode="r")
    assert La.shape[1:] == Lb.shape[1:] == (4, 32, 32), (La.shape, Lb.shape)
    nA, nB = La.shape[0], Lb.shape[0]
    N = nA + nB
    Lout = np.lib.format.open_memmap(os.path.join(args.out, "latents.npy"), mode="w+",
                                     dtype=np.float16, shape=(N, 4, 32, 32))
    Lout[:nA] = La[:]
    Lout[nA:] = Lb[:]
    Lout.flush()
    del Lout

    # ---- caps ----
    capsA = load_json(os.path.join(args.a, "caps_v2.json"))
    capsB = load_json(os.path.join(args.b, "caps_v2.json"))
    assert len(capsA) == nA and len(capsB) == nB
    caps = list(capsA) + list(capsB)

    # ---- text_emb (memmap) ----
    za = np.load(os.path.join(args.a, "text_emb.npz"))
    zb = np.load(os.path.join(args.b, "text_emb.npz"))
    E, L, D = za["emb"].shape
    assert zb["emb"].shape == (E, L, D)
    emb = np.lib.format.open_memmap(os.path.join(args.out, "_emb.npy"), mode="w+",
                                    dtype=np.float16, shape=(N, L, D))
    emb[:nA] = za["emb"][:]
    emb[nA:] = zb["emb"][:]
    pooled = np.lib.format.open_memmap(os.path.join(args.out, "_pooled.npy"), mode="w+",
                                       dtype=np.float16, shape=(N, D))
    pooled[:nA] = za["pooled"][:]
    pooled[nA:] = zb["pooled"][:]
    mask = np.lib.format.open_memmap(os.path.join(args.out, "_mask.npy"), mode="w+",
                                     dtype=bool, shape=(N, L))
    mask[:nA] = za["mask"][:]
    mask[nA:] = zb["mask"][:]
    emb.flush(); pooled.flush(); mask.flush()

    # null 条件在 A/B 应一致（同 CLIP）；用 A 的
    np.savez(os.path.join(args.out, "text_emb.npz"),
             emb=emb, pooled=pooled, mask=mask,
             null_emb=za["null_emb"], null_pooled=za["null_pooled"], null_mask=za["null_mask"])
    for f in ("_emb.npy", "_pooled.npy", "_mask.npy"):
        p = os.path.join(args.out, f)
        if os.path.exists(p):
            os.remove(p)

    # ---- split (prompt-disjoint over merged) ----
    split = make_split(caps, seed=0)
    json.dump(split, open(os.path.join(args.out, "split_v2.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    json.dump(caps, open(os.path.join(args.out, "caps_v2.json"), "w", encoding="utf-8"),
              ensure_ascii=False)

    # ---- manifest: channel stats over all latents (chunked) ----
    manA = load_json(os.path.join(args.a, "manifest.json"))
    Lmm = np.load(os.path.join(args.out, "latents.npy"), mmap_mode="r")
    s = np.zeros(4, dtype=np.float64); ss = np.zeros(4, dtype=np.float64); cnt = 0
    for i in range(0, N, 2048):
        c = np.asarray(Lmm[i:i + 2048], dtype=np.float64)  # (b,4,32,32)
        s += c.sum(axis=(0, 2, 3)); ss += (c ** 2).sum(axis=(0, 2, 3)); cnt += c.shape[0]
    HW = int(Lmm.shape[2] * Lmm.shape[3])
    denom = cnt * HW
    mean = (s / denom).tolist(); var = (ss / denom - (s / denom) ** 2); std = np.sqrt(np.maximum(var, 0)).tolist()
    man = {
        "dataset": "qwen30k", "n": int(N),
        "source": "merged qwen15k(part_aa) + qwen30k_b(part_ab); prompt-disjoint re-split seed0",
        "scaling_factor": manA["scaling_factor"],
        "latent_shape": [4, 32, 32],
        "latent_channel_mean": [round(x, 6) for x in mean],
        "latent_channel_std": [round(x, 6) for x in std],
        "note": "latents=raw*sf; training standardizes internally; decode lat/sf; per-part md5 dedup done, cross-part duplicate images not re-deduped",
        "text_emb_shapes": {"emb": [int(N), int(L), int(D)], "mask": [int(N), int(L)]},
    }
    json.dump(man, open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # ---- audit ----
    tr, va, te = split["train"], split["val"], split["test"]
    allidx = set(tr) | set(va) | set(te)
    cs = set(caps[i] for i in tr); cv = set(caps[i] for i in va); ct = set(caps[i] for i in te)
    rep = {
        "n": int(N), "nA": int(nA), "nB": int(nB),
        "split": {"train": len(tr), "val": len(va), "test": len(te)},
        "cover": len(allidx), "idx_min": int(min(allidx)), "idx_max": int(max(allidx)),
        "split_index_overlap": [len(set(tr) & set(va)), len(set(tr) & set(te)), len(set(va) & set(te))],
        "split_caption_overlap": [len(cs & cv), len(cs & ct), len(cv & ct)],
        "channel_mean": man["latent_channel_mean"], "channel_std": man["latent_channel_std"],
        "aligned_ok": bool(len(caps) == N and len(allidx) == N and emb.shape[0] == N),
    }
    json.dump(rep, open(os.path.join(args.out, "dedup_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
