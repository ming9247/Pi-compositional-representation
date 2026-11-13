"""构建去重后的真实国风数据集 guofeng1529 与真留出 split_v2。

来源：runs/real/guofeng2430（2430 张图：latents / caps_v2 / text_emb / manifest / split）
输出：runs/real/guofeng1529

流程：
1. 逐字节 MD5(latent.tobytes()) 精确去重，保留每组第一次出现的索引；
2. 在精确唯一集上做近重复检测：latent 展平成 4096 维，按块计算两两 RMS 距离，
   RMS < 0.02 的样本用并查集合并（代表取组内最早出现索引）；
3. 按唯一索引导出 latents.npy / caps_v2.json / text_emb.npz / manifest.json；
4. random.Random(0) 打乱唯一图后按 8:1:1（floor）切 train/val/test，生成 split_v2.json；
5. 生成 dedup_report.json 与 eval_caps_v2.json。

用法：
    cd D:\\Pi; & D:\\Pi\\.venv\\Scripts\\python.exe -u scripts\\make_dedup_split.py
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRC = ROOT / "runs" / "real" / "guofeng2430"
DEFAULT_OUT = ROOT / "runs" / "real" / "guofeng1529"
NEAR_RMS = 0.02
SEED = 0
CHUNK = 256
EVAL_CAP_N = 32


class UnionFind:
    """带路径压缩的并查集。"""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def md5_of(arr: np.ndarray) -> str:
    """对单个 latent 的连续字节做 MD5。"""
    return hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest()


def write_json(path: Path, obj, indent: int | None = None) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


def main() -> None:
    ap = argparse.ArgumentParser(description="guofeng2430 -> guofeng1529 精确去重 + 近重复 + 8:1:1 split")
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--near_rms", type=float, default=NEAR_RMS)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    # ------------------------------------------------------------------ 读取
    print(f"[load] {src}", flush=True)
    lat = np.load(src / "latents.npy", mmap_mode="r")
    if lat.ndim != 4:
        raise SystemExit(f"latents.npy 维度异常: {lat.shape}")
    n_orig = int(lat.shape[0])
    dim = int(np.prod(lat.shape[1:]))
    caps = json.loads((src / "caps_v2.json").read_text(encoding="utf-8"))
    man_old = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    if len(caps) != n_orig:
        raise SystemExit(f"caps_v2.json 长度 {len(caps)} != latents {n_orig}")
    print(f"[load] latents={tuple(lat.shape)} dtype={lat.dtype} dim={dim} caps={len(caps)}", flush=True)

    # ------------------------------------------------------- 1) 精确去重（MD5）
    t0 = time.time()
    hashes = [md5_of(lat[i]) for i in range(n_orig)]
    hash_to_first: dict[str, int] = {}
    hash_to_members: dict[str, list[int]] = {}
    for i, h in enumerate(hashes):
        if h not in hash_to_first:
            hash_to_first[h] = i
            hash_to_members[h] = [i]
        else:
            hash_to_members[h].append(i)
    exact_idx = sorted(hash_to_first.values())  # 首次出现顺序
    m = len(exact_idx)
    multiplicity = collections.Counter(len(v) for v in hash_to_members.values())
    dup_groups = sum(1 for v in hash_to_members.values() if len(v) > 1)
    print(
        f"[exact] n_original={n_orig} unique={m} duplicate_groups={dup_groups} "
        f"multiplicity={dict(sorted(multiplicity.items()))} discarded={n_orig - m} "
        f"({time.time() - t0:.2f}s)",
        flush=True,
    )

    # --------------------------------------------------- 2) 近重复（RMS<阈值）
    t0 = time.time()
    X = np.empty((m, dim), dtype=np.float32)
    for k, i in enumerate(exact_idx):
        X[k] = np.asarray(lat[i], dtype=np.float32).reshape(-1)
    sq = np.einsum("ij,ij->i", X, X)
    uf = UnionFind(m)
    near_pairs = 0
    min_nn = float("inf")
    for s in range(0, m, args.chunk):
        e = min(m, s + args.chunk)
        # d2 = ||x||^2 + ||y||^2 - 2<x,y>，再转 RMS（除以 dim 开方）
        d2 = sq[s:e, None] + sq[None, :] - 2.0 * (X[s:e] @ X.T)
        np.maximum(d2, 0.0, out=d2)
        rms = np.sqrt(d2 / float(dim))
        mask = rms < float(args.near_rms)
        for r in range(e - s):  # 只保留当前行之后（j > 全局 i），避免重复配对
            mask[r, : s + r + 1] = False
        near_pairs += int(mask.sum())
        if mask.any():
            ii, jj = np.nonzero(mask)
            for r, c in zip(ii.tolist(), jj.tolist()):
                uf.union(s + r, c)
        rms[np.arange(e - s), np.arange(s, e)] = np.inf  # 排除自身后取最近邻
        min_nn = min(min_nn, float(rms.min()))

    comps: dict[int, list[int]] = collections.defaultdict(list)
    for k, src_i in enumerate(exact_idx):
        comps[uf.find(k)].append(src_i)

    final_idx = sorted(min(v) for v in comps.values())  # 每近重复组保留最早出现索引
    n_final = len(final_idx)
    near_merges = m - n_final
    near_clusters = sum(1 for v in comps.values() if len(v) > 1)
    src_to_final: dict[int, int] = {}
    for members in comps.values():
        rep = min(members)
        for s in members:
            src_to_final[s] = rep
    print(
        f"[near] threshold_rms={args.near_rms} pairs={near_pairs} clusters_merged={near_clusters} "
        f"merged={near_merges} unique_after={n_final} min_nn_rms={min_nn:.6f} "
        f"({time.time() - t0:.2f}s)",
        flush=True,
    )
    if near_merges:
        print(f"[near] WARNING: 近重复比精确去重多合并了 {near_merges} 张", flush=True)

    # ------------------------------------------------------------- 3) 导出数组
    t0 = time.time()
    lat_out = np.stack([np.asarray(lat[i]) for i in final_idx], axis=0)
    np.save(out / "latents.npy", lat_out)
    print(f"[save] latents.npy shape={lat_out.shape} dtype={lat_out.dtype} "
          f"({lat_out.nbytes / 1e6:.1f} MB)", flush=True)

    caps_new = [caps[i] for i in final_idx]
    write_json(out / "caps_v2.json", caps_new)
    print(f"[save] caps_v2.json n={len(caps_new)}", flush=True)

    z = np.load(src / "text_emb.npz")
    payload = {k: z[k][final_idx] for k in ("emb", "pooled", "mask")}
    for k in ("null_emb", "null_pooled", "null_mask"):
        payload[k] = z[k]
    np.savez(out / "text_emb.npz", **payload)
    print(
        f"[save] text_emb.npz emb={payload['emb'].shape} pooled={payload['pooled'].shape} "
        f"mask={payload['mask'].shape} null={payload['null_emb'].shape}",
        flush=True,
    )

    # manifest：mean/std 与 scaling_factor 必须沿用旧值（旧 ckpt 兼容）；paths 取子集
    man_new = dict(man_old)
    man_new["n"] = n_final
    man_new["paths"] = [man_old["paths"][i] for i in final_idx]
    man_new["dedup"] = {
        "source_index": [int(i) for i in final_idx],
        "n_original": n_orig,
        "n_unique": n_final,
    }
    # 硬性保证：归一化统计量原样保留
    assert man_new["latent_channel_mean"] == man_old["latent_channel_mean"]
    assert man_new["latent_channel_std"] == man_old["latent_channel_std"]
    assert man_new["scaling_factor"] == man_old["scaling_factor"]
    write_json(out / "manifest.json", man_new, indent=2)
    print(f"[save] manifest.json n={n_final} paths={len(man_new['paths'])} "
          f"scaling_factor={man_new['scaling_factor']}", flush=True)

    # ------------------------------------------------------- 4) 8:1:1 split
    rng = random.Random(SEED)
    perm = list(range(n_final))
    rng.shuffle(perm)
    n_train = int(n_final * 0.8)  # floor
    n_rest = n_final - n_train
    n_val = n_rest // 2  # 剩余一半，floor；余数给 test
    n_test = n_rest - n_val
    train = perm[:n_train]
    val = perm[n_train:n_train + n_val]
    test = perm[n_train + n_val:]
    split_payload = {
        "seed": SEED,
        "n": n_final,
        "train": [int(i) for i in train],
        "val": [int(i) for i in val],
        "test": [int(i) for i in test],
        "source_index": [int(i) for i in final_idx],
    }
    write_json(out / "split_v2.json", split_payload)
    print(f"[split] train={n_train} val={n_val} test={n_test} seed={SEED} (8:1:1 floor)", flush=True)

    # --------------------------------------------------------- 5) 自检（哈希）
    hashes_final = [md5_of(lat_out[i]) for i in range(n_final)]
    assert len(set(hashes_final)) == n_final, "最终 latents 仍有重复"
    set_train = set(train)
    set_val = set(val)
    set_test = set(test)
    assert len(set_train | set_val | set_test) == n_final, "split 未覆盖全部"
    assert not (set_train & set_val), "train/val 索引重叠"
    assert not (set_train & set_test), "train/test 索引重叠"
    assert not (set_val & set_test), "val/test 索引重叠"
    hs_train = {hashes_final[i] for i in train}
    hs_val = {hashes_final[i] for i in val}
    hs_test = {hashes_final[i] for i in test}
    ov_tv, ov_tt, ov_vt = len(hs_train & hs_val), len(hs_train & hs_test), len(hs_val & hs_test)
    assert ov_tv == 0 and ov_tt == 0 and ov_vt == 0, "跨 split 哈希重叠"
    print(f"[self-check] unique={n_final} train={n_train} val={n_val} test={n_test} "
          f"cross_split_overlap(train-val, train-test, val-test)=({ov_tv}, {ov_tt}, {ov_vt})", flush=True)

    # ------------------------------------------------- 6) 旧 val 覆盖/泄漏统计
    old_split = json.loads((src / "split.json").read_text(encoding="utf-8"))
    old_val = old_split["val"]
    old_train_hashes = {hashes[i] for i in old_split["train"]}
    final_pos = {src_i: k for k, src_i in enumerate(final_idx)}

    def old_index_to_new_pos(i: int) -> int:
        h = hashes[i]
        exact_i = hash_to_first[h]
        return final_pos[src_to_final[exact_i]]

    split_name: dict[int, str] = {}
    for name, idx_list in (("train", train), ("val", val), ("test", test)):
        for k in idx_list:
            split_name[k] = name
    old_counts = collections.Counter(split_name[old_index_to_new_pos(i)] for i in old_val)
    old_val_in_old_train = sum(1 for i in old_val if hashes[i] in old_train_hashes)
    old_val_hashes = {hashes[i] for i in old_val}
    old_hash_first: dict[str, int] = {}
    for i in old_val:
        old_hash_first.setdefault(hashes[i], i)
    old_hash_counts = collections.Counter(
        split_name[old_index_to_new_pos(old_hash_first[h])] for h in old_val_hashes
    )
    leak_rate = old_counts["train"] / len(old_val) if old_val else 0.0
    print(
        f"[old-val] n={len(old_val)} -> new train={old_counts['train']} val={old_counts['val']} "
        f"test={old_counts['test']} | leak_into_new_train={old_counts['train']}/{len(old_val)}"
        f"={leak_rate:.2%} | vs old train by hash={old_val_in_old_train}/{len(old_val)}"
        f"={old_val_in_old_train / len(old_val):.2%}",
        flush=True,
    )

    # ------------------------------------------------------- 7) eval_caps_v2
    cap_owner: dict[str, set[int]] = collections.defaultdict(set)
    for k, c in enumerate(caps_new):
        cap_owner[c].add(k)
    preferred = {c for c, owners in cap_owner.items() if len(owners) >= 2}
    selected: list[str] = []
    selected_set: set[str] = set()
    for k in val:
        c = caps_new[k]
        if c in preferred and c not in selected_set:
            selected.append(c)
            selected_set.add(c)
            if len(selected) >= EVAL_CAP_N:
                break
    n_preferred_selected = len(selected)
    if len(selected) < EVAL_CAP_N:  # 不足则补任意 val caption
        for k in val:
            c = caps_new[k]
            if c not in selected_set:
                selected.append(c)
                selected_set.add(c)
                if len(selected) >= EVAL_CAP_N:
                    break
    if len(selected) != EVAL_CAP_N:
        raise SystemExit(f"eval_caps 只能从 val 去重出 {len(selected)} 条，不足 {EVAL_CAP_N}")
    write_json(out / "eval_caps_v2.json", selected, indent=2)
    print(f"[eval_caps] n={len(selected)} preferred={n_preferred_selected} "
          f"filled={EVAL_CAP_N - n_preferred_selected}", flush=True)

    # ------------------------------------------------------- 8) dedup_report
    report = {
        "source": str(src),
        "output": str(out),
        "n_original": n_orig,
        "exact_dedup": {
            "method": "md5(latent.tobytes())",
            "n_unique": m,
            "n_duplicate_groups": dup_groups,
            "multiplicity_counts": {str(k): int(v) for k, v in sorted(multiplicity.items())},
            "n_discarded": n_orig - m,
        },
        "near_dedup": {
            "method": "4096-d flatten, chunked pairwise RMS distance, union-find merge",
            "threshold_rms": float(args.near_rms),
            "n_pairs": near_pairs,
            "n_clusters_merged": near_clusters,
            "n_merged": near_merges,
            "n_unique_after": n_final,
            "min_nearest_neighbor_rms": min_nn,
        },
        "n_unique": n_final,
        "n_discarded_total": n_orig - n_final,
        "splits": {
            "seed": SEED,
            "n": n_final,
            "train": n_train,
            "val": n_val,
            "test": n_test,
            "rule": "8:1:1 floor (train=int(0.8N), val=int((N-train)/2), test=remainder)",
        },
        "old_val": {
            "n": len(old_val),
            "n_unique_hashes": len(old_val_hashes),
            "in_new_train": old_counts["train"],
            "in_new_val": old_counts["val"],
            "in_new_test": old_counts["test"],
            "covered_by_new_splits": old_counts["train"] + old_counts["val"] + old_counts["test"],
            "leak_rate_into_new_train": leak_rate,
            "n_unique_hashes_in_new_train": old_hash_counts["train"],
            "n_unique_hashes_in_new_val": old_hash_counts["val"],
            "n_unique_hashes_in_new_test": old_hash_counts["test"],
            "n_in_old_train_by_hash": old_val_in_old_train,
            "leak_rate_vs_old_train": old_val_in_old_train / len(old_val) if old_val else 0.0,
        },
        "cross_split_hash_overlap": {
            "train_val": ov_tv,
            "train_test": ov_tt,
            "val_test": ov_vt,
        },
        "eval_caps": {
            "n": len(selected),
            "n_preferred": n_preferred_selected,
            "n_filled": EVAL_CAP_N - n_preferred_selected,
        },
    }
    write_json(out / "dedup_report.json", report, indent=2)

    print(f"[done] {out} ({time.time() - t_all:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
