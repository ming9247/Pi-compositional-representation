"""0-GPU 探针：语义聚类 multiplicity 可行性（用 qwen15k 已缓存的 CLIP 文本 pooled 向量）。

目的：精确同 caption 的多图在 qwen 里几乎不存在（见 qwen_multiplicity_profile.json），
若要用"概念级 multiplicity"做 M3/M6，需要把语义相近的 caption 聚成组。本探针用
已有的 512-d CLIP 文本 pooled 向量，做分块余弦相似 + 并查集阈值聚类，报告
不同阈值下的语义组大小分布，量化"语义 multiplicity 是否能支撑 M3/M6 构造"。

不训练、不生成、不编码（只读已缓存 pooled 向量）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EMB = ROOT / "runs" / "real" / "qwen15k" / "text_emb.npz"
OUT = ROOT / "runs" / "paper" / "qwen_semantic_multiplicity_probe.json"


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def group_stats(roots):
    import collections
    cnt = collections.Counter(roots)
    sizes = sorted(cnt.values(), reverse=True)
    hist = collections.Counter(sizes)
    n_groups = len(cnt)
    n_img = len(roots)
    return {
        "n_groups": n_groups,
        "images_per_group": round(n_img / max(1, n_groups), 3),
        "max_group": sizes[0] if sizes else 0,
        "hist_top": {str(k): int(v) for k, v in sorted(hist.items(), reverse=True)[:12]},
        "n_groups_ge": {str(k): sum(1 for s in sizes if s >= k) for k in (2, 3, 4, 6)},
        "frac_imgs_in_ge3": round(sum(s for s in sizes if s >= 3) / max(1, n_img), 4),
    }


def main():
    z = np.load(EMB, allow_pickle=False)
    P = np.asarray(z["pooled"], dtype=np.float32)  # (N,512)
    N = P.shape[0]
    P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-8)
    print(f"[emb] pooled {P.shape}", flush=True)

    thresholds = [0.95, 0.90, 0.85, 0.80]
    dsu = {t: DSU(N) for t in thresholds}
    chunk = 500
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        sims = P[s:e] @ P.T  # (b, N)
        for idx in range(e - s):
            row = sims[idx]
            # 只看 j>i，避免重复；阈值各自建边
            for t in thresholds:
                js = np.nonzero(row[s + idx + 1:] >= t)[0] + (s + idx + 1)
                for j in js:
                    dsu[t].union(s + idx, int(j))
        if s % 5000 == 0:
            print(f"  [sim] {s}/{N}", flush=True)

    result = {"source": "qwen15k text_emb pooled (CLIP ViT-L/14, 512-d)", "n": int(N),
              "method": "chunked cosine + union-find at threshold", "by_threshold": {}}
    for t in thresholds:
        roots = [dsu[t].find(i) for i in range(N)]
        result["by_threshold"][str(t)] = group_stats(roots)
        print(f"[t={t}] {json.dumps(result['by_threshold'][str(t)], ensure_ascii=False)}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[done] -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
