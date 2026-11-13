"""把 qwen15k 的随机 split 改成按 caption 分组的 prompt-disjoint split。

原因：Qwen-Image 的 diffusion_db 子集里存在少量重复 prompt（15k 中 88 组 / 109 条多余）。
随机切图会让同一 prompt 的不同生成图跨 split，val 就不是“未见 prompt”的真留出。
本脚本按 caption 完全相同分组，整组进同一 split，保持 12k/1.5k/1.5k。
"""
from __future__ import annotations

import collections
import json
import random
from pathlib import Path

P = Path(r"D:\Pi\runs\real\qwen15k")


def main():
    caps = json.loads((P / "caps_v2.json").read_text(encoding="utf-8"))
    n = len(caps)
    groups: dict[str, list[int]] = collections.defaultdict(list)
    for i, c in enumerate(caps):
        groups[c].append(i)
    items = [(c, ix) for c, ix in groups.items()]
    rng = random.Random(0)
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
    out = {"seed": 0, "n": n, "rule": "group by exact caption (prompt-disjoint), 8:1:1 floor"}
    for nm, ix in zip(names, splits):
        out[nm] = sorted(int(i) for i in ix)
    assert len(set(out["train"]) | set(out["val"]) | set(out["test"])) == n
    assert not (set(out["train"]) & set(out["val"]))
    assert not (set(out["train"]) & set(out["test"]))
    assert not (set(out["val"]) & set(out["test"]))
    (P / "split_v2.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")

    val_caps = [caps[i] for i in out["val"]]
    step = max(1, len(val_caps) // 32)
    (P / "eval_caps_v2.json").write_text(
        json.dumps(val_caps[::step][:32], ensure_ascii=False, indent=2), encoding="utf-8")

    cs = {nm: {caps[i] for i in out[nm]} for nm in names}
    report = json.loads((P / "dedup_report.json").read_text(encoding="utf-8"))
    report["split_rule"] = out["rule"]
    report["splits"] = {nm: len(out[nm]) for nm in names}
    report["caption_overlap"] = {
        "train_val": len(cs["train"] & cs["val"]),
        "train_test": len(cs["train"] & cs["test"]),
        "val_test": len(cs["val"] & cs["test"]),
    }
    report["caption_groups"] = {
        "n_groups": len(groups),
        "n_multi_image_groups": sum(1 for v in groups.values() if len(v) > 1),
        "max_group": max(len(v) for v in groups.values()),
    }
    (P / "dedup_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[resplit] n={n} sizes={[len(x) for x in splits]} caption_overlap={report['caption_overlap']}")


if __name__ == "__main__":
    main()
