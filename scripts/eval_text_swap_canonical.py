"""P2 text-swap（canonical-only）评估：只把 shape 换成同 hue 的另一个 canonical shape。

避免 G0-a 中「shape+1 后 30/40 场景变成 counter」的混淆：
每 hue 有两个 canonical shape 候选项（canonical_pairs(2)），取另一个作为 swap 目标。
对每个 test_seen 场景，同一噪声 seed 生成 orig / shape-swap 两套图，SceneJudge 评：
- shape_acc_orig：orig 文本下双物体 shape 全对率
- shape_acc_swap_can：swap 文本下相对 swap 请求标签的 shape 全对率
- shape_keep_old：swap 文本下仍保持原 shape 的比例（越低越说明跟随文本）
- hue_acc_orig / hue_acc_swap：hue 是否保持（swap 不应改 hue）

用法:
  D:\\Pi\\.venv\\Scripts\\python.exe scripts\\eval_text_swap_canonical.py ^
    --ckpt runs\\gen_improve\\gen2_s0\\gen.pt ^
    --ae runs\\controlled_bench\\tokenizers\\128\\tvae\\tvae_ae.pt ^
    --out runs\\gen_improve\\evals\\text_swap_gen2.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\Pi")
import torch  # noqa: E402

from pi.data.multiobject import SceneJudge, render_text_mo  # noqa: E402
from pi.data.multiobject_v2 import canonical_pairs  # noqa: E402
from scripts.eval_multiobject_res import load_ae_models  # noqa: E402
from scripts.sample import decode, load_models, sample  # noqa: E402
from pi.utils.common import set_seed  # noqa: E402

PREP = r"D:\Pi\data\prepared"


def canonical_alt_shape(h: int, s: int) -> int | None:
    cand = sorted({sh for (hh, sh) in canonical_pairs(2) if hh == int(h)})
    if int(s) not in cand:
        return None
    others = [x for x in cand if x != int(s)]
    return int(others[0]) if others else None


def make_swap(labels: np.ndarray):
    out = np.array(labels, dtype=np.int64).copy()
    ok = np.zeros(len(out), dtype=bool)
    for i, row in enumerate(out):
        a = canonical_alt_shape(int(row[0]), int(row[1]))
        b = canonical_alt_shape(int(row[2]), int(row[3]))
        if a is not None and b is not None:
            out[i, 1] = a
            out[i, 3] = b
            ok[i] = True
    return out, ok


def metrics(judge, imgs, labels):
    sc = judge.score(imgs, labels)
    pr = sc["preds"]
    return {
        "both_acc": float(sc["both_acc"]),
        "shape_acc": float(((pr["left_shape"] == labels[:, 1]) &
                            (pr["right_shape"] == labels[:, 3])).mean()),
        "hue_acc": float(((pr["left_hue"] == labels[:, 0]) &
                          (pr["right_hue"] == labels[:, 2])).mean()),
        "left_shape_acc": float((pr["left_shape"] == labels[:, 1]).mean()),
        "right_shape_acc": float((pr["right_shape"] == labels[:, 3]).mean()),
    }


@torch.no_grad()
def gen(model, vocab, mu_s, sd_s, dev, labels, decode_fn, seed=0):
    texts = [render_text_mo(lab, 0.0, None) for lab in labels]
    z = sample(model, vocab, texts, mu_s, sd_s, dev, steps=60, cfg_scale=3.0, seed=seed)
    return decode_fn(z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--ae", default=None)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    set_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    imgs = np.load(os.path.join(PREP, "mo2_128_test_seen_imgs.npy"))
    labels = np.load(os.path.join(PREP, "mo2_128_test_seen_labels.npy")).astype(np.int64)
    swap_labels, ok = make_swap(labels)
    idx = np.where(ok)[0]
    labels = labels[idx]
    swap_labels = swap_labels[idx]
    print(f"canonical swap usable scenes: {len(idx)}/{len(ok)}")

    judge = SceneJudge(res=args.res)
    if args.ae:
        ae, model, vocab, mu_s, sd_s, dcfg, kind = load_ae_models(args.ckpt, args.ae, dev)
        decode_fn = lambda z: ae.decode(z).permute(0, 2, 3, 1).float().cpu().numpy()
    else:
        tok, model, vocab, mu_s, sd_s, dcfg = load_models(args.ckpt, args.tokenizer, dev)
        decode_fn = lambda z: decode(tok, z, args.res).permute(0, 2, 3, 1).float().cpu().numpy()

    orig = gen(model, vocab, mu_s, sd_s, dev, labels, decode_fn, seed=args.seed)
    swap = gen(model, vocab, mu_s, sd_s, dev, swap_labels, decode_fn, seed=args.seed)
    m_orig = metrics(judge, orig, labels)
    m_swap = metrics(judge, swap, swap_labels)
    # shape_keep_old：swap 文本下保持原 shape（不是请求的 swapped shape）
    sc = judge.score(swap, labels)
    pr = sc["preds"]
    keep_old = float(((pr["left_shape"] == labels[:, 1]) &
                      (pr["right_shape"] == labels[:, 3])).mean())
    out = {
        "meta": {"ckpt": os.path.abspath(args.ckpt), "ae": args.ae, "tokenizer": args.tokenizer,
                 "res": args.res, "seed": args.seed, "n_scenes": int(len(idx))},
        "orig": m_orig,
        "shape_swap_can": m_swap,
        "shape_keep_old": keep_old,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
