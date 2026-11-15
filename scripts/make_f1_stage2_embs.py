"""生成 F1 Phase C 需要的 caption 文本嵌入（云端，CLIP-L 已缓存）。

一次性产出全部三组，每组都含 null 条件（CFG>1.0 需要）：
  eval_caps_v2_emb.npz  (32 caption, C2 用)
  caps_c3_512_emb.npz   (512 caption, G 阶段用)
  test_caps_32_emb.npz  (32 caption, CFG 选择用, test split)

与 scripts/make_f1_caps_npz.py 本地产物结构一致，额外带 null_emb/null_pooled/null_mask。
用法（~/pi 下）：
  python3 scripts/make_f1_stage2_embs.py --out-dir runs/upload
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pi.models.text_encoder_clip import FrozenCLIPText  # noqa: E402

CLIP_MODEL = os.environ.get("PI_CLIP_MODEL", "openai/clip-vit-large-patch14")


def encode_all(caps, device="cuda", batch=64):
    clip = FrozenCLIPText(model_name=CLIP_MODEL, local_path=None, device=device)
    embs, pools, masks = [], [], []
    for i in range(0, len(caps), batch):
        e, p, m = clip.encode(caps[i:i + batch])
        embs.append(e.half().cpu().numpy())
        pools.append(p.half().cpu().numpy())
        masks.append(m.cpu().numpy().astype(bool))
        if i % (batch * 5) == 0:
            print(f"  encoded {i}/{len(caps)}", flush=True)
    ne, np_, nm = clip.encode([""])
    return (np.concatenate(embs), np.concatenate(pools), np.concatenate(masks),
            ne.half().cpu().numpy(), np_.half().cpu().numpy(), nm.cpu().numpy().astype(bool))


def save(path, caps, emb, pooled, mask, ne, np_, nm):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, caps=np.asarray(caps, dtype=object), emb=emb, pooled=pooled, mask=mask,
             null_emb=ne, null_pooled=np_, null_mask=nm)
    print(f"saved {path} caps={len(caps)} emb={emb.shape} {os.path.getsize(path)/1e6:.1f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "runs", "upload"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"

    jobs = [
        ("eval_caps_v2_emb.npz", os.path.join(ROOT, "runs/real/qwen15k/eval_caps_v2.json")),
        ("caps_c3_512_emb.npz", os.path.join(ROOT, "runs/f1_setgen/caps_c3_512.json")),
        ("test_caps_32_emb.npz", os.path.join(ROOT, "runs/upload/test_caps_32.json")),
    ]
    for name, src in jobs:
        caps = json.load(open(src, encoding="utf-8"))
        print(f"[{name}] {len(caps)} captions, device={dev}", flush=True)
        emb, pooled, mask, ne, np_, nm = encode_all(caps, dev)
        save(os.path.join(args.out_dir, name), caps, emb, pooled, mask, ne, np_, nm)


if __name__ == "__main__":
    main()
