"""在云端生成 F1 所需的 CLIP-L 文本嵌入（仅当 text_emb.npz 无法上传时使用）。

输出与本地 `runs/real/qwen15k/text_emb.npz` 相同的 keys；也可生成 sample_v3
需要的 caps npz。使用 transformers 的 openai/clip-vit-large-patch14（HF_ENDPOINT
默认 hf-mirror）。

用法（在 ~/pi 下）：
  python3 scripts/make_text_emb_remote.py text
  python3 scripts/make_text_emb_remote.py eval_caps
  python3 scripts/make_text_emb_remote.py c3_caps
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


def encode(caps, device="cuda", batch=128):
    clip = FrozenCLIPText(model_name=CLIP_MODEL, local_path=None, device=device)
    emb_parts, pool_parts, mask_parts = [], [], []
    for i in range(0, len(caps), batch):
        e, p, m = clip.encode(caps[i:i + batch])
        emb_parts.append(e.half().cpu().numpy())
        pool_parts.append(p.half().cpu().numpy())
        mask_parts.append(m.cpu().numpy().astype(bool))
        if i % (batch * 10) == 0:
            print(f"encoded {i}/{len(caps)}", flush=True)
    null_e, null_p, null_m = clip.encode([""])
    return (np.concatenate(emb_parts), np.concatenate(pool_parts), np.concatenate(mask_parts),
            null_e.half().cpu().numpy(), null_p.half().cpu().numpy(), null_m.cpu().numpy().astype(bool))


def save_npz(path, caps, emb, pooled, mask, null_e, null_p, null_m):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, caps=np.asarray(caps, dtype=object), emb=emb, pooled=pooled, mask=mask,
             null_emb=null_e, null_pooled=null_p, null_mask=null_m)
    print("saved", path, "caps", len(caps), "emb", emb.shape, os.path.getsize(path) / 1e6, "MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["text", "eval_caps", "c3_caps"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"

    if args.kind == "text":
        caps = json.load(open(os.path.join(ROOT, "runs/real/qwen15k/caps_v2.json"), encoding="utf-8"))
        out = os.path.join(ROOT, "runs/real/qwen15k/text_emb.npz")
    elif args.kind == "eval_caps":
        caps = json.load(open(os.path.join(ROOT, "runs/real/qwen15k/eval_caps_v2.json"), encoding="utf-8"))
        out = os.path.join(ROOT, "runs/upload/eval_caps_v2_emb.npz")
    else:
        caps = json.load(open(os.path.join(ROOT, "runs/f1_setgen/caps_c3_512.json"), encoding="utf-8"))
        out = os.path.join(ROOT, "runs/upload/caps_c3_512_emb.npz")
    print(f"[{args.kind}] {len(caps)} captions, device={dev}, model={CLIP_MODEL}", flush=True)
    emb, pooled, mask, ne, np_, nm = encode(caps, dev)
    save_npz(out, caps, emb, pooled, mask, ne, np_, nm)


if __name__ == "__main__":
    main()
