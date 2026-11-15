"""生成 Phase C 云端采样所需的预计算文本嵌入（本机 ComfyUI python）。

输出到 runs/upload/：
  eval_caps_v2_emb.npz     # 32 条 C2 caption
  caps_c3_512_emb.npz      # 512 条 G 阶段 caption（val[256:768] 顺序）
  test_caps_32.json        # test[:32] caption，CFG 选择用
  test_caps_32_emb.npz     # test[:32] caption 的 CLIP 文本嵌入

用法：
  D:\\ComfyUI-aki-v1.4\\ComfyUI-aki-v1.4\\python\\python.exe scripts\\make_f1_caps_npz.py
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

CLIP_LOCAL = r"D:\Pi\.cache\clip-vit-large-patch14"
DEFAULT_OUT = os.path.join(ROOT, "runs", "upload")


def encode(caps, device):
    clip = FrozenCLIPText(local_path=CLIP_LOCAL, device=str(device))
    emb, pooled, mask = clip.encode(caps)
    return (emb.detach().float().cpu().numpy(),
            pooled.detach().float().cpu().numpy(),
            mask.detach().cpu().numpy().astype(bool))


def save_npz(path, caps, emb, pooled, mask):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, caps=np.asarray(caps, dtype=object), emb=emb, pooled=pooled, mask=mask)
    print(f"saved {path}: {len(caps)} captions, emb={emb.shape}, {os.path.getsize(path)/1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    dev = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    caps_full = json.load(open(os.path.join(ROOT, "runs/real/qwen15k/caps_v2.json"), encoding="utf-8"))
    split = json.load(open(os.path.join(ROOT, "runs/real/qwen15k/split_v2.json"), encoding="utf-8"))
    eval_caps = json.load(open(os.path.join(ROOT, "runs/real/qwen15k/eval_caps_v2.json"), encoding="utf-8"))
    c3_caps = json.load(open(os.path.join(ROOT, "runs/f1_setgen/caps_c3_512.json"), encoding="utf-8"))
    test_caps = [caps_full[int(i)] for i in split["test"][:32]]

    for name, caps in [("eval_caps_v2_emb.npz", eval_caps),
                       ("caps_c3_512_emb.npz", c3_caps),
                       ("test_caps_32_emb.npz", test_caps)]:
        emb, pooled, mask = encode(caps, dev)
        save_npz(os.path.join(args.out_dir, name), caps, emb, pooled, mask)

    with open(os.path.join(args.out_dir, "test_caps_32.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(test_caps, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("saved", os.path.join(args.out_dir, "test_caps_32.json"))


if __name__ == "__main__":
    main()
