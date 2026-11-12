"""本地预计算 CLIP-L/14 文本嵌入（避免云端再下 CLIP）。
输出 npz：emb(N,77,768) fp16, pooled(N,768) fp16, mask(N,77) bool, null_emb, null_pooled, null_mask。
用法： python precompute_clip_emb.py --clip_dir D:\Pi\.cache\clip-vit-large-patch14 --caps D:\Pi\runs\real\guofeng2430\caps_v2.json --out D:\Pi\runs\real\guofeng2430\text_emb.npz
"""
import argparse, json, sys
import numpy as np
import torch
sys.path.insert(0, r"D:\Pi")
from pi.models.text_encoder_clip import FrozenCLIPText


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip_dir", default=r"D:\Pi\.cache\clip-vit-large-patch14")
    ap.add_argument("--caps", default=r"D:\Pi\runs\real\guofeng2430\caps_v2.json")
    ap.add_argument("--out", default=r"D:\Pi\runs\real\guofeng2430\text_emb.npz")
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()

    caps = json.load(open(args.caps, encoding="utf-8"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cliper = FrozenCLIPText(local_path=args.clip_dir, device=dev)
    print(f"[clip] width={cliper.width} n_caps={len(caps)} dev={dev}", flush=True)

    E, P, M = [], [], []
    for i in range(0, len(caps), args.batch):
        e, p, m = cliper.encode(caps[i:i + args.batch])
        E.append(e.half().cpu()); P.append(p.half().cpu()); M.append(m.cpu())
        if (i // args.batch) % 4 == 0:
            print(f"  {i}/{len(caps)}", flush=True)
    emb = torch.cat(E); pooled = torch.cat(P); mask = torch.cat(M)
    ne, npo, nm = cliper.encode([""])
    np.savez(args.out,
             emb=emb.numpy(), pooled=pooled.numpy(), mask=mask.numpy(),
             null_emb=ne.half().cpu().numpy(), null_pooled=npo.half().cpu().numpy(),
             null_mask=nm.cpu().numpy())
    print(f"[done] {tuple(emb.shape)} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
