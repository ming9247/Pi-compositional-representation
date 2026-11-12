"""快速可视化：加载一个 v4 生成器，采样若干 G1/G2 场景，存 [生成图 | 文本/真值/预测] 网格。
用于人工核对判级框是否被生成伪影影响（R6），不产出正式指标。
用法: & $py scripts\\_v4_peek.py --task c2 --prefix c2 --ckpt runs/gen_c2_pi_s0 --out runs/task2v4/peek_c2_pi_s0.png
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject_v4 import NObjectJudge, render_text_task
from scripts.eval_v4 import load_gen, gen_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True); ap.add_argument("--prefix", required=True)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prep", default=r"D:\Pi\data\prepared")
    args = ap.parse_args()
    from pi.utils.common import device
    dev = device()
    gen = load_gen(os.path.join(args.ckpt, "gen.pt"), dev)
    p = args.prefix
    seen_lab = np.load(os.path.join(args.prep, f"{p}_test_seen_labels.npy"))
    ho_lab = np.load(os.path.join(args.prep, f"{p}_test_heldout_labels.npy"))
    which = np.load(os.path.join(args.prep, f"{p}_test_heldout_which.npy"))
    judge = NObjectJudge(args.task)
    from PIL import Image, ImageDraw
    rows = []
    for tag, lab, wh in (("G2", ho_lab, which), ("G1", seen_lab, None)):
        imgs = gen_all(gen, args.task, lab[:args.n], [args.seed], 60, 3.0)[0]
        pr = judge.judge(imgs)
        n_obj = lab.shape[1] // 2
        for i in range(min(args.n, len(imgs))):
            ok = all(int(pr[f"o{j}_hue"][i]) == int(lab[i, 2*j]) and
                     int(pr[f"o{j}_shape"][i]) == int(lab[i, 2*j+1]) for j in range(n_obj))
            pred = " ".join(f"({int(pr[f'o{j}_hue'][i])},{int(pr[f'o{j}_shape'][i])})" for j in range(n_obj))
            true_s = " ".join(f"({int(lab[i,2*j])},{int(lab[i,2*j+1])})" for j in range(n_obj))
            wtag = "" if wh is None else f" cnt={int(wh[i])}"
            txt = f"{tag}[{i}]{wtag} {'OK' if ok else 'X'} true={true_s} pred={pred} | {render_text_task(args.task, lab[i])}"
            rows.append((txt, (np.clip(imgs[i], 0, 1) * 255).astype(np.uint8)))
    cell, pad, tw = 96, 6, 620
    canvas = Image.new("RGB", (cell + pad + tw, len(rows) * (cell + pad)), (255, 255, 255))
    dr = ImageDraw.Draw(canvas)
    for r, (label, im) in enumerate(rows):
        y = r * (cell + pad)
        canvas.paste(Image.fromarray(im).resize((cell, cell), Image.NEAREST), (0, y))
        dr.text((cell + pad + 2, y + cell // 2 - 5), label, fill=(0, 0, 0))
    canvas.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
