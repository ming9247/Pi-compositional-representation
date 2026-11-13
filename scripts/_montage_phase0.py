"""拼一张 10k 生成对比图：行=臂，列=seed（caption0，CFG2.0）。"""
import os
from PIL import Image, ImageDraw

ROOT = r"D:\Pi\runs\_phase0\gen2_cfg20"
arms = ["pi_base", "pi_op", "pi_pos_op", "dit_ref"]
seeds = [0, 1, 2, 3]
W = H = 256
lab = 20
out = Image.new("RGB", (len(seeds) * W, len(arms) * (H + lab)), (255, 255, 255))
d = ImageDraw.Draw(out)
for r, a in enumerate(arms):
    y = r * (H + lab)
    d.text((4, y + 4), f"{a} (caption0, CFG2.0)", fill=(0, 0, 0))
    for c, s in enumerate(seeds):
        p = os.path.join(ROOT, a, f"{a}_c0_s{s}.png")
        if os.path.exists(p):
            out.paste(Image.open(p).convert("RGB"), (c * W, y + lab))
out.save(r"D:\Pi\docs\assets\44_phase0_gen_compare.png")
print("saved 44_phase0_gen_compare.png", out.size)
