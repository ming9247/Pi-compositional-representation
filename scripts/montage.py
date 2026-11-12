"""把 step80k_all 里三臂 seed0 的图拼成 4行(caption) × 3列(arm) 对比大图。"""
import os
from PIL import Image, ImageDraw

D = r"D:\Pi\runs\compare\step80k_all"
arms = ["pi", "dit", "mmdit"]
caps = [
    "c0 forest woman",
    "c1 couple by window",
    "c2 woman + dragon",
    "c3 couple hugging",
]
seed = 0
imgs = {}
for a in arms:
    row = []
    for ci in range(4):
        p = os.path.join(D, "%s_c%d_%02d.png" % (a, ci, seed))
        row.append(Image.open(p).convert("RGB"))
    imgs[a] = row

W, H = imgs[arms[0]][0].size
lab = 20
top = 22
out = Image.new("RGB", (len(arms) * W, top + 4 * (H + lab)), (255, 255, 255))
d = ImageDraw.Draw(out)
for c, a in enumerate(arms):
    d.text((c * W + 6, 5), a, fill=(0, 0, 0))
for r in range(4):
    y = top + r * (H + lab)
    d.text((4, y + 3), caps[r], fill=(0, 0, 0))
    for c, a in enumerate(arms):
        out.paste(imgs[a][r], (c * W, y + lab))
p = os.path.join(D, "compare_4cap_3arm_seed0.png")
out.save(p)
print("saved", p, out.size)
