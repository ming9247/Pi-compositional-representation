"""扫描候选区域，找到最能解释 label[1]（墙色）和 label[2]（物体色）的提取方式。"""

import numpy as np

imgs = np.load(r"D:\Pi\data\prepared\img_100_0.npy").astype(np.float32) / 255
labs = np.load(r"D:\Pi\data\prepared\lab_100_0.npy")
N = len(imgs)


def modal(px, bins=8):
    if len(px) == 0:
        return np.zeros(3, np.float32)
    q = np.clip((px * (bins - 1)).round().astype(int), 0, bins - 1)
    keys = q[:, 0] * bins * bins + q[:, 1] * bins + q[:, 2]
    u, c = np.unique(keys, return_counts=True)
    return px[keys == u[c.argmax()]].mean(0)


def ratio(reg, col):
    groups = {}
    for i in range(N):
        groups.setdefault(int(labs[i, col]), []).append(reg[i])
    within = np.mean([np.array(v).std(0).mean() for v in groups.values()])
    total = reg.std(0).mean()
    return within / max(total, 1e-6)


print("== 候选区域 vs label[1]（墙色），ratio 越小越好 ==")
cands = [
    ("rows 13-20 full", 13, 20, 0, 64),
    ("rows 13-20 right", 13, 20, 48, 64),
    ("rows 13-26 right", 13, 26, 48, 64),
    ("rows 13-30 right", 13, 30, 52, 64),
    ("rows 13-40 right", 13, 40, 54, 64),
    ("rows 0-12 full", 0, 12, 0, 64),
    ("rows 13-22 center", 13, 22, 20, 44),
]
for name, y0, y1, x0, x1 in cands:
    reg = np.stack([modal(imgs[i, y0:y1, x0:x1].reshape(-1, 3)) for i in range(N)])
    print(f"  {name:22s} ratio(label1)={ratio(reg,1):.3f}  ratio(label0)={ratio(reg,0):.3f}")

print("\n== 物体色：中心区域里去掉地面色/墙色后的众数 vs label[2] ==")
floor_reg = np.stack([modal(imgs[i, 48:64].reshape(-1, 3)) for i in range(N)])
wall_reg = np.stack([modal(imgs[i, 13:22, 46:64].reshape(-1, 3)) for i in range(N)])


def obj_color(im, floor_c, wall_c):
    reg = im[18:56, 16:48].reshape(-1, 3)
    df = np.linalg.norm(reg - floor_c[None], axis=1)
    dw = np.linalg.norm(reg - wall_c[None], axis=1)
    keep = (df > 0.12) & (dw > 0.12)
    if keep.sum() < 10:
        return np.zeros(3, np.float32)
    return modal(reg[keep])


obj_reg = np.stack([obj_color(imgs[i], floor_reg[i], wall_reg[i]) for i in range(N)])
print(f"  object modal  ratio(label2)={ratio(obj_reg,2):.3f}  ratio(label0)={ratio(obj_reg,0):.3f}  ratio(label1)={ratio(obj_reg,1):.3f}")

print("\n== 地面色：底部区域众数 vs label[0] ==")
for name, y0, y1, x0, x1 in [("bot 48-64 full", 48, 64, 0, 64), ("bot 40-64 center", 40, 64, 16, 48)]:
    reg = np.stack([modal(imgs[i, y0:y1, x0:x1].reshape(-1, 3)) for i in range(N)])
    print(f"  {name:22s} ratio(label0)={ratio(reg,0):.3f}")
