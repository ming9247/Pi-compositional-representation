"""第二轮：针对阴影与"墙色==地色"两种情况改进 oracle。"""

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
    return within / max(reg.std(0).mean(), 1e-6)


floor_c = np.stack([modal(imgs[i, 48:64].reshape(-1, 3)) for i in range(N)])

# --- 墙：地平线带里去掉与地面同色的像素 ---
print("== 墙：rows 13-20 内排除地面色 ==")
for name, y0, y1 in [("13-20", 13, 20), ("12-24", 12, 24), ("13-28", 13, 28)]:
    reg = np.stack([
        modal(imgs[i, y0:y1].reshape(-1, 3)[np.linalg.norm(imgs[i, y0:y1].reshape(-1, 3) - floor_c[i][None], axis=1) > 0.10])
        if (np.linalg.norm(imgs[i, y0:y1].reshape(-1, 3) - floor_c[i][None], axis=1) > 0.10).sum() > 20
        else floor_c[i]
        for i in range(N)])
    print(f"  rows {name:6s} ratio(label1)={ratio(reg,1):.3f}")

# --- 物体：中心区域里与地面/墙都不同的像素，取"离地面最远"的一部分 ---
print("\n== 物体：中心区按离地面距离分位取模态 ==")
for frac in (0.15, 0.25, 0.35, 0.5):
    reg = []
    for i in range(N):
        px = imgs[i, 16:56, 12:52].reshape(-1, 3)
        d = np.linalg.norm(px - floor_c[i][None], axis=1)
        thr = np.quantile(d, 1 - frac)
        sel = px[d >= thr]
        reg.append(modal(sel) if len(sel) > 5 else floor_c[i])
    reg = np.stack(reg)
    print(f"  top {frac:.0%} far-from-floor  ratio(label2)={ratio(reg,2):.3f}  ratio(label0)={ratio(reg,0):.3f}")

# --- 物体：只用上半部分（物体上半是受光的，颜色最接近真实色） ---
print("\n== 物体：中心区上半 + 排除地面色 ==")
for y0, y1 in [(18, 40), (20, 45), (22, 48)]:
    reg = []
    for i in range(N):
        px = imgs[i, y0:y1, 14:50].reshape(-1, 3)
        d = np.linalg.norm(px - floor_c[i][None], axis=1)
        sel = px[d > 0.12]
        reg.append(modal(sel) if len(sel) > 5 else floor_c[i])
    reg = np.stack(reg)
    print(f"  rows {y0}-{y1}  ratio(label2)={ratio(reg,2):.3f}  ratio(label0)={ratio(reg,0):.3f}")
