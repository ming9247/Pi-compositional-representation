"""诊断：哪个 label 列对应图像的哪个区域。"""

import numpy as np

imgs = np.load(r"D:\Pi\data\prepared\img_100_0.npy").astype(np.float32) / 255
labs = np.load(r"D:\Pi\data\prepared\lab_100_0.npy")
N = len(imgs)

regions = {
    "rows 0-12 (top)": imgs[:, :12].reshape(N, -1, 3).mean(1),
    "rows 14-20": imgs[:, 14:20].reshape(N, -1, 3).mean(1),
    "rows 25-40 (mid)": imgs[:, 25:40].reshape(N, -1, 3).mean(1),
    "rows 55-64 (bot)": imgs[:, 55:64].reshape(N, -1, 3).mean(1),
}

for name, reg in regions.items():
    print(f"{name:20s} std across images = {np.round(reg.std(0), 4)}")

print("\n组内标准差（越小说明该 label 列解释该区域的颜色）：")
for name, reg in regions.items():
    for c in range(6):
        groups = {}
        for i in range(N):
            groups.setdefault(int(labs[i, c]), []).append(reg[i])
        within = np.mean([np.array(v).std(0).mean() for v in groups.values()])
        total = reg.std(0).mean()
        print(f"  {name:20s} label[{c}]  within={within:.4f}  (total {total:.4f}, ratio {within/max(total,1e-6):.2f})")

print("\nlabel 取值分布（第 0 列应最慢变化）：")
for c in range(6):
    u = np.unique(labs[:, c])
    print(f"  label[{c}]: {len(u)} 个取值, 首个图像={labs[0,c]}, 第 50 个={labs[50,c]}, 末个={labs[-1,c]}")
