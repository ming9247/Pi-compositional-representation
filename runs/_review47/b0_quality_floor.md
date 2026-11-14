# B0 生成质量地板（qwen15k 20k）

## 协议

- 模型：π = `runs/_qwen15k/abl20_p1_o1_g1/model_best.pt`（arm=pi_v2a, step=20000）；DiT_ref = `runs/_qwen15k/scan_dit_ref_20k/model_best.pt`（arm=dit, step=20000）。
- 采样：`runs/real/qwen15k/eval_caps_v2.json` 的 32 条 caption × seeds 0,1,2,3 × 40 步，CFG=1.0，`--n 1`，`scripts/sample_v3.py --save_latents`；每臂 128 图（PNG 256×256）。
- 指标定义（docs/47 §4.2）：R = 跨 caption 的 latent RMS 中位 / 同 caption 换 seed 的 latent RMS 中位。
- 产物校验：`pi/latents.npy`、`dit/latents.npy` 均为 `(128, 64, 64)` float32；`meta.json` 各 128 条（32 caption × 4 seed）；每臂 128 张图 + `grid.png`（1024×8192）。

## 结果

| 臂 | R | same-caption seed RMS 中位 | cross-caption RMS 中位 | verdict | 视觉判断 |
|---|---:|---:|---:|---|---|
| π（pi_v2a 20k） | **0.1240** | 1.2326 | 0.1529 | **FAIL** | 0/128 可辨认物体/场景（0%）；全为抽象纹理/色块 |
| DiT_ref（20k） | **0.1571** | 1.2266 | 0.1927 | **FAIL** | 0/128 可辨认物体/场景（0%）；全为抽象纹理/色块 |

- 同 caption 换 seed RMS：π n=192，p10/中位/p90 = 1.1640 / 1.2326 / 1.2988，范围 1.1136–1.3323；DiT n=192，p10/中位/p90 = 1.1526 / 1.2266 / 1.2986，范围 1.0821–1.3539。
- 跨 caption RMS（同 seed 两两）：π n=1984，p10/中位/p90 = 0.1122 / 0.1529 / 0.2118；DiT n=1984，p10/中位/p90 = 0.1409 / 0.1927 / 0.2625。
- 稳健性复核：按 docs/47 的“逐 caption 求跨 caption 均值 / 同 caption 4-seed 均值，再对 caption 取中位”口径，R = **0.1255（π）/ 0.1586（DiT）**，与脚本的汇总中位口径一致，均远低于 0.30。
- 辅助看图指标：直接在 256×256 像素上算 RMS，同 caption 换 seed 中位 0.3457（π）/ 0.3629（DiT），跨 caption 中位 0.0666 / 0.0852，比值 0.193 / 0.235，同样远小于 1。

## 盲看（视觉检查）

- 已查看 `runs/_review47/b0_gen/pi/grid.png` 与 `dit/grid.png`（各 1024×8192，输出为行=caption、列=seed）。为避免超长图被压缩，已用 PIL 裁成每臂 8 张 1024×1024（4 caption × 4 seed）小块：`pi_tile_c00-03.png` … `pi_tile_c28-31.png`、`dit_tile_c00-03.png` … `dit_tile_c28-31.png`，均在 `runs/_review47/b0_gen/` 下。
- **可辨认物体/场景的粗略比例：π 0/128（0%），DiT 0/128（0%）**。所有图都是抽象的色彩斑块/纹理马赛克，无法对应 caption 中的任何目标（如“酒吧里的男人”“孔雀”“森林蘑菇”“米妮与唐老鸭”等均不可辨）；两张网格里没有任何一张达到“能认出是某物体或场景”的标准。
- 结构观察：同一列（同一 seed）在不同 caption 间几乎是同一幅纹理的不同相位/调色，换 caption 只带来很小的局部变化；不同 seed（列）之间反而有明显的整体色调差异。说明输出主要由 seed/无条件先验主导，文本条件在像素层面几乎不可见，与 R≈0.12–0.16 一致。

## 判定

按 docs/47 §4.2 质量地板门：

- π：R = 0.1240 < 0.30，且盲看 100% 不可辨认（>50%）→ **FAIL**。
- DiT_ref：R = 0.1571 < 0.30，且盲看 100% 不可辨认（>50%）→ **FAIL**。

**结论：B0 FAIL——20k 生成侧仍为抽象纹理，未达到“可评测”质量地板。** 按 docs/47，记录“20k 生成侧不可评测”，B-full（512 图 CMMD/CLIP）与 E1 不做；该结论只 gate 生成侧，C/A 的 val 轴裁决不受影响、仍可继续。

原始数值见 `runs/_review47/b0_quality_floor.json`；采样日志见 `runs/_review47/b0_gen/sample.log`。
