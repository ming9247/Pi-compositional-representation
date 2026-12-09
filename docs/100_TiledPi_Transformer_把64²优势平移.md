# 100 建设性验证：Tiled-π + Transformer —— 把 64² 的组合优势"平移"到 128²

> 日期：2026-12-02　｜　性质：**方法 PoC（本机，单 seed；筛查级）**
> 动机：docs/99 诊断出"π 优势 64²-local"的根因是**函数基元表征在 ≥128² 保真崩塌**（平滑解码丢高频，非 token/预算可修）。由此自然的修法是：**把大图切成若干个 64² 网格，每格都用"64² 工作尺度"的 π-T 编解码（保持保真），再用 transformer 跨格建模全局布局**——即让"保真窗口"始终停在 64²，token 预算随面积增长。
> 代码：`scripts/{make_crops,diag_tiled_recon,train_gen_tiled,eval_tiled}.py`。

---

## 0. 一句话结论

**可行，且效果显著**：128² 图切成 2×2 个 64² tile，每 tile 用**在 64² 裁剪块上训练的 π-T** 编码（32 基元/格，共 128 token），MMDiT transformer 跨 tile 生成——**G2 = 0.607（G1=1.000）**，几乎是它 **64² 时的 0.615**，而**单张 π-T 在 128² 只有 0.168**（T-VAE 0.441）。→ **"64²-local 的优势"不是不能用，而是"要先保证表征工作在 64² 尺度"；用铺图 + transformer 就能把它平移到高分辨率。**

---

## 1. 两步验证

### 1.1 第一步：铺图重建（表征级，证明"保真可恢复"）

把 128²/256² 图切成 64² 网格，逐格 encode→decode→拼回：

| 方案 | 128² PSNR | 128² roundtrip counter-shape | 256² roundtrip counter-shape |
|---|--:|--:|--:|
| 单张 π-T（原生 128²/256²） | 27.2 | **0.150** | —（tokenizer fail）|
| 铺图 + **复用** 64² tokenizer（naive） | 15.6 | 0.30 | 0.18 |
| **铺图 + 64² tokenizer（在裁剪块上重训）** | 23.9 | **0.850** | **1.000** |

- **naive 复用失败（15.6dB）**：64² tokenizer 是"整幅 2 物体+固定背景"专用，而切出来的是偏移裁剪、背景/位置都不对 → OOD。
- **在 64² 裁剪块上重训后成功**：roundtrip counter-shape **0.85（128²）/ 1.00（256²）**，远高于单张 π-T 的 0.15。→ **"保真窗口"确实能被铺图拉回。**（注：像素 PSNR 仍只有 ~24dB——铺图保住的是"物体形状可判级"，不是逐像素锐度；要更好 PSNR 可加 per-tile conv refiner。）

### 1.2 第二步：Tiled-π + Transformer 生成（128² 的 G2）

每 tile 32 基元 ×（2×2=4 格）= **128 个 token 的序列**；MMDiT（width256/depth8，11M）在所有 128 token 上做自注意力（**transformer 跨 tile 建模**）；flow-matching 22k 步；采样后逐格解码、拼回 128² 判级。

![tiled result](../runs/pi_transfer_diag/fig_tiled_result.png)

| 128² 表征/方法 | G1 | **G2** | counter-shape |
|---|--:|--:|--:|
| π-T 单张（原生 128²） | 0.93 | **0.168** | 0.15 |
| T-VAE（conv） | 1.00 | 0.441 | — |
| **Tiled-π + Transformer（本文）** | **1.00** | **0.607** | 0.61 |
| **Tiled-π + Transformer @256²（4×4=16 tile, 512 token）** | **1.00** | **0.675** | 0.68 |
| A2-CB（factorized occupancy×color） | 1.00 | 0.985 | — |
| 参考：π-T 64²（原生） | 1.00 | 0.615 | — |

![tiled scale](../runs/pi_transfer_diag/fig_tiled_scale.png)

- **铺图+transformer：G2 0.168 → 0.607（≈ 64² 的 0.615）**，且 G1=1.0，counter hue=1.0 / shape=0.61。
- **256² 更进一步：单张 π-T 连 tokenizer 都失败（roundtrip G1≈0.05），而铺图+transformer 仍 G1=1.0、G2=0.675**——比 128² 还略高，**方法可扩展**（512 token）。
- 说明：**单张 π-T 在 128² 失败，是"表征不在保真尺度"；一旦每格回到 64² 保真、token 预算随面积增长、transformer 负责跨格布局，组合能力就恢复到 64² 水平。** 这就把 docs/99 的"负结果"转成了一个**建设性、可扩展的架构**。

## 2. 与诊断的关系（闭环）

- docs/99：π-T 优势 64²-local = "平滑表征 64² 保真、≥128² 崩"，且**加 slot/频带/强解码器都救不回**。
- 本页：**"换"不是加容量，而是"换工作尺度"**——用铺图让每格停在 64² 保真区，transformer 补上跨格全局性 → 128² 的 G2 回到 64² 水平（0.607）。**这把"为什么失效"和"怎么修"闭环了。**
- 进一步：A2-CB（显式 occupancy×color 分解）在 128² 仍更高（0.985）。**"铺图×分解"是否叠加已实测（见 docs/101）：不叠加**——铺图会把 A2-CB 从 0.985 打到 **0.34**（crop/固定背景失配、per-tile 重建仅 21.8dB）。结论：**tiling 只救"高分辨率不保真的平滑表征(plain π-T)"，不救/反而伤"已保真的分解表征(A2-CB)"；二者不是正交可叠加的增益。**

## 3. 边界（诚实）
- 单训练 seed；128²/256² 均训了 Tiled transformer 生成器并评测（G2 0.607 / 0.675）；mo2 物体在 tile 内不跨界（2×2/4×4 友好），一般图像有**跨 tile 边界物体**问题（需重叠 tile / 跨格 attention 处理）。
- 铺图 PSNR ~24dB 偏低（逐像素锐度一般；判级看形状所以 G2 好）；per-tile conv refiner 可提升。
- 4 tile × 32 = 128 token；256² 会到 16×32=512 token，transformer 成本上升。

## 4. 产物
```
scripts/make_crops.py              # 从 128/256 训练图造 64² 裁剪块
scripts/diag_tiled_recon.py        # 铺图重建（-tok 指定 tokenizer）
scripts/train_gen_tiled.py         # Tiled-π transformer 生成器训练
scripts/eval_tiled.py              # 采样→逐格解码→拼回→G2
runs/pi_transfer_diag/{cropTok64, tiled_gen, tiled_gen/eval, tiled_recon_croptok.json}
runs/pi_transfer_diag/fig_tiled_result.png
```
