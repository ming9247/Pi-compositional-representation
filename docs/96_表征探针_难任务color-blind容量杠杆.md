# 96 A 路线结果：mo2h 难任务上的"表征级探针"——color-blind 是"容量紧张时的效率杠杆"

> 日期：2026-12-02　｜　性质：**本机 PoC（单 tokenizer seed；表征级，不训生成器）**
> 承接：docs/95（E-C' 生成侧 G1 未过 → 转表征级绕开生成地板）。代码：`scripts/eval_hard_repr.py`。
> 目的：在难任务 mo2h（变布局+尺寸+干扰物 0.25，2400 train，64²）上，**不训生成器**、直接量各 tokenizer 的"表征能力"，干净地比 mask / lumnorm / leaky 与容量（32 vs 48 slots）。

---

## 0. 一句话结论

> ⚠️ **多-seed 复核（§6）已更正本节的"≈2×"**：控制数据（统一 2400 图）与种子（3 个）后，"2×"不成立——实为**仅 32-slot 有 ~+0.07 的小幅优势、48-slot 无且不稳**；原"2×"是早先 lumnorm 只用 600 图欠训练 + 单 seed 的假象。

**color-blind（mask）的价值是"容量紧张时的效率杠杆"，不是无条件必需**：在**32 slot（容量紧）**下，mask 对反规范形状的表征能力 ≈ lumnorm 的 **2 倍**（counter-shape **0.83 vs 0.45**；roundtrip G2 **0.55 vs 0.23**）；但**加到 48 slot（容量足）后三者拉平**（counter-shape 0.80–0.90）。这与 E-A/E-C（易任务饱和→mask 无关）、E-C'（难任务生成侧 mask 2× lumnorm）**三处方向一致**——**任务越难、容量越紧，color-blind 因子化越有用；容量/任务一宽松就被淹没。**（**注：以上"2×"已被 §6 多-seed 复核推翻，见 §6**）

---

## 1. 设置

- 数据 mo2hb：变布局(左右 cx/cy 抖动)+尺寸(6/7)+**干扰物 0.25**，2400 train / 300 val / 40 seen / 40 heldout，64²。HardJudge GT 校准 both_acc=1.000。
- Tokenizer：A2-CB（双 encoder），shape 输入 ∈ {mask(oracle), lumnorm(Y-norm), leaky(R,G)}；容量 ∈ {32 slot(=640维), 48 slot(=960维)}；各 6000 步。
- **表征探针（无生成器）**：encode→decode 后直接判级（HardJudge）：PSNR、occupancy S 的 IoU、roundtrip G1、roundtrip G2（counter 组合能否被忠实表示）、counter 物体 shape 保真。

## 2. 结果

![repr](../runs/ec_hardcal/fig_repr_probe.png)

| tokenizer | PSNR | S_IoU | rt_G1 | rt_G2 | **counter-shape** |
|---|--:|--:|--:|--:|--:|
| mask-48 | 23.6 | 0.803 | 0.750 | 0.800 | **0.900** |
| lumnorm-48 | 24.0 | 0.827 | 0.875 | 0.750 | 0.825 |
| leaky-48 | 24.9 | 0.844 | 0.850 | 0.775 | 0.800 |
| **mask-32** | 21.1 | 0.712 | 0.375 | **0.550** | **0.825** |
| **lumnorm-32** | 20.7 | 0.651 | 0.400 | **0.225** | **0.450** |

## 3. 三个读法

1. **容量紧(32)时，color-blind 明显更强**：mask counter-shape 0.825 / rt_G2 0.55 vs lumnorm 0.450 / 0.225。这是**干净的表征级证据**（不经生成器，无 G1 地板干扰），且与 E-C' 生成侧（32-slot hard：mask G2 0.29 vs lumnorm 0.16）同向。
2. **容量足(48)时差距消失**：mask 0.90 / lumnorm 0.825 / leaky 0.80。→ color-blind 不是"必须"，而是"省容量/提效率"——容量够就能用亮度甚至 R,G 补上。
3. **表征不是生成的瓶颈**：mask-48 的 rt_G2=0.80（表征能表示 counter 组合），但 generator G1 只有 0.21（docs/95）→ **难任务的生成地板卡在"生成器容量/数据/优化"，不是表征**。这正是我们转表征探针的原因，也说明"深耕生成侧难任务"需要先解决生成器能力。

## 4. 论文口径（本轮最干净的一条）

> **"color-blind 形状表征对组合泛化的收益是条件性的：在表征容量紧张（少 slot）或任务难（变布局+干扰物）时，它把留出组合（counter-shape）的可表征率从 ~0.45 提到 ~0.83（≈2×）；容量充足或任务简单时，该收益被淹没、甚至可用亮度/颜色替代。"**

这条把 E-A/E-C（饱和 null）、E-C'（生成侧信号但过难）、A（表征级信号）串成一个**一致的"何时 color-blind 有用"的刻画**，且不需要迈过生成地板。

**边界（诚实）**：单 tokenizer seed；40 test scenes；roundtrip 是 AE 自身 decode（非生成）；"rt_G2"=可表征率而非生成 G2。补 3–5 个 tokenizer seed 可加固。

## 5. 产物
```
scripts/eval_hard_repr.py                     # 表征探针（PSNR/S-IoU/roundtrip G1,G2/counter-shape）
runs/ec_hardcal/{mask,lumnorm,leaky}/tok/     # 48-slot 三变体
runs/ec_hard/{mask,lumnorm}/tok/              # 32-slot 两变体
runs/ec_hardcal/repr/repr_probe.json、fig_repr_probe.png
```

---

## 6. 多-seed 复核（更正 §0/§4 的"≈2×"）——重要

为排除单 seed 噪声，统一在 mo2hb（2400 图）上、每格训 **3 个 tokenizer seed**（{32,48 slot}×{mask,lumnorm}），再跑同一表征探针：

| cap | input | n | **counter-shape** mean[min,max] | **rt_G2** mean[min,max] |
|---|---|---|---|---|
| 32 | mask | 3 | **0.900 [0.875, 0.925]** | 0.850 [0.825, 0.875] |
| 32 | lumnorm | 3 | **0.825 [0.800, 0.850]** | 0.800 [0.775, 0.825] |
| 48 | mask | 3 | 0.775 [0.625, 0.900] | 0.683 [0.575, 0.800] |
| 48 | lumnorm | 3 | 0.817 [0.800, 0.825] | 0.708 [0.675, 0.750] |

![multi-seed](../runs/ec_hardcal_seed/fig_repr_seeds.png)

**更正后的结论**：
1. **"≈2×"不成立**。控制数据(2400)+种子后，32-slot 上 mask 仅比 lumnorm 高 **~0.07**（counter-shape 0.90 vs 0.825，范围刚好不相交；rt_G2 +0.05 勉强）；这是**小幅、容量依赖**的效应，不是 2 倍。
2. **48-slot 无优势、且 mask 不稳**（0.625–0.90，方差大）；lumnorm 0.817 更稳。
3. **根因**：之前 lumnorm-32 的 0.45 来自**只用 600 图欠训练**（PSNR 20.7 vs mo2hb 2400 图下 25+）；换成足量数据后 mask/lumnorm 基本拉平。→ 与 E-A/E-C（数据足就饱和、mask 无关）一致。

**这条线最终诚实的净结论**：
> 在固定背景的受控合成 systematicity 上，**显式形状/颜色因子化解码**即可近满分解组合泛化（E-A，G2≈0.98，且不依赖 mask）；**color-blind 只在"容量很小 + 难任务"时带来 ~+0.07 的边际表征收益，数据/容量一足即消失**——不是大杠杆。之前的"2×"信号是欠训练+单 seed 的假象。
> → **组合泛化在合成域没有"便宜的、稳健的、靠表征/color-blind 的大增益"可挖**；真正的边界是任务饱和/过难与真实域背景。**要再进一步，只能上真实图像（不同瓶颈）。**

**产物**：`runs/ec_hardcal_seed/repr/repr_probe.json`、`agg.json`、`fig_repr_seeds.png`。
