# 106 · 路线 B 验证：全局（非切格）表示 —— 重建 cliff vs 组合泛化

> 承接 docs/104/105。用户"整图 = 一个函数 π（子函数=网格子区间，套娃）"的方向 → **路线 B：不做切格，
> 让表示在全局坐标系里、配高频/因子化解码器**。目标：先确认全局 128² 重建能破平滑 π 的 27dB cliff，再看生成 G2。
>
> 结论提前：**"全局 + 高频 conv"能破重建 cliff，但破不了组合泛化；真正撬动 G2 的是"因子化(occupancy×color)"。**
> 且这条证据来自**已有的受控基准**（同任务 mo2_128、同生成器架构、同 22000 步、5 seeds、同 judge）——不是新造轮子。
> 受控合成、单数据集，方向性结论，不作 SOTA 声明。

---

## 1. 判据表（128²，全局/非切格，同任务同口径）

重建 PSNR 由 `scripts/diag_routeB_recon.py` 现算（mo2_128 val, n=48）；G1/G2 来自
`runs/controlled_bench/summary_128.json`（pi_t/patch/tvae, 5 seeds）与 `runs/pi_adapt`+`runs/shape_source`
（原生 128 A2-CB, 同 `eval_multiobject_res.py` 口径, 5 seeds）。

| 表示（128² 全局） | 类型 | 重建 PSNR | HF-err | G1 | **G2 (held-out)** |
|---|---|---|---|---|---|
| pi_t（平滑 π, 32 槽） | 函数基元（光滑坐标解码） | 27.05 | 0.160 | 0.933 | **0.168** |
| patch（conv AE 8×8） | 全局高频卷积 | 45.36 | 0.011 | 1.000 | **0.022** |
| tvae（conv VAE 8×8） | 全局高频卷积 | 45.63 | 0.011 | 1.000 | **0.441** |
| **A2-CB（因子化 occ×color, 原生128）** | 全局因子化 | 37.53 | 0.020 | 1.000 | **0.985** |

（A2-CB：pi_adapt/piG0 5 seeds G2 = 1.00/0.975/0.975/0.975/1.00（mean 0.985）；shape_source 非 oracle 的 lumnorm 也 G2=1.0、leaky 0.975；mask 为 oracle=1.0。）

![fidelity vs G2](D:/Pi/runs/griddecode_diag/routeB_fidelity_vs_G2.png)

---

## 2. 两条硬结论

**(1) 重建 cliff 与"是否高频/卷积"强相关，与"是否因子化"无关。**
- 平滑 π（32 槽光滑坐标解码）27dB → 撞 cliff；
- 换成全局 conv（patch/tvae）→ **45dB**，cliff 直接破；
- 因子化 A2-CB 也有 37.5dB（破 cliff，虽不如纯 conv 高）。

→ **"整图一个全局函数 + 高频解码器"在保真上完全可行，27dB cliff 是可破的。**（这回答了路线 B 的第一步）

**(2) 但重建保真 ≠ 组合泛化；撬动 G2 的是"因子化"，不是保真、也不是 conv。**
- 45dB 的 patch G2 只有 **0.022**（比 27dB 的 π 还差）；tvae 0.441；
- **重建更低（37.5dB）的 A2-CB，G2 却 ≈0.99**。
- 散点图（上）清楚显示：横轴保真、纵轴 G2 **不相关**；A2-CB 单独落在"低一点保真、极高 G2"的左上角。

→ **组合泛化的杠杆是"把形状(occupancy)与颜色(color)因子化"**（可独立操作 → 反组合可重组），
  而不是"把图像重建得更清晰"。纯 conv/高频只是把整图背得更像，**没有任何可重组的因子结构** → held-out 反组合必崩。

---

## 3. 对"套娃 / 整图一个函数"的落地含义

- 用户直觉"整图 = 一个全局函数，不做逐格裁剪"**方向正确**：它天然避开 docs/105 的"逐格 crop 容量坍缩 + 接缝"；
- 但"一个函数"不能是**单块**的（单块光滑 π 27dB cliff；单块 conv 45dB 却 G2≈0）；
- **必须是一个"因子化的全局函数"**：整图一个全局帧里，用 occupancy×color 因子去表示（= A2-CB，π-native 因子化 tokenizer）。
  它同时满足：① 全局无接缝；② 破重建 cliff（37.5dB）；③ **G2≈0.99 @128、≈1.0 @256（原生尺度，非切格）**。
- 换句话说：**路线 B 的正确形态 = "全局因子化表示"，不是"全局 conv"、也不是"全局单块 π"。**

### 与切格(tiled)路线对照（同一 G2 口径）

| 方案 | 128² G2 | 说明 |
|---|---|---|
| 全局平滑 π（pi_t） | 0.168 | cliff + 无因子 |
| 全局 conv（patch/tvae） | 0.022 / 0.441 | 破 cliff 但无因子 |
| 切格 π（tiled cropTok64） | 0.607 | 折中（代价：接缝 + per-tile 容量） |
| **全局因子化 A2-CB** | **0.985 / 1.0** | 全局 + 因子化，最优 |

→ G2 排序：**素因子化的全局 A2-CB ≫ 切格 π > tvae > π > patch**。**因子化 >> 切格 >> 单纯高频。**

---

## 4. 复现

```powershell
$py = 'D:\Pi\.venv\Scripts\python.exe'
# 重建 PSNR（本 doc 表 1 前四行的 recon 列）
& $py scripts\diag_routeB_recon.py
# 保真 vs G2 散点
& $py scripts\plot_routeB.py
# G1/G2 原始来源（受控基准，5 seeds；已有结果直接读）：
#   runs\controlled_bench\summary_128.json          (pi_t/patch/tvae)
#   runs\pi_adapt\evals\piG0_s{0..4}\eval.json      (原生128 A2-CB)
#   runs\shape_source\summary_shape_source.json     (A2-CB 各 shape_source)
```
产物：`runs/griddecode_diag/routeB_recon_128.json`, `runs/griddecode_diag/routeB_fidelity_vs_G2.png`。

---

## 5. 下一步（若要继续推进路线 B）
1. **把"全局因子化 A2-CB"作为主表示**：它在 128/256、生成/重建、oracle/非oracle(lumnorm) 上都成立，是真正的可扩展杠杆。
2. **规模化与稳健性**：接真实/更复杂数据、更高分辨率（512²）验证 A2-CB 是否仍保 G2（当前仅受控合成）。
3. **与采样器解耦**：既然表示层已把"形状/颜色"因子化，采样器只需在因子空间做条件组合 → 天然利于组合泛化（这是相对"解码端修补"的根本区别：**结构在表示里，不在后处理里**）。
