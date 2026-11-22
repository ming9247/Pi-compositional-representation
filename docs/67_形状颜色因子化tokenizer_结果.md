# 67 形状/颜色因子化 tokenizer 结果（P1：T1/T2/T3）

> 日期：2026-11-21　｜　状态：**T1/T2/T3 完成；verdict = P1_PASS（A3 S-mask）；T3 1-seed 信号 G2=0.900**
> 预注册：[docs/66_形状颜色因子化tokenizer_预注册_v1.md](66_形状颜色因子化tokenizer_预注册_v1.md)
> 上游：[docs/65 计划 v1](65_形状颜色因子化与生成器改造_计划_v1.md)、[docs/64 受控合成图像基准结果](64_受控合成图像基准_结果.md)
> 成本：0 云成本；本机 RTX 4060 Laptop 8GB。
> 约束：不改变 docs/64 的 `TRANSFER-FAIL` / `TOKENIZER-FAIL` 结论；不启动 Step 1R / Step 2 / 云端训练。

---

## 0. 一句话结论

**在 128²、640 维预算下，hybrid 因子化 tokenizer（A3：shape conv VAE 8×8×8=512 + color field 4×4×8=128，S-mask 输入）把 tokenizer heldout roundtrip G1 从 π-T 的 0.165 提到 0.915，首次过 `heldout≥0.90` 硬门；swap shape=0.90 / color=1.00 也过门。T3 用当前 MMDiT-Micro 1 seed × 22k 得到 G2=0.900（A0 π-T 0.168 / T-VAE 0.441）。π-native A2 与 decoder-only A1 均未过门。**

---

## 1. 执行摘要

| 项 | 结果 |
|---|---|
| 数据 | mo2_128 train 600 / val 80 / test_seen 40 / test_heldout 40；新增 **token-heldout 200 个唯一 counterfactual 场景**（render_seed=20261121，与四个现有 split 的 label/image 交集均为 0） |
| Judge | SceneJudge(res=128) 真值校准 n=240，both_acc=1.000（≥0.99 PASS） |
| T1 | S-raw / S-norm / S-mask 三个 hybrid tokenizer 各 10,000 步、seed 0 |
| T2 | A0（6k 官方）/ A0-10k（步数控制）/ A1 / A2 / A3(=S-mask) / A4(T-VAE) |
| **T2 verdict** | **FACTORIZATION_PASS**（唯一新过门臂：**A3 S-mask**；A4 为参考 baseline） |
| 训练 | 全部无 NaN/OOM；6 个新 tokenizer 的 val PSNR 见 §3 |

---

## 2. T1：shape 输入消融（A3 hybrid 结构固定）

| 臂 | shape 输入 | val PSNR | heldout roundtrip G1 | hue probe 泄漏（heldout，L/R 平均） | mask IoU（heldout） | swap shape / color |
|---|---|---:|---:|---:|---:|---|
| S-raw | RGB→luminance | 45.26 dB | **0.845** | 0.405（左 0.405 / 右 0.395） | 0.957 | 0.875 / 1.000 |
| S-norm | 逐图亮度 min-max | 45.27 dB | **0.820** | 0.385（左 0.385 / 右 0.365） | 0.969 | 0.875 / 1.000 |
| **S-mask** | **前景 mask + edge（2 通道）** | **45.22 dB** | **0.915** | **0.085（左 0.085 / 右 0.085）** | **1.000** | **0.900 / 1.000** |

**判读**：

- **S-mask 明显最好**：heldout roundtrip 0.915（唯一 ≥0.90），swap shape 0.90；shape latent 对 hue 的线性 probe 只有 0.085（接近 10 类机会水平 0.10），基本 color-blind。
- S-raw / S-norm 的 shape latent 仍能线性读出 hue（0.405 / 0.385），说明「灰度=形状」不成立：亮度和颜色相关，形状分支会泄漏颜色信息；S-norm 没有解决（只把逐图全局亮度归一化，未去掉 hue 的亮度差）。
- 按 docs/66 §3.1 的 0.10 绝对差规则：`S-raw − max(S-norm,S-mask)=0.020 < 0.10`，形式上「泄漏显著」不成立；但 S-mask 与两个灰度档的差距（0.32）在方向和量级上都清楚，且 S-mask 是唯一过 heldout 门的输入。**T1 选择规则（heldout 最高）选 S-mask。**
- 合成域限制：S-mask 使用已知固定背景做前景提取，真实图像阶段不可直接使用；这条限制写入结论边界。

---

## 3. T2：tokenizer 架构消融（128²，总 latent=640）

### 3.1 主表

| 臂 | 结构 | 总 latent | params | seen G1 | heldout G1 | swap shape | swap color | hue probe (heldout) | mask IoU (heldout) | PASS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| A0 π-T（6k 官方） | 32×(μ2+σ2+h16) | 640 | 2.20M | 0.950 | 0.165 | — | — | 1.000 | — | no |
| A0-10k（步数控制） | 同上，10,000 步 | 640 | 2.20M | 1.000 | 0.215 | — | — | 0.970 | — | no |
| A1 | π-T + 强 decoder（w384/d5+conv refiner） | 640 | 2.96M | 0.350 | 0.030 | — | — | 0.870 | — | no（TRAIN-FAIL） |
| A2 | π-native factorized（h_s8+h_c8） | 640 | 2.13M | 1.000 | 0.155 | 0.975 | 1.000 | 0.745 | 0.866 | no |
| A3 S-raw | hybrid，shape=raw | 640 | 2.29M | 1.000 | 0.845 | 0.875 | 1.000 | 0.405 | 0.957 | no |
| A3 S-norm | hybrid，shape=norm | 640 | 2.29M | 1.000 | 0.820 | 0.875 | 1.000 | 0.385 | 0.969 | no |
| **A3 S-mask** | **hybrid，shape=mask+edge** | **640** | **2.29M** | **1.000** | **0.915** | **0.900** | **1.000** | **0.085** | **1.000** | **YES** |
| A4 T-VAE | 8×8×10 | 640 | 2.52M | 1.000 | 1.000 | — | — | 0.955 | — | YES（参考） |

> A0 官方 6k 与 A0-10k 的差异说明：**步数不是 heldout 失败的原因**（6k 0.165 → 10k 0.215，仍远低于 0.90）。A0-10k 的 val PSNR 43.58 dB 也说明重建能力不是瓶颈；失败集中在 counter 组合的形状泛化。

### 3.2 判读（按 docs/66 §6）

- **A3 S-mask 过门**：seen 1.000、heldout 0.915、swap shape 0.900、swap color 1.000，总 latent 640，无 TRAIN-FAIL，参数量 2.29M（vs A0 +4.0%，在 ±10% 内）。
- **A2 π-native split 未过门**：swap 指标很好（0.975/1.000），说明 slot 级 shape/color 交换机制有效；但 heldout roundtrip 仅 0.155，和 π-T 近似——共享 RGB encoder 的 h_s 学到的主要是 seen 组合的 occupancy，没有真正 color-blind 的 shape 泛化。hue probe heldout 0.745 也说明 shape latent 仍泄漏颜色。**A2 不能作为 P1 winner。**
- **A1 不可解释为「decoder 容量不足」的干净证据**：A1 的 val PSNR 21.84 dB、seen roundtrip 0.350，明显低于 A0（43.58 / 1.000）；训练 loss 虽降至 0.0385，但重建出现严重 ghosting（`runs/factorization/tokenizers/a1/recon_grid.png`）。这是 A1 强 decoder 实现/优化失败（过拟合/refiner 不稳定），不是「decoder 容量足够」的证据。已在 deviation log D5 记录为 **A1 实现失败**（未触发正式 collapse 定义，但 roundtrip 不成立），不进入进一步判读；A1 的失败不改变 A2/A3 的结论。
- **A3 S-mask vs A3 S-raw/S-norm**：三者重建 PSNR 几乎相同（45.2 dB），但 S-mask 的 heldout 形状泛化显著更好、颜色泄漏接近 0。**T1 选择规则与 T2 结果一致。**

### 3.3 为什么 A3 S-mask 能过而 π-T/A2 不能

- A3 的 shape 分支只吃 S-mask（背景差得到的前景 mask+edge），完全 color-blind；shape VAE 的 8×8×8 空间潜变量不依赖 hue，因此 counter (hue,shape) 组合只改变 color 分支，shape 分支可复用已学形状。T1 的 hue probe 0.085 直接验证了这一点。
- π-T/A2 的 encoder 都从 RGB 学 μ/σ/h；在 600 张 canonical-only 图上，模型能利用 hue→shape 的统计相关（每个 hue 只与 2 个 shape 共现），counter 组合下 h_s/occupancy 被 hue 牵走，导致 heldout 0.15–0.16。A0-10k 的 0.215 说明增加步数不能消除这个归纳偏置。
- A2 的 swap 高只说明「在 seen 分布内可以交换 shape/color 分量」，不说明「shape 分量在 counter 分布上 color-blind」。

---

## 4. T3：tokenizer → generator 1-seed 信号检查（已完成）

- 取 T2 唯一过门的新 tokenizer **A3 S-mask**，用当前 MMDiT-Micro 训 1 seed × 22,000 步。
- 对照：A0 π-T G2=0.168（docs/64）、T-VAE G2=0.441（docs/64）。
- 性质：**不是判决**，只回答「新 tokenizer 是否能被当前 generator 用起来」。

### 4.1 T3 结果

| 臂 | tokenizer | G1（5 gen seeds） | G2（5 gen seeds） | counter shape | counter hue | snap | 对照 |
|---|---|---:|---:|---:|---:|---:|---|
| T3-A3Smask | A3 S-mask | **1.000** | **0.900**（5/5 gen seeds 全为 0.900） | 0.900 | 1.000 | 1.000 | A0 π-T G2=0.168；T-VAE G2=0.441 |

**读法（重要）**：

- A3 S-mask tokenizer + **当前 MMDiT-Micro**（不改 generator）在 1 seed × 22k 下拿到 **G2=0.900**，比 A0 π-T 的 0.168 高 +0.732、比 T-VAE 的 0.441 高 +0.459；G1=1.000，SceneJudge 校准 1.000。
- 这说明 **P1 的 tokenizer 因子化不仅过了 heldout gate，而且能被当前 generator 直接利用**：在 128²、640 维、同生成器/同数据下，生成侧的组合泛化瓶颈主要在 tokenizer 表征，而不是 generator 容量。
- 残差：G2=0.900 中 10% 的失败全部是 `hue_ok_shape_bad`（snap 率 1.0，即形状回落 canonical），与 docs/64 的形状绑定失败同源，但量级已大幅缩小。
- **性质**：T3 是 1-seed 信号检查，不是 5-seed 正式判决；但 5 个生成种子的 G2 完全一致（0.900），信号很强。按 docs/65 §5.3，不把它写成「最终判决」，而作为进入下一步的依据。
- **注意**：A3 不是 π-native（A2 未过 heldout 门），因此本结果不能直接当作「π 架构优势」的证据；它是「hybrid 因子化 tokenizer + 当前 MMDiT」的组合证据。P3/P4 若要做 π-native 对照，必须先解决 A2 的 heldout 泛化（另立预注册）。

---

## 5. 失败与偏离记录

- **D1（已写入 `runs/factorization/deviation_log.md`）**：token-heldout 初版只有 20 个唯一场景 ×10 重复、且与 test_heldout 有 2 个 label 场景重叠；已修复为 200 个唯一场景（label/image 与现有四 split 交集 0）并重跑。正式 T2 判读全部使用修复后数据集。
- **A1 TRAIN-FAIL**：A1 强 decoder 训练不稳定（val PSNR 21.84，seen 0.350），不作为 decoder 容量证据，不进入 P2/P3。
- **A0-10k**：辅助步数控制，不替代 A0 官方 baseline；结果见 §3.1。
- **A3 S-mask shape 输入**：按设计使用 `--mask_edge`（2 通道）；S-raw/S-norm 为 1 通道。

---

## 6. 产物

```
data/prepared/mo2_128_tokenheldout_{imgs,labels,which}.npy
runs/factorization/
  tokenheldout_manifest.json
  tokenizers/{a0_10k,a1,a2,a3_sraw,a3_snorm,a3_smask}/
  evals/{a0_10k,a1,a2,a3_sraw,a3_snorm,a3_smask}/eval.json
  evals/tokenheldout/{pi_t,tvae}/eval.json
  summary_p1.json / summary_p1.md
  gens/a3_smask_s0/（T3）
  deviation_log.md
docs/66_形状颜色因子化tokenizer_预注册_v1.md
docs/67_形状颜色因子化tokenizer_结果.md
```

## 7. 下一步

1. **P1 已完成**：A3 S-mask 过 T2 硬门，T3 1-seed G2=0.900（远高于 A0 0.168 / T-VAE 0.441）。该结果说明：在 128²/640 维下的这次实验中，**瓶颈主要在 tokenizer 表征，而不是当前 generator 容量**。
2. **P2**：G0 诊断已完成（`runs/gen_diag/g0_summary.md`）；G1 的 GEN-1/2/3 1-seed 消融正在按 docs/68 执行。由于 T3 已显示当前 generator 可用，P2 的结果现在主要用于回答「T-VAE 上的 generator 改造是否仍有独立收益」，不再是 A3 路线的前置条件。
3. **P3/P4 的边界变化**：docs/65 原本假设「π-native factorized tokenizer 过门 → π generator 适配 → 2×2」。P1 的实际结果是 **A2 π-native 未过门、A3 hybrid 过门**，因此：
   - 不能把 A3 的结果当作「π 架构优势」；
   - 若继续 π-native 路线，必须先解决 A2 的 heldout 形状泛化（另立预注册，见 docs/65 §13 的停止规则）；
   - A3 hybrid 可以作为新的架构候选，另立 P4' 预注册（A3 vs T-VAE，2×2）再确认，不直接改写 docs/64 结论。
4. 不启动 256²；不启动 Step 1R / Step 2 / 云端训练。

## 8. 边界

- 本结果为**合成域 mo2 128²**，S-mask 需要已知背景（合成域专用），不能直接外推到真实照片。
- G1/G2 是 SceneJudge 自动判级，不是感知质量；不主张图像质量。
- A3 S-mask 过的是 tokenizer heldout gate，不等于 generator 组合泛化已解决（T3 只作信号检查）。
- 不改变 docs/64 的 `TRANSFER-FAIL` / `TOKENIZER-FAIL` 结论。
