# 46 qwen15k 早停扫描与 2×2×2 全消融

> 日期：2026-11-13　｜　性质：按 docs/45 §7 执行（本机 RTX 4060 Laptop 8GB，¥0）
> 上游：[docs/45](45_数据集QwenImage15k.md)（qwen15k 数据集）、[docs/44](44_Phase0执行结果.md)（Phase-0 协议与坑）、[docs/43](43_架构下一步路线图.md)
> 产物：`runs/_qwen15k/`　｜　脚本：`scripts/_qwen15k_queue.ps1`、`scripts/_qwen15k_ext20_queue.ps1`、`scripts/qwen15k_report.py`、`scripts/_qwen15k_gauss_ref.py`

---

## 0. 一句话结论

1. **10k→20k 早停扫描：没有早停点。** `π_op(bounded)` 与 `DiT_ref(w576)` 在 20k cosine 内 val 都持续下降，best step 均为 **20k（预算截断）**；20k 时 **π_op 1.1117 vs DiT 1.0842（DiT 领先 2.5%）**，两者都低于 shared-covariance Gaussian 基线 **1.2366**。最佳预算 **≥20k**，不是 10k。
2. **2×2×2 全消融（10k）：bounded 算子是唯一有实质增益的模块。** bounded 4 cell 均值 1.510 vs legacy 4 cell 均值 1.849（后者含 2 个塌陷 + 1 个退化）；唯一两端稳定的 op 纯配对是 **−0.1559（bounded 更好）**。`Fourier` 位置在 bounded 子集内 **+0.0306（更差）**；`geo cap` 在 bounded 内 **−0.0002（中性）**，但能把一个 legacy cell 从塌陷救到 1.652（对 bounded 不必要）。
3. **10k 只是筛选预算，不是终值。** 10k 全部 8 个 cell 的 best 都高于 Gaussian 1.2366（最好 1.4944）；20k 复核把 π_op 拉到 1.1117。因此 10k 的模块排序只作方向性证据，最终判断以 20k 复核为准。
4. **对 B 轮三模块的裁决：保留 `op=bounded`（B2）；放弃 `pos=fourier`（B1，第二次负结果）；`geo cap`（B3）降级为可选安全阀，不构成性能理由。**

---

## 1. 实验设置

### 1.1 数据

| 项 | 值 |
|---|---|
| 数据集 | qwen15k（Qwen-Image 官方配套 `diffusion_db` 子集，详见 docs/45） |
| train / val / test | **12,000 / 1,500 / 1,500**（prompt-disjoint，跨 split 哈希/caption 重叠 0） |
| 训练分辨率 | 256×256（latent `(4,32,32)`，patch 后 64 token × 64 维） |
| 文本条件 | 冻结 CLIP ViT-L/14，`(77,768)` 预计算嵌入（`text_emb.npz`） |
| VAE | 冻结 SD1.5 `vae-ft-mse-840000-ema-pruned`（重建 PSNR 27.72 dB） |

### 1.2 模型与训练超参（与 docs/44 Phase-0 一致，仅数据换 qwen15k）

| 项 | π 系（pi_v2a） | DiT 参考 |
|---|---|---|
| 参数量 | 90.40M（Fourier 版 90.73M） | 89.35M |
| 宽度 / 深度 / 头数 | 560 / 12 / 8 | 576 / 12 / 8 |
| batch / lr | 32 / 1e-4（AdamW + cosine） | 同 |
| text dropout | 0.1（整 batch 丢文本，供 CFG） | 同 |
| EMA | decay 0.999，每 10 步更新 | 同 |
| val | 每 1k 步，固定噪声/t 种子 20240101，val batch 32，`model_best.pt` 保存 EMA 最优 | 同 |

### 1.3 run 矩阵

- **早停扫描（2 run）**：`scan_pi_op_20k`（pi_v2a + bounded op，20k cosine）、`scan_dit_ref_20k`（dit w576，20k cosine）。
- **2×2×2 全消融（8 run，10k cosine，seed 0）**：
  - `pos`：none / fourier
  - `op`：legacy / bounded
  - `geo`：off / cap
  - 命名 `abl_p{0,1}_o{0,1}_g{0,1}`。
- **20k 稳定子集复核（4 run，20k cosine，seed 0）**：`abl20_p0_o0_g1`、`abl20_p0_o1_g1`、`abl20_p1_o1_g0`、`abl20_p1_o1_g1`；`scan_pi_op_20k` 复用为 `(none,bounded,off)` 的 20k 参考。目的：避免 10k 预算截断把“收敛速度差异”误读成“模块质量差异”。

### 1.4 指标与基线

- **主指标**：val flow loss（固定噪声/时间步的 rectified-flow MSE，越低越好；跨臂严格同协议）。
- **v≡0 基线**：解析值 **2.0**（预测零速度场）。
- **shared-covariance Gaussian 基线**：64×64 共享协方差 + 均值，逐 token 独立；qwen15k val **1.2366**（train 子集 1.2327）——**低于 1.237 才算超过“无空间结构”的分布基线**。

---

## 2. 10k→20k 早停扫描（π_op bounded vs DiT_ref）

### 2.1 结果

| run | 1k | 5k | 10k | 15k | 20k | best val | best step |
|---|---:|---:|---:|---:|---:|---:|---|
| `scan_pi_op_20k`（π_op bounded） | 1.9633 | 1.7261 | 1.4702 | 1.2499 | **1.1117** | **1.1117** | **20000 ⚠️** |
| `scan_dit_ref_20k`（DiT w576） | 1.9640 | 1.7374 | 1.4725 | 1.2319 | **1.0842** | **1.0842** | **20000 ⚠️** |

![qwen15k 早停扫描 val 曲线](assets/46_qwen15k_scan.png)

### 2.2 读法

1. **两条曲线在 10k 前几乎重合**（10k：1.4702 vs 1.4725，π 仅好 0.002），随后 DiT 略快，20k 时反超 0.0274（2.5%）。
2. **两者都在 20k 末仍以约 −0.03~−0.04/1k 的斜率下降**，`best_step=20k` 说明 20k 不是收敛点，**“早停”在该预算区间内没有发生**。这与 guofeng1529（1223 张唯一图）在 10k 早停形成鲜明对比——数据量从 1.2k 扩到 12k 后，可训练预算显著变长。
3. **两者都在 15–16k 之间穿过 Gaussian 基线 1.2366**：DiT 15k=1.2319 已低于基线，π 15k=1.2499 略高、16k=1.2151 低于基线。因此“模型开始超过无空间结构基线”发生在 ~15k。
4. **结论：qwen15k 上的最佳预算 ≥20k；10k 只是快速筛选。** 若要给架构下最终结论，应把预算延到 30k+ 或直到 val 明确回升。

---

## 3. 2×2×2 全消融（10k 步，seed 0）

### 3.1 8 个 cell

| run | pos | op | geo | best val ↓ | best step | 状态 |
|---|---|---|---:|---:|---|
| `abl_p0_o0_g0` | none | legacy | off | 1.9604 | 3000 | **塌陷**（末200 train 2.0059） |
| `abl_p0_o0_g1` | none | legacy | cap | 1.6518 | 10000 ⚠️ | 稳定（预算截断） |
| `abl_p0_o1_g0` | none | bounded | off | **1.4944** | 10000 ⚠️ | 稳定（预算截断） |
| `abl_p0_o1_g1` | none | bounded | cap | 1.4959 | 10000 ⚠️ | 稳定（预算截断） |
| `abl_p1_o0_g0` | fourier | legacy | off | 1.8206 | 9000 | **塌陷**（末200 train 2.0060） |
| `abl_p1_o0_g1` | fourier | legacy | cap | 1.9624 | 2000 | **退化**（val 全程≈v≡0） |
| `abl_p1_o1_g0` | fourier | bounded | off | 1.5267 | 10000 ⚠️ | 稳定（预算截断） |
| `abl_p1_o1_g1` | fourier | bounded | cap | 1.5247 | 10000 ⚠️ | 稳定（预算截断） |

> ⚠️ = best_step == 预算步数，val 仍在下降，best 只是截断点。

![qwen15k 2×2×2 消融 val 曲线](assets/46_qwen15k_ablation.png)

### 3.2 主效应（稳定子集，推荐解读）

| 因子 | 基线 → 变体 | 基线均值 | 变体均值 | 绝对差（变体−基线） | 解读 |
|---|---|---:|---:|---:|---|
| pos（位置编码） | none → fourier | 1.4951 | 1.5257 | **+0.0306** | Fourier 更差（+2.0%） |
| geo（几何封顶） | off → cap | 1.5105 | 1.5103 | **−0.0002** | 中性 |
| op（算子，纯配对） | legacy → bounded | 1.6518 | 1.4959 | **−0.1559** | bounded 更好（−9.4%） |

> stable_subset = 4 个 `op=bounded` cell（pos/geo 边际）；op 纯配对只有 `abl_p0_o0_g1 vs abl_p0_o1_g1` 这一对两端稳定，样本仅 1 对，需谨慎。全 8 cell 的 op 均值差 −0.3383 包含防塌陷收益，不可当作纯算子质量差。

### 3.3 读法

1. **bounded 算子（B2）是唯一“有实质增益 + 防塌陷”的模块。** 4 个 bounded cell 全部稳定在 1.495–1.527；4 个 legacy cell 中 2 个 train-loss 塌陷、1 个退化，唯一稳定的 legacy+geo cap 也只到 1.652。
2. **Fourier 位置（B1）第二次负结果。** 在 bounded 子集内 +0.0306（更差），与 docs/44 的 +13% 方向一致（幅度小得多，因为这次数据多 10×）。它没有解决任何问题，且未能阻止 legacy 塌陷。
3. **geo cap（B3）只在 legacy 上“救命”：** `p0_o0` 加 cap 后从 1.960（塌陷）变 1.652（稳定）；但对 bounded 完全中性（1.4944→1.4959）。**它不是性能模块，只是安全阀。**
4. **10k 的所有 cell 都还高于 Gaussian 1.2366**（最好 1.4944）。这再次说明 10k 只是筛选档；把 10k 的绝对值当“模型好坏”会得出错误结论。

---

## 4. 20k 稳定子集复核（待填）

{{EXT20_SECTION}}

---

## 5. 工程记录

- **速度**：π 系 7.0–9.5 it/s（10k ≈ 18–24 min/run；20k ≈ 40–45 min/run），DiT 11.7 it/s（20k ≈ 29 min）。全部在 RTX 4060 Laptop 8GB 上单进程顺序执行，GPU 温度 70–75°C。
- **显存**：训练峰值 ~5.3GB / 8GB；text_emb 1.8GB 常驻 CPU，每步只取 batch 切片，未 OOM。
- **磁盘**：每个 run `model.pt` ~360MB、`model_best.pt` ~360MB、`ckpt.pt` ~1.4GB；全部 run 约 25GB。
- **已知坑**：legacy 算子在长 schedule 下会塌陷（本次 20k ext20 再次复现）；`loss.csv` 只在训练结束时写出（训练中 report 显示 pending 属正常）；`train_console.log` 由 PowerShell `Tee-Object` 写为 UTF-16LE（报告脚本已兼容）。

---

## 6. 诚实边界

1. **qwen15k 是 Qwen-Image 生成的合成分布**，不是真实照片；结论只能用于“该合成分布上的架构对照/蒸馏式实验”，不能外推真实域泛化。
2. **主指标是 val-flow-loss**，不是感知质量；docs/44 已证明两者可能方向相反。本轮没有生成侧 KID/CMMD/CLIP/人评。
3. **单训练种子（seed 0）**：所有差异都是描述性，没有 seed 噪声估计；模块排序需后续 2–5 种子确认。
4. **严重预算截断**：扫描两臂与 5 个 10k cell 的 best_step==预算步数；20k 复核也只到 20k，仍可能未收敛。不得把 best 值写成“收敛最优”。
5. **legacy 算子塌陷** 会放大全 8 cell 的 op 效应；纯算子质量差只有 1 对稳定配对（−0.1559），样本很小。
6. 10k 消融的 `best_val` 全部高于 Gaussian 1.2366，说明该预算下模型尚未超过“无空间结构”分布基线；20k 复核才开始低于基线。

---

## 7. 下一步（建议）

1. **预算**：把 scan 延到 30k–40k（π_op 与 DiT 各一臂），确认 val 真正回升点；否则“最佳预算 ≥20k”仍是开放结论。
2. **种子**：对 bounded 4 cell（至少 `p0_o1_g0`、`p1_o1_g0`）加 seed 1–2，给 pos 的 +0.03 一个噪声参照。
3. **生成侧**：对 `scan_pi_op_20k` 与 `scan_dit_ref_20k` 跑 CMMD/CLIP/NN 距离/视觉网格，检验 val 排序是否与感知质量一致（docs/44 警告）。
4. **模块裁决**：B2 bounded 保留；B1 Fourier 放弃；B3 geo cap 仅保留为 legacy 兼容安全阀，不再作为候选改进。

---

## 8. 复现命令

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"
cd D:\Pi

# 早停扫描（20k cosine，π_op bounded vs DiT_ref）
& $py -u scripts\train_v2_fast.py --arm pi_v2a --v2_op_mode bounded `
  --data runs\real\qwen15k\latents.npy --split_json runs\real\qwen15k\split_v2.json `
  --text_npz runs\real\qwen15k\text_emb.npz --out runs\_qwen15k\scan_pi_op_20k `
  --steps 20000 --batch 32 --lr 1e-4 --depth 12 --heads 8 --width 560 `
  --text_dropout 0.1 --val_every 1000 --val_batch 32 --save_best --seed 0

# 2×2×2 消融（10k×8）
pwsh -File scripts\_qwen15k_queue.ps1 -Stage ablation
# 20k 稳定子集复核（4×20k）
pwsh -File scripts\_qwen15k_ext20_queue.ps1

# 汇总 + 图 + 主效应
& $py scripts\qwen15k_report.py
# 参考基线
& $py scripts\_qwen15k_gauss_ref.py
```
