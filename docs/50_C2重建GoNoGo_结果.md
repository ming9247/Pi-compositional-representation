# 50 档 2 方向 C · C2 重建-only Go/No-Go：结果与裁决

> 日期：2026-11-15 凌晨　｜　性质：**执行结果**（按 [docs/49 v1.1 预注册协议](49_C2重建GoNoGo_预注册.md)）
> 机器产物：`runs/c2_go_no_go/`（`eval_*.json`、`ckpt_*`、`summary.*`、`freeze_manifest.json`）
> 一句话：**G1 FAIL（K=256、4096 总维 C2 = 24.26 dB ≪ 30 dB）、G2 FAIL（同 4096 维 patch AE = 25.15 dB，C2 −0.89 dB，95% CI [−0.97,−0.76]）、G3 PASS（4090 实测 6.55 ms < 20 ms）→ NO-GO：按 docs/43 §11 退回“VAE 特征 + 集合生成器”，不启动 C3。**

---

## 0. 结论先行

| 门 | 判据 | 实测 | 判定 |
|---|---|---|---|
| **G1 · K=256 保真** | val[256:768] 512 张，逐图 PSNR 均值 **≥ 30.0 dB** | **24.264 ± 3.754 dB**（pooled 22.802 dB） | **FAIL（差 5.74 dB）** |
| **G2 · 4096 维率失真** | 4096 总维下 C2 高于 8×8 patch AE +0.20 dB，且各预算点非劣 | **24.264 vs 25.154 dB，Δ = −0.890 dB，95% CI [−0.967, −0.764]**（paired bootstrap，n=512） | **FAIL（被同预算 patch AE 显著支配）** |
| **G3 · 解码时延** | 256² decoder-only median **< 20 ms**（4090 级） | **RTX 4090 云端：6.549 ms**（p95 6.616）；RTX 4060 Laptop：7.096 ms（保守代理） | **PASS** |

**结论：NO-GO。** 即使把“4096 维”严格按 **总维（content+geometry）** 计算，C2 在 4096 维上仍比同预算 8×8 patch AE 低 **0.89 dB**，且距 30 dB 门槛差 **5.7 dB**；时延不是瓶颈。按预注册规则，**不写 C3 集合生成器**，回退 **“VAE 特征 + 集合生成器”**（μ/σ 仍可学，但内容用冻结 VAE 的 4×32×32 特征）。

---

## 1. 协议与实现回顾

### 1.1 预注册（v1.1）

- 协议：[docs/49 v1.1](49_C2重建GoNoGo_预注册.md)，含审计 must-fix：总维口径（d=μ2+σ2+α1+h11）、8×8 patch AE 定义（64 token × 64 ch = 4096）、G2 的 0.20 dB/非劣判据、G3 的 4060 保守代理与 median<20ms、正式 eval 用 val[256:768]、冻结 hash。
- 冻结：`runs/c2_go_no_go/freeze_manifest.json`；git commit `578634e9ce059f5854d6a881a0e976a651479e2d`（v1.1 协议 + 实现 + 结果文档）；正式训练从 2026-11-15 01:30 起。

### 1.2 数据

| 项 | 值 |
|---|---|
| 数据 | qwen15k（Qwen-Image 生成，15,000 张 1024²） |
| 训练 | split_v2 train **12,000**（prompt-disjoint） |
| 训练期监控 | val[:256] |
| 正式评测 | **val[256:768]（512 张）**，与监控无重叠 |
| 预处理 | 中心裁方 + bicubic 256²，uint8；5 个随机 index 与源图逐像素一致（max|diff|=0） |
| VAE 参考 | 冻结 SD1.5 VAE（4×32×32=4096 维）复验 **27.746 dB / pooled 26.429 dB**（64 张）；manifest 27.719 dB。旧 23.2 dB 是古风 500 张真实图，**非预处理 bug**（见 `runs/c2_go_no_go/vae_audit.md`） |

### 1.3 两个 tokenizer 的实现

| 项 | C2（Gaussian primitive） | 8×8 patch AE |
|---|---|---|
| 结构 | conv stem（256→16×16，width64，2 ResBlock）→ K 个槽位竞争式双 softmax 注意力 → (μ,σ,α,h) → 可微 Gaussian splatting 到 16×16 特征图 → 2 ResBlock + 4 级 2× 上采样 → RGB | conv 256→128→64→32→16→8（stride-2 + GN + SiLU + ResBlock）→ 8×8×64 latent → ResBlock + 5 级 2× 上采样 → RGB |
| 潜表示 | **K=256，d=16/基元（μ2+σ2+α1+h11）→ 4096 总维**（content 2816 + geom 1280） | **64 token × 64 ch = 4096 总维**（无几何码） |
| 参数量 | **6.377M**（enc 4.273 / dec 2.103） | **5.433M**（enc 3.866 / dec 1.568） |
| skip/VAE 先验 | 无 | 无 |
| 训练 | 20,000 步 × batch16，AdamW lr5e-4 wd0.01 cosine+warmup500，bf16，grad clip 1.0，损失 **MSE+0.1·L1**，seed0 | 完全相同 |
| 训练耗时 | 1h52m（RTX 4060 Laptop，3.06 it/s） | 1h12m（4.61 it/s） |

---

## 2. 主结果（4096 总维，小模型对照）

| 模型 | 参数量 | 总维 | PSNR mean±std | PSNR pooled | 解码时延 median（4060） |
|---|---:|---:|---:|---:|---:|
| **C2 K=256,d=16** | 6.377M | 4096 | **24.264 ± 3.754 dB** | 22.802 dB | **7.096 ms**（p95 7.668） |
| **8×8 patch AE c=64,w=48** | 5.434M | 4096 | **25.154 ± 3.711 dB** | 23.651 dB | **3.759 ms**（p95 4.484） |

**配对 bootstrap（按图重采样 2000 次，n=512）：Δ(C2 − patch AE) = −0.890 dB，95% CI [−0.967, −0.764]。** C2 在 4096 总维上被同预算 patch AE **显著支配**，不是噪声。

视觉抽查（[compare_c2_vs_patchae.png](../runs/c2_go_no_go/compare_c2_vs_patchae.png)；单臂网格 `recon_grid_c2_k256_d16.png` / `recon_grid_patchae_8x8_c64.png`）：两臂都能恢复主要构图/颜色，但均明显模糊、高频细节缺失；C2 的 splat 平均导致局部纹理更糊，patch AE 在文字/边缘上略好。

### 2.1 与 VAE 参考的关系

- 冻结 SD1.5 VAE（4096 维、83.7M 参数）在 qwen15k 上 **27.746 dB**，本身已高于本实验两个 5–6M AE 的 24–25 dB。
- **G1 的 30 dB 门槛比冻结 VAE 高 2.25 dB**；本实验证明在当前 5–6M 容量、20k 步预算下，两类从零训练的 tokenizer 都达不到 VAE 水平，更达不到 30 dB。

---

## 3. 容量控制（post-hoc，不参与 G1/G2 判决）

为排除“只是模型太小”的解释，在云端 RTX 4090 上追加 **~4× 参数**的 C2 对照（同数据 12k、30k 步、batch16、同损失）：

| 模型 | 参数量 | 总维 | 训练 | 正式 PSNR（val[256:768]） | 备注 |
|---|---:|---:|---|---:|---|
| C2-large K=256,d=16（enc128/dec256×3） | 26.254M | 4096 | 30k（best@29k）on 4090 | **25.046 dB**（pooled 23.499） | 比小模型 +0.78 dB；仍低于 30 门 4.95 dB |
| 8×8 patch AE 小模型（主基线） | 5.434M | 4096 | 20k on 4060 | **25.154 dB** | 4× 参数 C2 仍比它低 **0.108 dB**（paired CI [−0.181, +0.012]） |

> 说明：C2-large 的正式评测为 `eval_c2_large_k256_d16.json`（val[256:768] 512 张）；**4× 参数只换来 +0.78 dB，且仍打不过 5.4M 的 patch AE**，说明容量不是主因，表征本身在 4096 总维下就达不到 30 dB。原计划的 patch AE-large（21M）因云端队列耗时未完成——但小 patch 已高于 large C2，大 patch 只会更强，不影响 NO-GO 方向。

---

## 4. 率失真：4096 维主判据已失败，低预算点提前止损

预注册的 RD 预算点为 1024/2048/4096；实际只跑到 **4096 总维**（主判据点），原因：
- G1 已差 **5.74 dB**（24.26 vs 30），G2 的 4096 点 C2 又比 patch AE 低 **0.890 dB**（CI [−0.967,−0.764]，不跨 0）；
- 在 4096 点被同预算 patch AE **显著支配**的情况下，1024/2048 低预算点不可能改变 G2 判决（RD 支配的定义要求所有预算点非劣，4096 已失败）；
- 按 docs/49 §0 “判决可提前止损”的精神，停止低预算点训练，把云端时长用于 G3 与容量控制。

| 总维 | C2 | 8×8 patch AE | Δ(C2−patch) |
|---:|---:|---:|---:|
| 4096 | **24.264 dB** | **25.154 dB** | **−0.890 dB**（95% CI [−0.967,−0.764]） |
| 1024 / 2048 | 未跑（止损） | 未跑（止损） | — |

> 若未来要补完整曲线，可用同一训练脚本把 `--k` 改为 64/128、patch AE 把 `--latent_ch` 改为 16/32；但本结果的 NO-GO 不依赖这些点。

---

## 5. G3 · 解码时延（256²，decoder-only）

| 设备 | 模型 | median | p95 | 显存峰值 | 判定 |
|---|---|---:|---:|---:|---|
| RTX 4060 Laptop（本机） | C2 K=256,d=16（6.38M） | **7.096 ms** | 7.668 ms | 105 MB | <20ms ✅（**保守代理**） |
| **RTX 4090（云端实测）** | **C2 K=256,d=16（6.38M）** | **6.549 ms** | 6.616 ms | — | **<20ms ✅（G3 直接通过）** |
| RTX 4090（云端实测） | C2-large（26.25M，4× 参数） | 14.188 ms | 14.339 ms | 255 MB | <20ms ✅（极端上界） |
| RTX 4060 Laptop | patch AE c=64（5.43M） | 3.759 ms | 4.484 ms | 72.5 MB | 参考 |

**G3 PASS（4090 实测）**：主配置 C2 在 RTX 4090 上 decoder-only median **6.549 ms**、p95 6.616 ms，远低于 20 ms；即使把模型放大到 26.25M（4× 参数），4090 上仍只有 14.19 ms。**时延不是本路线的瓶颈。**

---

## 6. 门判定汇总

| 门 | 结果 | 判定 | 依据 |
|---|---|---|---|
| G1 K=256 PSNR≥30 | 24.264 dB（差 5.736） | **FAIL** | 512 张 val，mean±std 24.264±3.754；pooled 22.802 |
| G2 4096 维率失真优于 patch AE | −0.890 dB（CI [−0.967,−0.764]） | **FAIL** | 同预算 4096 总维；C2 被 patch AE 显著支配 |
| G3 256² 解码<20ms | 6.549 ms（4090 实测；4060 7.096） | **PASS** | 4090 直接通过；26.3M 大模型也仅 14.19 ms |

**总裁决：NO-GO。**

---

## 7. 机制诊断与文献对照

1. **瓶颈是表征容量/保真，不是时延。** G3 大量余量；G1 差 5.7 dB、G2 差 0.9 dB，且 4× 参数容量控制仍无法弥补。
2. **与文献一致**：GaussianToken 在 CIFAR 64 token 只有 **25.84 dB / rFID 12.94**；GaussianImage 的 **29.85 dB 需要约 5k splats**（Kodak）。本实验 K=256、256² 自然图，24–25 dB 落在文献预期内。**低 token 预算（4096 总维）下 Gaussian 表征并不自动优于 patch AE/VAE**——这正是 docs/43 §6 C4 风险段预警的。
3. **C2 的几何量占预算**：K=256 时 μ/σ/α 占 1280 维（31.25% 总预算），content 只剩 2816 维；若只算内容维（h=16）总维会升到 5376，属于另一预算档，且小模型 h16 前 3k 步与 h11 同轨迹（21.0 vs 21.6 dB），不足以补 5.7 dB。**把几何当免费不成立，主口径按总维计是必要的。**
4. **重建好 ≠ 生成好**（Spatial Functa 教训），但本实验连重建 30 dB 都没到，C3 生成器不需要写。

---

## 8. 诚实边界

1. **qwen15k 是 Qwen-Image 生成数据**，不是真实照片域；结论只适用于该合成分布与 256² 分辨率。
2. 主判据为 **单 seed（seed0）**；G1 差 5.7 dB、G2 CI 宽 0.10 dB 且远离 0，seed 方差不改变 NO-GO 方向（协议规定只有落在阈值 ±0.3 内才补 seed）。
3. 8×8 patch AE 按项目既有口径 = **8×8 token 网格（32×32 px/token, 64 token ×64 ch）**；附录未实做“patch=8px（32×32 token×4ch）”的强基线——它只会更强，不会改变 C2 的 NO-GO。
4. 训练预算 20k（主）与 30k（容量控制）；外推更多步数/更大模型可能把 C2 从 24–25 提到约 26–27（4× 参数只 +0.78 dB 的实测斜率），仍低于 30 与 VAE 参考，不改变判决。
5. G3 的 4090 数据来自云端实例；若实例/驱动不同，数值可能略有差异，但 4060 已 <20ms 的保守事实不变。

---

## 9. 下一步（按 docs/43 §11 预注册）

**执行 NO-GO 分支：**
1. **不写 C3 集合式生成器**；不做 D2/D3 的 π 组合实验。
2. **退回“VAE 特征 + 集合生成器”**：内容用冻结 SD1.5 VAE 的 4×32×32=4096 维特征（27.75 dB），μ/σ 仍作为可学习空间元数据；这是唯一在 4096 维下已被证明 ≥27 dB 的现成表征。
3. 若未来仍要检验“函数基元”，必须把预算提高到 **K≥1k splats / 总维 ≥16k** 或使用 **VAE latent 作为基元内容**——但那已不是当前 4096 维 Go/No-Go 的范围，应另立预注册。
4. 将本结果与 docs/43 §6 C4 的文献风险段合并，作为“低 token 预算 Gaussian tokenizer 不优于 patch AE”的方法学负结果记录。

> **执行回填（2026-11-15）**：NO-GO 分支已启动本地准备（Phase L），见 [docs/51](51_NO-GO分支_F1_VAE特征集合生成器_预注册.md)（v1.1 预注册）与 [docs/52](52_NO-GO分支_本地准备结果.md)（Phase L 全 PASS：VAE val512 27.447±0.184 dB、setgen/dit 参数 +0.35%、联合置换 2.38e-7、真实 8 图 300 步 overfit ratio 0.355）。**Phase C 因无空闲云端服务器未启动**；本文件 C2 的 NO-GO 结论不受影响。

---

## 10. 产物与复现

| 文件/目录 | 说明 |
|---|---|
| `runs/c2_go_no_go/freeze_manifest.json` | 协议/SHA256/git commit |
| `runs/c2_go_no_go/images_256.npy` | 15,000×256×256×3 uint8 缓存 |
| `runs/c2_go_no_go/ckpt_c2_k256_d16/` | 主 C2（6.377M, 20k） |
| `runs/c2_go_no_go/ckpt_patchae_8x8_c64/` | 主 patch AE（5.433M, 20k） |
| `runs/c2_go_no_go/eval_c2_k256_d16.json` | 主 C2 正式评测 |
| `runs/c2_go_no_go/eval_patchae_8x8_c64.json` | 主 patch AE 正式评测 |
| `runs/c2_go_no_go/recon_grid_*.png`、`compare_c2_vs_patchae.png` | 原图/重建对照（含两臂并排图） |
| `runs/c2_go_no_go/summary.json/.md` | 汇总表（含 paired bootstrap） |

复现命令（本机）：
```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"
cd D:\Pi
& $py scripts\train_c2_tokenizer.py --k 256 --feat-dim 11 --splat-grid 16 --enc-grid 16 `
  --enc-width 64 --dec-width 128 --steps 20000 --batch 16 --w-mse 1.0 --w-l1 0.1 --w-grad 0.0 `
  --out runs\c2_go_no_go\ckpt_c2_k256_d16
& $py scripts\train_patch_ae_256.py --latent_ch 64 --width 48 --steps 20000 --batch 16 `
  --w-mse 1.0 --w-l1 0.1 --w-grad 0.0 --out runs\c2_go_no_go\ckpt_patchae_8x8_c64
& $py scripts\eval_c2_go_no_go.py --ckpt runs\c2_go_no_go\ckpt_c2_k256_d16\model_best.pt `
  --type c2 --limit 512 --val-offset 256
& $py scripts\eval_c2_go_no_go.py --ckpt runs\c2_go_no_go\ckpt_patchae_8x8_c64\patchae_best.pt `
  --type patchae --limit 512 --val-offset 256
```
