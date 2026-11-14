# 49 档 2 方向 C · C2 重建-only Go/No-Go：预注册协议（v1.1 冻结版）

> 日期：2026-11-14 深夜（v1.0）→ 2026-11-15 01:00（v1.1，独立审计后冻结）
> 性质：**预注册（先写协议、后跑正式结果）**。v1.1 只修订“口径可执行性”，不改变三项门槛本身；修订依据见 `runs/c2_go_no_go/protocol_audit.md`。
> 依据：[docs/43](43_架构下一步路线图.md) §6 C2、[docs/48](48_B0_C_A30执行结果与裁决.md) §6 第 3 条
> 目标：回答唯一一个问题——**函数基元（2D Gaussian primitive）表征在 256² 自然图像重建上，是否达到可继续做 C3 生成器的最低门槛？**

## v1.1 修订摘要（审计 must-fix）

| # | v1.0 问题 | v1.1 冻结口径 |
|---|---|---|
| M1 | “4096 维 = K×d”只算 h，未算 μ/σ/α | **d 定义为每个基元的总维**：d = 2(μ) + 2(σ) + 1(α) + h。主配置 **K=256、d=16（h=11）→ K×d=4096 总维**。另跑 h=16（总维 5376）作为“内容维上界”，只作附录，不参与判决 |
| M2 | 8×8 patch AE 定义与参数量未写死 | **8×8 latent 网格（32×32 px/token，64 token）× latent_ch=64 = 4096 维**；baseline 固定 **width=48（5.43M 参数）**，与 C2（6.4M）在 ±25% 内 |
| M3 | G2 RD 判据模糊 | 预注册为：预算点 **{1024, 2048, 4096}**（C2: K=64/128/256 × d=16；patch AE: 8×8 × latent_ch=16/32/64）；**G2 PASS = 4096 点 C2 ≥ patch AE + 0.20 dB，且三个预算点 C2 均 ≥ patch AE − 0.20 dB，且 C2@4096 > patch AE 任一预算点的 PSNR**。差值用 paired bootstrap（1000 次，按图重采样）95% CI 报出 |
| M4 | G3 “略超”与 4090 外推无定义 | **判决统计量 = median < 20 ms**；本机 RTX 4060 Laptop 8GB 为**保守代理**：若 4060 median<20ms → G3 PASS（标注“4090 未实测，仅代理”）；若 4060 median≥20ms → **G3 不得外推，判 FAIL**（除非拿到 4090 实测，且必须在结果文档中写明 SKU/TGP） |
| M5 | 训练监控 val[:256] 嵌套进正式 val[:512] | 训练监控固定用 val[:256]；**正式评测固定用 val[256:768]（512 张）**，`--val-offset 256`；两臂统一使用 **raw model_best.pt**（不用 EMA best，EMA 仅日志） |
| M6 | 协议/代码未冻结 | 正式训练前：`git add docs/49 + pi/models/gaussian_tokenizer.py + pi/models/patch_ae_256.py + scripts/train_c2_tokenizer.py + scripts/train_patch_ae_256.py + scripts/eval_c2_go_no_go.py`，提交并记录 commit SHA 与文件 SHA256 到 `runs/c2_go_no_go/freeze_manifest.json`。此前所有 run 为 **pilot/smoke，不进入正式表** |
| M7 | 训练脚本 pooled PSNR 计算有冗余行 | 已删除；正式 pooled 只以 `scripts/eval_c2_go_no_go.py` 为准 |
| M8 | 损失以 L1 为主，与 PSNR 判决口径不一致 | 正式改为 **MSE + 0.1·L1**（8 图过拟合 3000 步可达 36.5 dB；见 `runs/c2_go_no_go/patchae_smoke` 与 overfit 记录）。两臂严格相同 |

---

## 0. 判定规则（先登记，后执行）

三项**全部通过**才 GO；任一项不通过 = **NO-GO**，按 docs/43 §11 退回“VAE 特征 + 集合生成器”，不硬上 C3。

| 门 | 判据 | 测量口径 |
|---|---|---|
| **G1 · K=256 保真** | 正式验证集 **PSNR ≥ 30.0 dB** | val[256:768] 512 张，逐图 PSNR 后取均值；同时报全局 MSE-PSNR |
| **G2 · 4096 维率失真** | 见 M3 冻结口径 | 同数据、同步数、同损失训练；预算点 1024/2048/4096 |
| **G3 · 解码时延** | 256² 单图 decoder-only **median < 20 ms**（4090 级） | 见 M4；本机 4060 保守代理，fp32、batch=1、warmup 20、计时 50、每次同步 |

**边界与止损**：
- G1 在 30.0 ± 0.3 dB 内 → 追加 seed 1 复测，以 2 seed 均值判决；否则单 seed 直接判决。
- G2 的 4096 点差值在 0.20 ± 0.10 dB 内 → 追加 seed 1；否则单 seed。
- 若某模型训练 12k 步后 val 仍在明显上升（最后 3 个 eval 点增幅 >0.15 dB），该模型及同表所有对照延长到 20k 步（预算一致）；20k 后仍不足则按实测记录，不再追加。
- 允许在**未见正式 val 指标前**修正实现 bug；正式训练开始后不再改判据。

---

## 1. 数据与评估集

| 项 | 值 |
|---|---|
| 数据 | `runs/real/qwen15k`（15,000 张 Qwen-Image 生成图，1024² 源图） |
| 训练 | `split_v2.json` 的 **train 12,000 张**（prompt-disjoint） |
| 监控 | `split_v2.json` 的 **val[:256]**（训练期 early-stop/日志，不用于判决） |
| 正式评测 | `split_v2.json` 的 **val[256:768]**（512 张，绝不参与训练监控） |
| 预处理 | 1024² → 中心裁方 → **bicubic resize 256²**，uint8 RGB，存 `runs/c2_go_no_go/images_256.npy`（N,256,256,3），与 manifest 行序一致；5 个随机 index 与源图逐像素一致（max|diff|=0） |
| 参考上限 | 冻结 SD1.5 VAE（4×32×32=4096 维）在 qwen15k 的 recon PSNR = **27.72 dB**（manifest 记录；本机复验 27.746 dB / pooled 26.429 dB，详见 `runs/c2_go_no_go/vae_audit.md`） |

> 注意：qwen15k 是 Qwen-Image **生成**数据，结论只适用于该合成分布；不得外推真实照片域。

---

## 2. C2 tokenizer 规格（T-Func v2 · Gaussian primitive）

```
图像 256² ──► Conv 编码器 ──► K 个槽位 ──► {μ_k∈[-1,1]², σ_k∈R², α_k, h_k∈R^{d-5}}
                                             │
                              可微 2D Gaussian splatting（R×R 特征图）
                                             │
                                    Conv 解码器 ──► 256² RGB
```

- **主配置**：K=256，**每基元总维 d=16 = μ(2)+σ(2)+α(1)+h(11)** → **K×d=4096 总维**（与 patch AE 8×8×64=4096 严格同预算）。
- 编码器：256→128→64→32→16 的 stride-2 conv stem（width 64→128→256→256）+ 2 个残差块；K 个可学习槽位对 16×16 特征图做**竞争式双 softmax** 注意力（沿用 T-Func 已验证的覆盖机制），μ 用锚点网格 + 小修正、σ 为每槽位可学习尺度、h/α 由槽位特征回归。
- 解码器：按 (μ,σ,α) 把 h **splat** 到 **16×16** 特征图（归一化加权 + 密度通道），再经 2 个残差块 + 4 级 2× 上采样到 256²，sigmoid 输出。
- **不使用 encoder skip / 不使用 VAE 先验**（解码器只能看到 K 个基元）。
- **参数量**：主配置 C2 ≈ 6.4M；patch AE width=48 ≈ 5.43M（同 ±25% 内，见 M2）。

### 2.1 与 patch AE 的公平性

| 项 | C2 | Patch AE |
|---|---|---|
| 总潜维（含几何） | K×d=4096（K=256,d=16，h=11+geom5） | 8×8 网格 = 64 token × 64 ch = **4096** |
| 几何量 | μ/σ/α 已计入 d | 网格固定、无位置码 |
| 编码器 | conv + 槽位注意力（≈4.3M） | conv（≈3.9M） |
| 解码器 | splat + conv（≈2.1M） | conv（≈1.6M） |
| 训练数据/步数/batch/loss | 完全相同 | 完全相同 |
| 初始化/优化器 | 同 seed 策略 | 同 seed 策略 |

> “8×8 patch AE”按项目既有口径 = **8×8 token 网格**（每 token 覆盖 32×32 px）；主基线 **latent_ch=64、width=48**。附录另报 width=64（9.55M，更强容量）作为“大模型参考”，不参与 G2 判决。

### 2.2 RD 曲线预算点（总维口径）

| 预算（总维） | C2 | Patch AE |
|---|---|---|
| 1024 | K=64, d=16（h=11） | 8×8, latent_ch=16 |
| 2048 | K=128, d=16（h=11） | 8×8, latent_ch=32 |
| 4096 | **K=256, d=16（h=11，主配置）** | 8×8, latent_ch=64（主配置） |
| 4096（附录） | K=256, d=21（h=16，内容维上界） | — |

> C2 的 K=64/128/256 三档共用同一编码器/解码器结构，只有槽位数变化；这是“同一 4096 维预算下，基元数量/每基元维度”的曲线。

---

## 3. 训练配方（两臂共用）

| 项 | 值 |
|---|---|
| 损失 | **MSE + 0.1·L1**（v1.1 修订：Go/No-Go 主指标是 PSNR，直接以 MSE 为主损失；8 图过拟合验证 3000 步可达 36.5 dB）。两臂严格相同 |
| 优化器 | AdamW，lr 5e-4，weight_decay 0.01，cosine，warmup 500 |
| batch | 16（C2 实测 batch16 峰值约 4.2GB；patch AE 约 3.3GB） |
| 步数 | 12,000 起；按 §0 止损条款可延到 20,000（全部同表模型一起延） |
| 精度 | bf16 autocast（forward），loss/优化 fp32；grad clip 1.0 |
| 监控 | 每 1,000 步在 val[:256] 上算 PSNR，保存 raw best（EMA 仅日志） |
| 随机种子 | 0（复测 seed 1） |

---

## 4. 评测口径

1. **PSNR**：`pred, target ∈ [0,1]`；逐图 `10·log10(1/MSE)`，报 mean±std；另报 pooled MSE-PSNR；正式评测 val[256:768] 512 张。
2. **RD**：同预算下 PSNR 对比；曲线图 `runs/c2_go_no_go/rd_curve.png`；paired bootstrap 95% CI（1000 次按图重采样）。
3. **时延**：decoder-only、batch=1、fp32、TF32 关闭、warmup 20、测量 50；报 mean/median/p95；同时报峰值显存。4090 未实测时只写“4060 代理”。
4. **视觉**：每模型 8 张 val 原图/重建对照网格；人工抽查是否只是均值色块。
5. **分解**：C2 另报 K=64/128/256 的 PSNR、基元利用率（有效 α>0.1 比例）、splat 覆盖率（权重和>0.5 的像素比例）。

---

## 5. 决策矩阵

| G1 (PSNR@K256) | G2 (RD vs patch AE) | G3 (<20ms) | 裁决 |
|---|---|---|---|
| ≥30.0 | 按 M3 通过 | 按 M4 通过 | **GO** → 写 C3 集合生成器 |
| 任一失败 | — | — | **NO-GO** → 退回“VAE 特征 + 集合生成器”；C3 不启动 |

**诚实边界（结果文档必须写）**：
1. 重建-only 不能证明“生成可用性”；Spatial Functa 的教训（38.1 dB 重建 / FID 78–135）说明重建过门也不等于生成过门，GO 只授权做 C3，不授权宣称架构优越。
2. qwen15k 为合成分布，256² 为算力受限分辨率；4090 时延未实测时，G3 仅以 4060 代理表述。
3. 若 C2 失败，只能说明“**当前这版** Gaussian primitive tokenizer + 该训练预算”打不过 patch AE，不能证明“函数基元路线在原则上不可能”；但在本项目预算内应执行 NO-GO 分支。

---

## 6. 产物清单

| 路径 | 内容 |
|---|---|
| `runs/c2_go_no_go/images_256.npy` | 256² 图像缓存（15,000×256×256×3 uint8） |
| `runs/c2_go_no_go/vae_audit.md` | 冻结 VAE 复验（含 23.2 dB 旧值溯源） |
| `pi/models/gaussian_tokenizer.py` | C2 tokenizer 实现 |
| `pi/models/patch_ae_256.py` | 256² patch AE 基线实现 |
| `scripts/train_c2_tokenizer.py` | C2 训练入口 |
| `scripts/train_patch_ae_256.py` | patch AE 训练入口 |
| `scripts/eval_c2_go_no_go.py` | PSNR / RD / 时延统一评测 |
| `runs/c2_go_no_go/freeze_manifest.json` | 协议与代码 hash、正式 start 时间 |
| `runs/c2_go_no_go/ckpt_*` | 各预算模型权重与日志 |
| `runs/c2_go_no_go/rd_curve.png` | RD 曲线 |
| `docs/50_C2重建GoNoGo_结果.md` | 最终裁决文档 |
