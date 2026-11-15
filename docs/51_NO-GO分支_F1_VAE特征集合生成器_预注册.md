# 51 档 2 方向 C · NO-GO 分支 F1：VAE 特征 + 集合生成器 · 预注册协议（v1.1 冻结版）

> 日期：2026-11-15（v1.0 草案 → v1.1 冻结；**Phase C 已于 2026-11-15 执行完毕，结果见 docs/52**）
> 性质：**预注册（先写协议、后跑正式结果）**。v1.1 依据独立审计 `runs/setgen_prep/protocol_audit.md`（M1–M17）修订“口径可执行性/公平性”，**不改变三项大方向**：内容固定为冻结 VAE 特征、只比较生成器结构、Phase C 前不得启动正式 run。修订摘要见 §10。
> 依据：[docs/43](43_架构下一步路线图.md) §11（C2 重建不达标 → 退回“VAE 特征 + 集合生成器”）、[docs/50](50_C2重建GoNoGo_结果.md) §9（NO-GO 分支四条）、[docs/49](49_C2重建GoNoGo_预注册.md)（预注册格式与统计口径）
> 目标：回答唯一一个问题——**在内容固定为冻结 SD1.5 VAE 的 4×32×32=4096 维潜特征、同 token/参数量/步数预算下，连续坐标位置编码 + 几何 attention bias 的 slot-wise 生成器（S）相对于 learned per-slot PE 的 DiT（G），在 val-flow-loss 与生成可用性上是否不劣、并是否在多样性/条件敏感性上更好？**
> 诚实定位：**S 臂不是完整的“无序变长函数基元集合生成器”**（μ/σ 是全局 per-slot 可学习参数，不是由内容预测的 per-sample 量；K 固定 64）。真正的 set-to-set/变长生成需另立预注册（见 §8.2）。
>
> **执行回填（2026-11-15 夜）**：Phase C 在单台 RTX 4090 上执行 C1（2 臂 × 2 seeds × 20k）与 C2（128 图/臂）。**C1 = PASS**（mean Δ = −0.003786）；**C2 = FAIL**（R_S 0.1283 / R_G 0.1586 < 0.30）→ 按 §0.3/§0.4 停止规则，**G 阶段未启动**，归档 **`F1-NO-GO(generation)`**。正式数字与逐条一致性核对见 **docs/52 §5**。

---

## 0. 判定规则（先登记，后执行）

### 0.1 两阶段结构

本协议分 **Phase L（本地，零云端）** 与 **Phase C（云端，需空闲服务器）**。Phase C 已在 2026-11-15 夜于单台 RTX 4090 上执行完毕（结果见 docs/52）；Phase C 的任何正式 run 必须在服务器可用、协议冻结（本 v1.1）、`runs/f1_setgen/freeze_manifest.json` 生成、且 §7.1 的公平性/评测脚本全部就绪之后才能开始。

- Phase L 全部门通过 → 记 **“本地就绪”**，允许在服务器可用时进入 Phase C。
- Phase L 任一门失败 → 修代码/数据后重跑；**不得上云**。
- Phase C 按 C1 → C2 → G 阶段顺序执行；任何一步 FAIL/GRAY 的停止规则见 §0.4。

### 0.2 Phase L（本地就绪门）

| 门 | 判据 | 测量口径 |
|---|---|---|
| **L1 · 数据** | `latents.npy` shape `(15000,4,32,32)`、dtype float16、行序与 manifest/split 一致；split 三份互斥覆盖 0..14999 | `scripts/audit_vae_fallback.py`；报 train/val/test 每通道 float32 mean/std 与 manifest 差 |
| **L2 · VAE 参考** | val[256:768] 512 张冻结 VAE 逐图 PSNR **均值 ≥ 27.0 dB**（实测 **27.4470±0.1841**；27.0 约为其 2.4×SE 下方，只作数据/解码链路校验） | 直接从 `latents.npy` decode，目标 `images_256.npy`；MSE 口径与 docs/50 一致 |
| **L3 · 代码** | S/G 参数量差 **≤ ±2%**（同时报实测参数量）；forward/backward 输出 shape 正确且有限 | `scripts/_setgen_smoke.py`；w560/d12 实测 Dit 84,471,584 vs SetGen 84,768,641（+0.352%） |
| **L4 · 置换等变** | 联合置换 (x, μ, σ) 后输出按同序置换，max\|diff\| **< 1e-4** | `scripts/_setgen_smoke.py`；**只作实现正确性检查，不作“集合结构有效”证据**（见 §8.2） |
| **L5 · 几何健康** | geometry bias 有限、对称、对角为 0；σ∈[0.25,2.0]；bias_scale∈(0,0.2]；初始 μ=8×8 网格 | `scripts/_setgen_smoke.py`；σ 代码公式为 `s_i=mean(σ_i[0],σ_i[1])` |
| **L6 · 过拟合 smoke** | 真实 qwen15k train[:8]、小模型 300 步：末 50 步平均 loss **< 首 10 步平均 ×0.5** | `scripts/_setgen_smoke.py`；实测 ratio 0.355（Lead 复核 0.355） |
| **L7 · 算力预算** | **完整 step（forward+backward+optimizer.step+EMA）** 实测；4060 w560/d12 至少 batch8（OOM 则记 b4）；4090/5090 正式前必须实测 w560/d12/batch32；20k/臂 ≤1.5 h 且正式包 ≤6 GPU·h | `scripts/_setgen_bench.py`（v2 输出 `bench_local_v2.json`）；**4–5× 只作保守外推，必须标注非实测** |

### 0.3 Phase C（云端正式门）

#### C1 · val 轴（2 seeds）

两臂：`setgen`（S）与 `dit`（G）。同数据、同 token、同参数量（±2%）、同 text 条件、同步数、同 batch/lr，**且必须满足 §7.1 的初始化/数据/噪声公平性检查**。

- 配置：`--init_seed {0,1}`（两臂同一 init seed，并从同一 DiT 初始化拷贝共享模块）、`--data_seed 20240101 + seed`（两臂同一 data seed）、`--shared_init_from dit`；正式评测 `val[256:768]` 512 张；训练监控 `val[:256]` 256 张（`runs/real/qwen15k/split_f1_monitor.json`）。
- 主统计量：`Δ_seed = val_flow_loss(S, seed, best) − val_flow_loss(G, seed, best)`，由独立 `scripts/eval_val_flow.py` 在 val[256:768] 上计算（固定 z0/t、val_batch=32、seed=20240101；逐图 paired）。
- **PASS**：`mean(Δ) ≤ +0.005` 且 `max(Δ_seed) ≤ +0.020` 且两臂均无坍塌。
- **GRAY**：`mean(Δ) ≤ +0.020` 且无坍塌但未达 PASS。
- **FAIL**：`mean(Δ) > +0.020` 或任一臂坍塌。
- **坍塌定义（固定）**：20 个 val 点全部 finite；最后 3 个点（18k/19k/20k）均 <1.95（v≡0 时 E‖z1−z0‖²≈2.0）；固定 val batch（seed 20240101）上速度场 `v` 每维 std 的 5% 分位 >1e-4；任一不满足 = 坍塌。
- **扩展规则（只一次）**：仅当两臂 `best_step=20k` 且 18k/19k/20k 的逐点 val 降幅均 >0.015 时，两臂一起**从 0 重训 30k cosine**（不可续训）；否则不扩展；30k 后不再扩 40k。报告写 `runs/f1_setgen/c1_curve.json`。

#### C2 · 质量地板（B0 口径，仅 C1 PASS 或 GRAY 后执行）

128 图/臂 = `eval_caps_v2.json` 32 caption × seeds 0–3 ×40 步 ×CFG 1.0（与 docs/47 B0 完全同口径）：

- `R = median(同 seed 下 32 caption 两两 latent RMS) / median(同 caption 内 4 seed 两两 latent RMS)`，**必须以 `scripts/_b0_quality_floor.py` 的实际公式为准**，分别计算 `R_S`、`R_G`。
- 盲看：从 128 图中固定取 `eval_caps_v2.json` 前 16 条 caption × seeds 0–3 = **64 图/臂**，去标签、固定 seed 洗牌（`scripts/make_blind_sheet.py`），两名评审各标 0/1“可辨认物体/场景”。
- **PASS**：`R_S ≥ 0.50 且 R_G ≥ 0.50` 且两臂盲看均 ≥50% 可辨认。
- **GRAY**：至少一臂 0.30≤R<0.50 且两臂无 FAIL。
- **FAIL**：任一 `R<0.30` 或任一臂盲看 >50% 不可辨认；`same-caption median <1e-6` 或 `_b0_quality_floor.py` 的 ERROR → **FAIL**。
- **C2 FAIL → 停止 F1 的生成侧主张**：只允许记录 val 轴与 latent R 的描述性差异，**不得**做 B-full 512 图、不得声称“集合生成器生成更好”；不扩预算、不写 C3（Gaussian）。
- **C2 GRAY → 只做 128 图 CMMD/CLIP 辅助**（不作架构结论），停止正式生成对照。
- **C2 PASS → 进入 G 阶段。**

#### G 阶段 · 正式生成对照（仅 C2 PASS；原 v1.0 的“C3”改名，避免与 docs/43 的 C3 Gaussian 生成器混淆）

- **分布集**：`caps_v2.json` 中 `split_v2['val'][256:768]` 对应的 **512 条 caption × 1 seed**（seed 0），40 步，CFG 由 §0.3 下方固定规则选择。参考集 = `runs/c2_go_no_go/images_256.npy` 同一 512 个索引的原图（主口径）；另报 VAE-decoded reference（decode latents）作为敏感性。
- **CFG 选择（防泄漏）**：`CFG ∈ {1.0,1.5,2.5}`，在 **test split 前 32 条 caption × seeds 0–3 ×40 步**（与 val 正式集不重叠）上用两臂共用同一分数 `mean CLIP-score` 选一个对两臂相同的 CFG；记录选择 JSON；正式 G 阶段只用该 CFG，禁止在 val[256:768] 上重选。
- **指标**：`scripts/eval_f1_generator.py`；CMMD 主判据 = 有偏（非负）RBF-kernel MMD²（sigma 固定为参考集内中位距离）；KID-CLIP（degree-3 多项式核，有偏 MMD²）仅作附录；报 caption-grouped paired bootstrap 95% CI（同一 caption 分组索引同时用于两臂，参考固定；另报 reference-resampled 敏感性）。
- **G1 · 非劣**：`r = CMMD_S / CMMD_G`，要求 95% CI 上界 ≤1.10；若 `CMMD_G < 1e-8` 则比值=null，改用预注册绝对非劣界 `CMMD_S − CMMD_G ≤ δ`（δ=1e-8，实际不可达时按实测记录并说明）。KID 不作为 G1 门。
- **G2 · 优势轴**（用 C2 的 128 图/臂 = 32 caption ×4 seed，不另生成 32×16）：①同 caption 换 seed latent RMS 的 `S/G ≥1.10`，按 caption bootstrap 95% CI 排除 1.0；②`R_S/R_G ≥1.10` **且** `same-caption seed RMS_S ≥0.90×same-caption seed RMS_G`（防止用 seed 坍塌换 R），按 caption bootstrap 95% CI 排除 1.0；两个轴用 Holm 校正（α=0.05，单侧）。
- **GO** = G1 且 G2；**NO-GO** = 其余全部情况（含一项过、另一项不过）。GO 只授权“为 setgen 写下一阶段更大预算的预注册”，**不授权**直接宣称“π 架构胜 DiT”，也不授权 D2/D3。

### 0.4 唯一归档矩阵与 STOP 定义

| 条件 | 归档 |
|---|---|
| 任一臂 NaN/Inf、val loss 锁死 ≥1.95、正式配置 OOM 无法恢复、或预算 >1.5× 登记值 | **STOP**（记录原因，不继续烧预算） |
| C1 FAIL | **F1-NO-GO(val)** |
| C1 PASS + C2 FAIL | **F1-NO-GO(generation)** |
| C1 PASS + C2 GRAY | **F1-GRAY(descriptive only)** |
| C1 PASS + C2 PASS + G 阶段 GO | **F1-GO** |
| C1 GRAY + C2 PASS + G 阶段 GO | **F1-CONDITIONAL-GO**（只允许写下一阶段预注册，标题必须标 val 未达非劣） |
| 其余（含 G 阶段 NO-GO） | **F1-NO-GO** |

- 判定优先级：**STOP → FAIL → GRAY → PASS**；每个 run 的结果表必须写一列 `verdict`，由 `scripts/f1_verdict.py` 从 JSON 唯一生成（Phase C 前实现并冻结）。
- **40k/80k 不是默认**：只有 C1 的 20k→30k 一次扩展被允许；C2/G 阶段不改变步数。
- **不写 C3 Gaussian 生成器**：F1 的 S 臂只是 VAE 特征上的对照实现，不是 docs/43 C3 的 Gaussian primitive C3；C3 已被 docs/50 明确不启动。

---

## 1. 范围边界（明确不做什么）

1. **不训练 tokenizer**：内容固定为冻结 SD1.5 VAE 的 4×32×32 潜特征；不重训 VAE、不做 Gaussian primitive tokenizer、不做 patch AE。
2. **不启动 C3/D2/D3**：不写 Gaussian 集合生成器、不做文本算子求交、不做 π 组合实验（docs/50 §9 第 1 条）。
3. **不追 40k/80k**：正式预算 20k，最多按 C1 扩展规则到 30k 一次；40k/80k 需要另立预注册。
4. **不宣称“函数基元路线成功/失败”**：C2 已在本项目 4096 总维预算下判 NO-GO（docs/50），**这不构成对函数基元路线的原则性否定**（docs/49 §5）。F1 只回答“冻结 VAE 特征、固定 64 token 下，slot-wise 几何生成器是否值得继续”；F1 若 NO-GO，只记录这一限定结论，与 docs/50 的 Gaussian tokenizer 负结果分开归档。
5. **不把 val-flow-loss 当生成质量**：C1 只 gate 是否值得做 C2；C2/G 阶段才是生成侧证据（docs/42 的教训）。

---

## 2. 数据与表征（冻结，不可改）

| 项 | 值 |
|---|---|
| 数据 | `runs/real/qwen15k`：15,000 张 Qwen-Image 生成图，源 1024² |
| 训练 | `split_v2.json` 的 train **12,000**（prompt-disjoint） |
| 训练监控 | `split_f1_monitor.json` 的 val **256**（= 原 val[:256]；训练期日志/best selection 用，不作 C1 判决） |
| 正式评测 | `split_v2.json` 的 val[256:768]（512 张，绝不参与训练/监控） |
| 潜变量 | `runs/real/qwen15k/latents.npy`：`(15000,4,32,32)` float16，SD1.5 VAE `latent_dist.mode() × 0.18215` |
| 内容 token | `patchify(z, patch=4)` → **64 token × 64 维**（8×8 网格，每 token 覆盖 32×32 px 的 4×4×4 VAE patch）；按 manifest 的 `latent_channel_mean/std` 逐通道 z-score |
| 参考基线（不是上限） | 冻结 VAE 重建：manifest **27.71884 dB**（val16）；docs/50 val64 **27.7464 dB**；本协议正式集 val512 **27.4470±0.1841 dB**（`runs/setgen_prep/data/vae_ref_512.md`） |
| 几何元数据 | μ ∈ [-1,1]²：8×8 网格锚点 + 每槽位可学习修正；σ：每槽位可学习尺度（clamp [0.25,2.0]）；**μ/σ 是全局 per-slot 可学习参数，不是由 token 内容预测的 per-sample 量**，因此 S 臂不是完整 set-to-set（§8.2） |
| Caption 文件 | C2 用 `eval_caps_v2.json` 32 条（其中 6 条在 val[:256]、11 条在 val[256:768]、15 条在 val[768:1500]——仅用于 C2 128 图，不作 C3 参考匹配）；G 阶段用 `caps_v2.json` 的 val[256:768] 512 条（另建 `caps_c3_512.json` 并 hash） |

---

## 3. 生成器规格（两臂严格对齐）

### 3.1 S 臂：连续坐标 + 几何 attention 的 slot-wise 生成器

```
x: (B,64,64) 归一化 VAE patch token
μ: (N=64,2) = clamp(grid_anchor + 0.25·tanh(Δμ), -1, 1)      # 全局 per-slot 可学习坐标
σ: (N,2)   = exp(log_sigma).clamp(0.25, 2.0)                # 全局 per-slot 可学习尺度
s_i = mean(σ_i[0], σ_i[1])                                   # 代码实际口径：各向同性标量
h = Linear(x) + Fourier2D(μ)                                 # 连续坐标嵌入，末层零初始化
for block in 8/12 × SetGenBlock:
    h = h + gate1 · SelfAttn(LN(h); bias_ij)
    h = h + CrossAttn(LN(h), text)
    h = h + gate2 · MLP(LN(h))
bias_ij = -0.5 · ||μ_i − μ_j||² / (s_i² + s_j²) · bias_scale
bias_scale = 0.2 · sigmoid(raw)          # ∈(0,0.2]
v = VelHead(h)                            # (B,64,64)
```

- **没有 learned per-slot position embedding**（不创建 `nn.Parameter(1,N,W)` 的 `pos`）；位置信息只通过连续 μ 的 Fourier 嵌入与几何 attention bias 进入。
- 文本条件与 DiT 臂一致：CLIP token 经 `text_proj` → 每层 `CrossAttn`；不使用 π 的 FiLM/低秩算子、不使用 g_c（避免把两个变量混在一起）。
- **注意**：由于 μ/σ 是全局参数，L4 的“联合置换”只证明“把 μ/σ 与 x 一起置换时输出同序置换”的实现正确性；它**不是**“无序集合生成”的证据（§8.2）。

### 3.2 G 臂：伪网格 DiT（基线）

- 直接复用 `pi/models/arms_v2.py::DiTBackbone`：同 token 输入 + learned per-slot `pos` 参数 + 同 CrossAttn + 同 block/宽度/深度。
- **S 与 G 的差异** = 位置编码/几何 attention 的实现；文本路径、数据、步数、batch/lr、**初始化（共享模块从同一 DiT 拷贝）与数据/噪声序列（同一 data_seed）** 全部相同；参数量差 +0.352%（84.47M vs 84.77M），在 ±2% 内，**不是“参数完全相同”**。

### 3.3 S0 臂（可选消融，不参与主判决）

- 与 S 同结构，但 `bias_scale=0` 且关闭 Fourier2D（纯 set attention，无位置/几何）。仅用于回答“若 S 打不过 G，是缺绝对位置还是集合注意力本身问题”；**只在 C1 阶段跑 1 个 20k，不能替代主对照**；预算另计（§6）。

### 3.4 参数匹配与配置

- 主配置：width=560、depth=12、heads=8（与 `runs/_qwen15k` 的 a30 **π 臂** width=560 一致；a30/dit 历史参考是 **w576**，本协议 G 臂按 560 重训，不与历史 DiT 参考同宽）。
- 实测参数量：Dit(w560/d12) **84,471,584**；SetGen(w560/d12) **84,768,641**（+0.352%）；w384/d8 +0.51%；w128/d4 +0.78%。
- 若 4060 本地 smoke 显存不足，允许 smoke 用 width=128/depth=4；正式配置以 4090/5090 的 FR 为准。

---

## 4. 训练配方（两臂共用）

| 项 | 值 |
|---|---|
| 目标 | Latent Rectified Flow：`z_t=(1−t)z_0+t z_1`，`t~sigmoid(N(0,1))`，回归 `v=z_1−z_0` |
| 数据/文本 | `runs/real/qwen15k/latents.npy` + `text_emb.npz`（CLIP-L 77×768；训练 `--text_dropout 0.1` 支持 CFG） |
| 优化器 | AdamW，lr 1e-4，weight_decay 0.01，**cosine 从 step 1 开始（当前 train_v2_fast.py 无 warmup；不写“warmup 500”）** |
| batch | 32（4090/5090）；若显存不足 16 并两臂一致 |
| 步数 | 20k 起；按 C1 扩展规则可一次到 30k（两臂同时、从 0 重训） |
| 精度/稳定 | bf16 autocast；grad clip 1.0；EMA 0.999（每 10 步） |
| 监控 | 每 **1,000** 步在 `split_f1_monitor.json` 的 val256 上算 val-flow-loss；`--val_batch 32`；保存 **EMA best** `model_best.pt`（不是 raw best） |
| 随机种子 | 每 seed：`--init_seed {0,1}`、`--data_seed {20240101+seed}`、`--shared_init_from dit`；两臂同一 seed 用同一组值 |
| 代码入口 | `scripts/train_v2_fast.py --arm setgen` / `--arm dit`；两臂命令逐字相同，仅 `--arm` 不同 |

---

## 5. 评测口径

1. **val-flow-loss（C1）**：独立 `scripts/eval_val_flow.py --ckpt <model_best.pt> --arm <setgen|dit> --data runs/real/qwen15k/latents.npy --manifest runs/real/qwen15k/manifest.json --split_json runs/real/qwen15k/split_v2.json --val_offset 256 --val_limit 512 --val_batch 32 --val_seed 20240101 --out ...`；输出逐图 loss、mean/median/std、pooled、按图 paired bootstrap 95% CI（1000 次）。**不得用训练进程内的 `eval_val_raw`（它默认全 val 1500 且随机序列随 batch 变化）**。
2. **C2 质量地板**：`scripts/_b0_quality_floor.py --pi-dir <setgen_gen> --dit-dir <dit_gen> --out runs/f1_setgen/c2_r.json`；R 公式以脚本实际实现为准（同 caption 内 4-seed 两两合并中位 / 同 seed 跨 caption 两两合并中位），分别 R_S/R_G；盲看用 `scripts/make_blind_sheet.py` 生成 64 图/臂 blind sheet + `blind_scores.csv`，两名评审独立打分，Wilson CI 报比例；ERROR/零分母→FAIL。
3. **G 阶段（C3'）**：`scripts/sample_v3.py --ckpt setgen=... --ckpt dit=... --caps_file runs/f1_setgen/caps_c3_512.json --n 1 --seeds 0 --steps 40 --cfg <fixed> --save_latents --out runs/f1_setgen/gen`；然后 `scripts/eval_f1_generator.py --gen setgen=... --gen dit=... --images_npy runs/c2_go_no_go/images_256.npy --split_json runs/real/qwen15k/split_v2.json --ref_offset 256 --ref_limit 512 --out runs/f1_setgen/c3_metrics.json`。CMMD 主判据（有偏 RBF MMD²）、KID-CLIP 附录、caption-grouped paired bootstrap、比值 CI、CMMD_G<1e-8 绝对差兜底。
4. **统计**：连续指标报 mean±std；CMMD/KID 用 caption-grouped paired bootstrap（1000 次）95% CI；比例指标用 Wilson CI；G2 两轴 Holm 校正；不得用单点数字代替区间。
5. **视觉/盲看**：每臂 8 图原图/生成对照网格 + C2 64 图 blind sheet；所有图存 `runs/f1_setgen/`。

---

## 6. 预算与云端需求（诚实预估）

| 阶段 | 内容 | 估时（单 4090，**非实测**） | 费用 |
|---|---|---:|---:|
| C1-20k | 2 臂 × 2 seeds × 20k（batch32, w560/d12） | 4 runs × 0.6–0.8 h = 2.4–3.2 GPU·h | ¥20–35 |
| C1-30k（替换 20k，不叠加） | 仅触发扩展时：2 臂 × 2 seeds × 30k | 4 runs × 0.9–1.1 h = 3.6–4.4 GPU·h | ¥30–50 |
| C2 | 128 图/臂采样 + 盲看 | ~0.3 h | ¥5–10 |
| G 阶段 | 512 图/臂采样 + `eval_f1_generator.py` | ~0.6–0.8 h | ¥5–10 |
| S0（可选） | 1 臂 ×20k | ~0.7–0.9 h | ¥8–15 |
| **合计（最坏，含扩展+S0）** | | **≤8–10 GPU·h** | **≤¥60–80** |

- 本机 RTX 4060 Laptop 8GB 只用于 smoke/bench 与 Phase L，不承担正式 20k；若 4090 不可用，禁止用 4060 跑正式对照（时间/显存不对等）。
- 服务器不可用期间，Phase C 保持未启动；**不得**创建任何云端 mission。正式开始前必须在服务器上实测 `w560/d12/batch32` 的 step 时间并回填 §6（docs/51 的“0.6–0.8h/臂”是 4090 假设值，不是实测）。

---

## 7. 本地准备清单与冻结要求

### 7.1 正式训练前置实现/公平性门（Phase C 前必须全 PASS）

| 项 | 产物 | 状态 |
|---|---|---|
| L1 数据/VAE 审计 | `runs/setgen_prep/data/latent_audit.json`、`vae_ref_512.json/.md` | ✅ PASS（17/17、6/6） |
| setgen 代码 + smoke | `pi/models/set_gen.py`、`scripts/_setgen_smoke.py`、`runs/setgen_prep/smoke/smoke.json` | ✅ PASS（Lead 复核 `smoke_lead.json`） |
| 本机 bench（v1 fwd+bwd） | `runs/setgen_prep/smoke/bench_local.json` | ✅ 完成（仅参考） |
| 本机 bench v2（含 optimizer+EMA） | `runs/setgen_prep/smoke/bench_local_v2.json` | ✅ PASS（w560/d12/b8 dit 72.88 / setgen 79.58 ms；峰值 1911/1917 MB） |
| S/G 公平性检查 | `scripts/_setgen_fairness.py`、`runs/setgen_prep/smoke/fairness.json` | ✅ PASS（204 共享 key max\|diff\|=0.0；100 batch 数据流 SHA256 一致） |
| C1 独立评测 | `scripts/eval_val_flow.py`、`runs/setgen_prep/smoke/eval_val_flow_smoke.json` | ✅ PASS（512 图 smoke；全 val 复现 pilot val_loss 1.997292/1.997473） |
| C2 盲看 | `scripts/make_blind_sheet.py`、`runs/setgen_prep/smoke/blind_sheet/` | ✅ PASS（setgen/dit 各 64 图，128 行 key，UTF-8 无 BOM） |
| G 阶段指标 | `scripts/eval_f1_generator.py`、`runs/setgen_prep/smoke/eval_f1_smoke.json` | ✅ PASS（合成 128/臂 smoke；非正式） |
| 协议审计 | `runs/setgen_prep/protocol_audit.md`（M1–M17） | ✅ 完成（v1.1 已逐条吸收） |
| 本地 pilot（非正式） | `runs/setgen_prep/pilot/{setgen_pilot,dit_pilot}` + `pilot_manifest.json`（`non_formal:true`） | ✅ 完成（manifest 含命令/SHA256） |
| **Phase C 正式运行** | 云端 RTX 4090：C1 4 个 20k run + C2 采样 + `verdict.json` / `c1_curve.json` / `c2_r.json` | ✅ 已执行（**C1 PASS / C2 FAIL → F1-NO-GO(generation)**；数字见 docs/52 §5） |

### 7.2 冻结 manifest（Phase C 前生成）

`runs/f1_setgen/freeze_manifest.json` 固定 schema 至少含：

- `protocol_sha256`、`git_commit`、`git_status_clean: true`；
- 每个代码/脚本/数据的 `path + sha256 + bytes`：docs/51 v1.1、`pi/models/set_gen.py`、`pi/models/arms_v2.py`、`pi/models/dit.py`、`pi/models/latent_patch.py`、`pi/train/losses_v2.py`、`pi/utils/common.py`、`scripts/train_v2_fast.py`、`scripts/_setgen_smoke.py`、`scripts/_setgen_bench.py`、`scripts/_setgen_fairness.py`、`scripts/eval_val_flow.py`、`scripts/eval_f1_generator.py`、`scripts/make_blind_sheet.py`、`scripts/f1_verdict.py`、`scripts/_b0_quality_floor.py`、`scripts/sample_v3.py`、`scripts/audit_vae_fallback.py`、`runs/real/qwen15k/latents.npy`、`manifest.json`、`split_v2.json`、`split_f1_monitor.json`、`text_emb.npz`、`eval_caps_v2.json`、`caps_c3_512.json`、`runs/c2_go_no_go/images_256.npy`、VAE 权重 `vae-ft-mse-840000-ema-pruned.safetensors`；
- 环境：`gpu_name/tgp/driver/cuda/torch/bf16`、实例 ID、`formal_start_utc`、每次 run 的 `start_utc/end_utc`；
- `pilot_runs[]`/`smoke_runs[]`：`non_formal: true`、命令、输出路径、指标摘要；pilot/smoke 不得进入正式表。

**冻结规则**：正式训练前必须把上述文件 `git add` 并提交、记录 `git rev-parse HEAD`、写入 `freeze_manifest.json`；`git_status_clean` 为 false 或 manifest 缺失时不得启动 Phase C。

---

## 8. 诚实边界（结果文档必须写）

1. **内容固定为 VAE 特征**：F1 只能检验“slot-wise 几何生成器 vs learned-PE DiT”的生成器差异，**不能**检验“函数基元表征优于 VAE 表征”。C2 已在本项目当前预算下判 NO-GO（docs/50），**这不构成对函数基元路线的原则性否定**（docs/49 §5）；F1 的 NO-GO 也不等于“函数基元在真实图像上不成立”。
2. **K 固定 64、分辨率固定 256²、μ/σ 为全局 per-slot 参数**：本阶段不检验变长/自适应 K、不检验任意分辨率、不检验真正的无序集合生成；S 臂是“连续坐标位置编码 + 几何 attention bias 的 slot-wise 生成器”，不是完整的 set-to-set。若未来要做，必须另立预注册并把 μ/σ 改为由 token 内容预测的 per-sample 量。
3. **qwen15k 是合成分布**：所有结论只适用于该数据与 256²；不得外推真实照片域。
4. **B0 质量地板可能再次 FAIL**：若 20k 生成仍不可辨认，按 C2 规则停止生成侧主张，这本身是有效的负结果，不得用“再跑久一点”绕过。
5. **C1 2 seeds 是主判据**：只有 C1 的 2-seed 均值和 max 判据满足时才 PASS；若预算只允许 1 seed，必须把非劣界改为 +0.020 并明确“单 seed 描述性”，不能声称 0.005 非劣。
6. **不把本协议当“π 架构成功”证据**：F1 即使 GO，也只是“slot-wise 几何生成器值得下一步更大预算”，不构成论文级架构优势结论。

---

## 9. 产物清单与 Phase C 命令模板

| 路径 | 内容 |
|---|---|
| `docs/51_NO-GO分支_F1_VAE特征集合生成器_预注册.md` | 本协议（v1.0 → v1.1 冻结） |
| `docs/52_NO-GO分支_本地准备结果.md` | Phase L 执行结果（数据/代码/bench/pilot） |
| `runs/setgen_prep/protocol_audit.md` | v1.0 独立审计（M1–M17） |
| `pi/models/set_gen.py` | SetGenBackbone 实现 |
| `pi/models/arms_v2.py` | 仅 `build_arm` 工厂注册 setgen |
| `scripts/train_v2_fast.py` | `--arm` + `--init_seed/--data_seed/--shared_init_from` |
| `scripts/_setgen_smoke.py` / `_setgen_bench.py` / `_setgen_fairness.py` | 本地 smoke/bench/fairness |
| `scripts/audit_vae_fallback.py` / `eval_val_flow.py` / `make_blind_sheet.py` / `eval_f1_generator.py` / `f1_verdict.py` | 数据、评测与唯一归档工具链 |
| `runs/setgen_prep/` | Phase L 全部 JSON/MD/PNG 产物 |
| `runs/f1_setgen/` | Phase C 产物：`freeze_manifest.json`、`c1_curve.json`、`c2_r.json`、`c3_metrics.json`、`verdict.json`、生成图 |

**Phase C 命令模板（冻结前不得执行）**：

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"
$cpy = "D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\python\python.exe"
cd D:\Pi

# C1: 每 seed（0/1）× 每臂（setgen/dit）
& $py -u scripts\train_v2_fast.py --arm setgen --data runs\real\qwen15k\latents.npy `
  --split_json runs\real\qwen15k\split_f1_monitor.json --text_npz runs\real\qwen15k\text_emb.npz `
  --init_seed 0 --data_seed 20240101 --shared_init_from dit `
  --steps 20000 --batch 32 --lr 1e-4 --width 560 --depth 12 --heads 8 --text_dropout 0.1 `
  --val_every 1000 --val_batch 32 --save_best --out runs\f1_setgen\c1\setgen_s0
# dit 同命令，仅 --arm dit（--shared_init_from 可省）

# C1 正式评测
& $py -u scripts\eval_val_flow.py --ckpt runs\f1_setgen\c1\setgen_s0\model_best.pt --arm setgen `
  --data runs\real\qwen15k\latents.npy --manifest runs\real\qwen15k\manifest.json `
  --split_json runs\real\qwen15k\split_v2.json --val_offset 256 --val_limit 512 `
  --val_batch 32 --val_seed 20240101 --out runs\f1_setgen\c1\eval_setgen_s0.json
# dit 同命令；两臂配对后写 c1_curve.json

# C2: 128 图/臂
& $cpy -u scripts\sample_v3.py --ckpt setgen=runs\f1_setgen\c1\setgen_s0\model_best.pt `
  --ckpt dit=runs\f1_setgen\c1\dit_s0\model_best.pt --caps_file runs\real\qwen15k\eval_caps_v2.json `
  --n 1 --seeds 0,1,2,3 --steps 40 --cfg 1.0 --save_latents --out runs\f1_setgen\c2\gen
& $py -u scripts\_b0_quality_floor.py --pi-dir runs\f1_setgen\c2\gen\setgen --dit-dir runs\f1_setgen\c2\gen\dit --out runs\f1_setgen\c2_r.json
& $py -u scripts\make_blind_sheet.py --gen setgen=runs\f1_setgen\c2\gen\setgen --gen dit=runs\f1_setgen\c2\gen\dit --out runs\f1_setgen\c2\blind

# G 阶段：512 caption ×1 seed（仅 C2 PASS）
& $cpy -u scripts\sample_v3.py --ckpt setgen=runs\f1_setgen\c1\setgen_s0\model_best.pt `
  --ckpt dit=runs\f1_setgen\c1\dit_s0\model_best.pt --caps_file runs\f1_setgen\caps_c3_512.json `
  --n 1 --seeds 0 --steps 40 --cfg <fixed> --save_latents --out runs\f1_setgen\gen512
& $cpy -u scripts\eval_f1_generator.py --gen setgen=runs\f1_setgen\gen512\setgen --gen dit=runs\f1_setgen\gen512\dit `
  --images_npy runs\c2_go_no_go\images_256.npy --split_json runs\real\qwen15k\split_v2.json `
  --ref_offset 256 --ref_limit 512 --n_boot 1000 --out runs\f1_setgen\c3_metrics.json
```

---

## 10. v1.1 修订记录（对应 `runs/setgen_prep/protocol_audit.md`）

| # | v1.0 问题 | v1.1 冻结口径 |
|---|---|---|
| M1 | S/G 初始化/数据顺序/噪声不一致 | 加 `--init_seed`、`--data_seed`、`--shared_init_from dit`；`scripts/_setgen_fairness.py` 校验前 100 batch 的 indices/z0/t/dropout 一致 + 共享模块初始化逐元素相同；不满足不得进 C1 |
| M2 | “集合结构”语义过强 | S 臂改称“连续坐标 + 几何 attention 的 slot-wise 生成器”；L4 只作实现正确性检查；真正 set-to-set 另立预注册 |
| M3 | C1 用训练监控集 val[:256] | 训练监控 val[:256]；C1 正式评测 val[256:768] 512 张，独立 `scripts/eval_val_flow.py` |
| M4 | 单 seed 的 0.005 非劣 < SD 0.0061 | C1 直接 2 seeds（seed 0/1），PASS 用 mean(Δ)≤+0.005 且 max(Δ_seed)≤+0.020；单 seed 只允许 +0.020 描述性 |
| M5 | 坍塌/30k 扩展阈值不可执行 | 坍塌=20 点 finite + 末 3 点<1.95 + v 每维 std 5% 分位>1e-4；扩展=末 3 点逐点降幅>0.015，两臂从 0 重训 30k |
| M6 | 训练配方不一致（warmup/EMA best/val_every/val_batch） | 明确无 warmup、cosine 从 step1；`model_best.pt`=EMA 0.999；监控 `split_f1_monitor.json` val256、`--val_every 1000 --val_batch 32` |
| M7 | C2 R 公式/盲看/ERROR 未闭合 | 以 `_b0_quality_floor.py` 实际公式为准，R_S/R_G 分臂；64 图盲看=16 caption×4 seed；ERROR/零分母→FAIL；给 Wilson CI |
| M8 | G 阶段 32×16 与 512 张参考 caption 不匹配 | G 阶段分布集=val[256:768] 的 512 条 caption×1 seed；参考=同索引 `images_256.npy`；G2 用 C2 32×4 |
| M9 | CFG/steps 选择无定义/泄漏 | steps=40；CFG∈{1.0,1.5,2.5} 在 test[:32] 上两臂共用同一 CLIP-score 选择；正式 val 禁止重选 |
| M10 | 图像 CMMD/KID 实现不存在 | 新增 `scripts/eval_f1_generator.py`（有偏 RBF MMD² + 有偏多项式 KID-CLIP + caption bootstrap）；不使用 `pi/eval/metrics.py` |
| M11 | KID 双门/无偏 MMD 可为负 | G1 主判据仅 CMMD（有偏、非负）；KID 附录；CMMD_G<1e-8 用绝对差 δ 兜底 |
| M12 | G2 可被低 seed 多样性通过 | G2①/② 均加 seed RMS 守卫 `S≥0.90×G`，两轴 Holm 校正，Bootstrap CI 排除 1.0 |
| M13 | 归档矩阵/STOP 缺失 | §0.4 固定 STOP 定义与唯一归档矩阵；`scripts/f1_verdict.py` 生成 verdict |
| M14 | L7 未测正式配置/预算不自洽 | L7 要求 full step（optimizer+EMA）；4060 实测 w560/d12 b8；4090 正式前实测 b32；预算表分项不叠加 |
| M15 | 冻结清单/隔离不完整 | §7.2 固定 schema：所有代码/脚本/数据 SHA256、git commit、环境、pilot/smoke `non_formal:true` |
| M16 | 把 C2 NO-GO 写成否定函数基元 | 改为“C2 在本项目当前预算下 NO-GO，不构成原则性否定（docs/49 §5）；F1 负结果单独归档” |
| M17 | σ 公式/width 描述与代码不一致 | 冻结 `s_i=mean(σ_i[0],σ_i[1])`；主配置 width=560（a30 π 臂同宽；a30/dit 历史参考 w576，本协议 G 臂按 560 重训）；列出实测参数量 |
