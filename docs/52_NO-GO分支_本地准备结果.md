# 52 NO-GO 分支 F1 执行结果（Phase L 本地就绪 + Phase C 云端正式）

> 日期：2026-11-15　｜　性质：**执行结果**（Phase L 本地就绪门 + Phase C 的 C1/C2 正式结果）
> 依据：[docs/43](43_架构下一步路线图.md) §11（C2 不达标 → 退回“VAE 特征 + 集合生成器”）、[docs/50](50_C2重建GoNoGo_结果.md) §9（NO-GO 分支四条）、[docs/51](51_NO-GO分支_F1_VAE特征集合生成器_预注册.md)（预注册 v1.1）
> 一句话：**Phase L 本地就绪门 L1–L7 全部 PASS；Phase C 在单台 RTX 4090 上执行 C1（2 臂 × 2 seeds × 20k）与 C2（128 图/臂）：C1 = PASS（mean Δ = −0.0038，两臂均不劣），C2 = FAIL（R_S 0.128 / R_G 0.159 均 < 0.30）→ 唯一归档 `F1-NO-GO(generation)`；G 阶段按预注册停止规则未启动。**

---

## 0. 结论先行

| 项 | 结果 | 证据 |
|---|---|---|
| **L1 · 数据/切分** | **PASS** | `latents.npy` (15000,4,32,32) float16、行序与 manifest/split 一致；split 12000/1500/1500 互斥覆盖 0..14999 |
| **L2 · 冻结 VAE 参考** | **PASS** | val[256:768] 512 张 **27.4470 ± 0.1841 dB**（mean±SE）；val64 复算 27.7465 vs docs/50 27.7464（Δ+0.0001 dB） |
| **L3 · 代码/参数匹配** | **PASS** | setgen vs dit 参数量：w560/d12 **+0.35%**、w384/d8 +0.51%、w128/d4 +0.78%（均 ≤±2%）；fwd/bwd 有限 |
| **L4 · 联合置换等变** | **PASS** | 同时置换 (x, μ, σ) 后 max\|diff\| = **2.38e-7**（阈值 1e-4） |
| **L5 · 几何健康** | **PASS** | bias 有限、对称（0）、对角 0；σ=0.5∈[0.25,2.0]；bias_scale=0.1∈(0,0.2]；初始 μ 严格为 8×8 网格 |
| **L6 · 真实数据过拟合 smoke** | **PASS** | qwen15k train[:8] 300 步：首 10 步 1.7397 → 末 50 步 0.6176（ratio **0.355** < 0.5） |
| **L7 · 算力预算** | **PASS** | 4060 **full-step v2** 实测 w560/d12/b8：dit 72.88 / setgen 79.58 ms/it（+9.2%），峰值 1911/1917 MB；w560/d12/b16：74.68/80.99（+8.4%），峰值 2243/2245 MB；20k 同 batch 估算 0.19–0.45 h/臂（详见 §3.5） |
| **Phase C 前置 M1 · 公平性** | **PASS** | shared init 204 个共享参数 max\|diff\|=0.0；前 100 batch 的 indices/z0/t/dropout SHA256 全一致；默认 init 等价性 0.0（详见 §3.6） |
| **Phase C 评测工具链** | **就绪** | `eval_val_flow.py` / `make_blind_sheet.py` / `eval_f1_generator.py` / `f1_verdict.py` 均通过 smoke；正式 C1/C2 由它们产出 |
| **Phase C · C1 val 轴** | **PASS** | 4090 上 2 臂 × 2 seeds × 20k；Δ_0 = −0.004799、Δ_1 = −0.002773、**mean Δ = −0.003786**、max Δ = −0.002773；四臂无坍塌（详见 §5.1） |
| **Phase C · C2 质量地板** | **FAIL** | R_S = **0.1283**、R_G = **0.1586**，均 < 0.30 门槛（独立 FAIL 条件）（详见 §5.2） |
| **Phase C · G 阶段** | **未启动（按停止规则）** | C2 FAIL → 不跑 512 图、不扩预算、不写 C3 |
| **最终归档** | **F1-NO-GO(generation)** | docs/51 §0.4：C1 PASS + C2 FAIL |

**总判定：F1（NO-GO 分支，VAE 特征 + 集合生成器）以 `F1-NO-GO(generation)` 归档。** 即：在冻结 SD1.5 VAE 特征、固定 64 token、20k 步这一预算下，连续坐标 + 几何 bias 的 slot-wise 生成器在 val 轴上**不劣于**（本轮略优于）learned-PE DiT，但**两臂的生成质量都远低于可用门槛**，因此不能主张“集合生成器更好”，也不授权下一阶段更大预算。该结论与 docs/50 的 C2 重建 NO-GO **分开归档**，不构成对函数基元路线的原则性否定。

---

## 1. L1 · 数据与切分审计

脚本：`scripts/audit_vae_fallback.py`（ComfyUI python，因需 diffusers）
产物：`runs/setgen_prep/data/latent_audit.json`（17/17 PASS）

| 检查项 | 实测 | 判定 |
|---|---|---|
| `latents.npy` | `(15000,4,32,32)` float16、122,880,128 B、无 NaN/Inf | PASS |
| `images_256.npy` | `(15000,256,256,3)` uint8、2,949,120,128 B | PASS |
| 行数一致性 | manifest paths=15000 / split n=15000 / latents 行=15000 / images 行=15000 | PASS |
| split 完整性 | train 12000 / val 1500 / test 1500；内部无重复、两两重叠 0、并集恰为 0..14999 | PASS |
| 通道统计（float32 分块+float64 累加） | mean=[0.115034, −0.571635, 0.257307, 0.285221]；std(ddof=1)=[0.903567, 1.080680, 0.828187, 0.704110] | PASS |
| 与 manifest 对照 | max\|Δmean\|=9.03e-7、max\|Δstd\|=7.74e-7（阈值 1e-4） | PASS |
| patchify(4)→unpatchify | float32 随机张量 max\|diff\|=**0.0**（exact equal） | PASS |

> 说明：全量统计用 float16 直接 reduce 会 overflow（实测 std=inf），脚本改为分块转 float32 并用 float64 累加——这是审计脚本必须坚持的口径。

## 2. L2 · 冻结 SD1.5 VAE 参考重建

脚本：`scripts/audit_vae_fallback.py`（同一脚本 stage 2）
产物：`runs/setgen_prep/data/vae_ref_512.json`、`runs/setgen_prep/data/vae_ref_512.md`（6/6 PASS）

| 指标 | val[256:768]（正式，n=512） | val[:256]（监控，n=256） |
|---|---:|---:|
| 逐图 PSNR 均值 (dB) | **27.4470 ± 0.1841 (SE)** | 27.5933 ± 0.2439 (SE) |
| 中位数 (dB) | 26.8724 | 26.9136 |
| 标准差 (dB, ddof=1) | 4.1668 | 3.9022 |
| p5 / p95 (dB) | 21.4714 / 35.0338 | 22.2169 / 34.4380 |
| pooled MSE-PSNR (dB) | 25.7393 | 26.1264 |

- **与 docs/50 的一致性**：同口径 val64 复算 **27.7465 dB** vs docs/50 的 **27.7464 dB**，差 **+0.0001 dB**（精确复现，说明 `latents.npy` float16 存盘→decode 链路无系统偏差）。
- **正式集取值**：val512 比 val64 小样本参考低 **0.2994 dB**（512 张 std 4.17 dB，SE 0.184 dB，属样本差异）。docs/51 v1.1 已把 **val512 的 27.447 dB** 作为正式评测集的 VAE 参考上限，27.72/27.75 dB 只作为 val64/manifest 交叉核对。
- 耗时：脚本总 74.3 s（VAE 加载 3.2 s + decode/PSNR 68.1 s）；4060 8.59 GB 上 batch32 OOM，按预案降 batch16（峰值 6.79 GB），结果正常。

## 3. L3–L7 · 代码、冒烟与本机预算

脚本：`scripts/_setgen_smoke.py`、`scripts/_setgen_bench.py`
产物：`runs/setgen_prep/smoke/smoke.json`、`runs/setgen_prep/smoke/bench_local.json`（v1）与 `bench_local_v2.json`（v2）；Lead 复核跑 `smoke_lead.json` / `smoke_lead_accept.json` 也全 PASS。

### 3.1 L3 参数量与梯度

| 配置 | dit 参数 | setgen 参数 | 相对差 |
|---|---:|---:|---:|
| w128 / d4 / h4 | 1,640,768 | 1,653,569 | +0.78% |
| w384 / d8 / h6 | 26,873,152 | 27,009,345 | +0.51% |
| w560 / d12 / h8（正式主配置） | 84,471,584 | 84,768,641 | **+0.35%** |

- forward/backward：输入 `(2,64,64)` → 输出 `(2,64,64)`，输出/全部 83 个梯度张量有限；adaLN-Zero + out 零初始化下初始 `|v|max=0.0`（严格恒等起点）。

### 3.2 L4 置换等变

- 联合置换 `(x, μ, σ)`（共享 μ/σ 与 per-batch μ/σ 两种形式）max|diff| = **2.384e-7**（阈值 1e-4）。
- 测试时对 Fourier 末层/ada/out 注入非零小扰动，确认 Fourier 与几何 bias 真实参与计算（否则输出恒 0 会使测试无意义）。

### 3.3 L5 几何健康

- bias shape `(1,1,64,64)`、finite=true、对称误差 0、对角 0；σ=0.5、bias_scale=0.1；极端 `dmu/log_sigma` 下 clamp 行为 PASS；初始 μ 严格等于 8×8 网格。

### 3.4 L6 真实数据 300 步过拟合

| 项 | 实测 |
|---|---:|
| 数据 | qwen15k `split_v2.train[:8]`（indices [0,4,5,6,9,12,13,14]） |
| 模型 | w128 / d4，batch8，lr 2e-3，300 步 |
| 首 10 步 loss 均值 | 1.7397 |
| 末 50 步 loss 均值 | 0.6176 |
| ratio | **0.355**（阈值 <0.5） |
| Lead 独立复核 | `smoke_lead_accept.json`：ratio **0.378**（0.355/0.378 均 <0.5；GPU 非确定性带来小差异，判定稳定 PASS） |
| 耗时 | 5.9 s（4060） |

> 这只证明“实现能拟合真实 latents、无梯度死锁”，不是泛化/生成结果。

### 3.5 L7 本机 bench（RTX 4060 Laptop，v2 完整 step）

测量口径：`zero_grad → forward → backward → grad_clip → optimizer.step → scheduler.step → EMA(every 10)`；bf16 autocast、warmup=5 / iters=20、`torch.cuda.synchronize`；**不含 dataloader 与 CLIP 文本编码**。脚本：`scripts/_setgen_bench.py`（v2），产物：`runs/setgen_prep/smoke/bench_local_v2.json`；v1 的 fwd+bwd 旧数字保留在 `bench_local.json`，仅作参考。

| 配置 | dit | setgen | setgen/dit | 峰值显存（dit/setgen） |
|---|---:|---:|---:|---:|
| w384/d8/b8 | 33.94 ms/it | 39.04 ms/it | 1.15× | 622 / 626 MB |
| w384/d8/b16 | 35.07 ms/it | 38.43 ms/it | 1.10× | 739 / 744 MB |
| **w560/d12/b8（正式主配置）** | **72.88 ms/it** | **79.58 ms/it** | **1.09×** | **1911 / 1917 MB** |
| w560/d12/b16 | 74.68 ms/it | 80.99 ms/it | 1.08× | 2243 / 2245 MB |

- 全部配置无 OOM；w560/d12 是正式宽度/深度，表中 b8/b16 是 4060 本地可跑 batch，正式 batch32 必须在 4090/5090 上实测。4060 上 w560/d12/b8 的 20k 步同 batch 估算约 **0.40 h/臂**（setgen 约 0.44 h），b16 约 0.41–0.45 h；4060 全范围 0.19–0.45 h/臂。
- 4090/5090 的 4–5× 只是**保守外推**（JSON 字段标 `NONFORMULA`，不是实测）；正式训练前必须在服务器实测 `w560/d12/batch32` 的 step 时间并回填 docs/51 §6。
- 与 model-eng 的 task-4 报告一致：完整 step 比 v1 fwd+bwd 慢约 1.4–1.6×，但显存仍远低于 8 GB，4060 本地只承担 smoke/bench，不承担正式 20k。

### 3.6 Phase C 前置 M1 · S/G 公平性

脚本：`scripts/_setgen_fairness.py`；产物：`runs/setgen_prep/smoke/fairness.json`（`all_pass=true`）。

| 检查 | 实测 | 判定 |
|---|---|---|
| w560/d12 共享初始化 | dit 84,471,584 / setgen 84,768,641 参数；共享 key **204** 个，copied **204**，max abs diff=0.0；setgen 独有 7 个 key（`dmu`/`log_sigma`/`bias_raw`/`fourier.*`）相对 plain setgen 的 max diff=0.0；dit 独有仅 `pos` | PASS |
| data stream（前 100 batch） | `data_seed=0`、batch=8、dropout p=0.1：indices / z0 / t / dropout 的 SHA256 两两一致；combined `4ecefdf5eb47ac427ebbc5e70f7c050418290757b6d43b2e1fba02a6be84c3b9`；index/z0/t max diff 全 0；两个流均 7 次 dropout | PASS |
| 默认 init 等价性 | `default_path_max_abs_diff=0.0`；同 `init_seed` 两次构建 max diff=0.0 | PASS |
| σ 公式 | 代码实际 `sig = sigma.mean(dim=-1)`（各向同性），未改代码；docs/51 v1.1 §3.1 已按此写 | PASS |

> 结论：M1 公平性前置门 PASS；正式 C1 两臂必须带 `--init_seed {0,1} --data_seed {20240101+seed} --shared_init_from dit`（G 臂可省 `--shared_init_from`），且 `model_best.pt` 是 EMA 权重。

## 4. 本地端到端 pilot 与采样冒烟（非正式）

| 项 | 命令/产物 | 结果 |
|---|---|---|
| setgen 300 步真实数据 pilot | `scripts/train_v2_fast.py --arm setgen --data runs/real/qwen15k/latents.npy --split_json ... --text_npz ... --steps 300 --batch 8 --width 128 --depth 4` → `runs/setgen_prep/pilot/setgen_pilot/` | RESULT OK；300 步 9 s（33.9 it/s）；train loss 2.01→1.59；val 2.0019→1.9975（300 步不构成收敛结论） |
| DiT 同配置对照 | `runs/setgen_prep/pilot/dit_pilot/` | RESULT OK；300 步 7 s（42.7 it/s）；val 2.0019→1.9973；两臂 300 步曲线几乎重合（预期：预算太短） |
| 端到端采样 | `scripts/sample_v3.py`（ComfyUI python）用 setgen pilot ckpt 生成 2 图 → `runs/setgen_prep/smoke/sample_smoke/` | DONE；VAE 解码成功，2 张 256² 图；证明 `ckpt → build_arm("setgen") → 采样 → VAE decode` 全链路可用 |

> 以上全部是 **pilot/smoke**，不得进入正式表（docs/51 冻结规则）。

## 5. Phase C 状态（已执行：2026-11-15，云端单台 RTX 4090）

- **服务器**：用户提供的单台 RTX 4090（Ubuntu 22.04，驱动 590.44，24 GB 显存），经 Cephalon WebSSH 接入；训练代码/数据通过本机 → WebSSH 通道上传。
- **执行范围**：C1（2 臂 × 2 seeds × 20k）→ C2（B0 质量地板 128 图/臂）。**G 阶段（512 caption）按预注册未启动**（C2 FAIL 触发停止规则）。
- **最终归档**：`F1-NO-GO(generation)`（docs/51 §0.4 唯一归档矩阵：C1 PASS + C2 FAIL）。
- **C1 通过不构成生成侧结论**：C1 只回答“val 轴是否不劣”；C2 才回答“生成是否可用”，而 C2 两臂都 FAIL。

### 5.0 Phase C 结论（正式数字）

| 项 | 结果 | 说明 |
|---|---|---|
| **C1 · val 轴** | **PASS** | mean(Δ) = **−0.003786**，max(Δ_seed) = **−0.002773**，两臂均无坍塌 |
| **C2 · 质量地板** | **FAIL** | R_S = **0.1283**、R_G = **0.1586**，两者均 < 0.30 门槛（这是与盲看并列的**独立 FAIL 条件**） |
| **G 阶段** | **NOT_RUN** | 按 docs/51 §0.3「C2 FAIL → 停止 F1 的生成侧主张」；不跑 512 图、不扩预算、不写 C3 |
| **归档** | **F1-NO-GO(generation)** | 由 `scripts/f1_verdict.py` 从 JSON 唯一生成（云端 `runs/f1_setgen/verdict.json`） |

### 5.1 C1 · val 轴（正式，2 seeds × 2 臂 × 20k）

评测口径：docs/51 §0.3 —— 独立 `scripts/eval_val_flow.py`，val[256:768] 512 张、batch 32、val_seed 20240101、1000 次 paired bootstrap；权重为 `model_best.pt`（EMA 0.999）。

| 臂 / seed | val-flow-loss mean | 95% CI | median | std | v·std p05（坍塌守卫） |
|---|---:|---|---:|---:|---:|
| dit_s0 | **1.088731** | [1.073169, 1.104615] | 1.117999 | 0.190420 | 0.8017 |
| setgen_s0 | **1.083932** | [1.068830, 1.100384] | 1.111909 | 0.185794 | 0.7786 |
| dit_s1 | **1.092595** | [1.076817, 1.108894] | 1.121193 | 0.190290 | 0.7862 |
| setgen_s1 | **1.089822** | [1.075228, 1.105785] | — | — | 0.7636 |

- **Δ_seed0 = −0.004799**、**Δ_seed1 = −0.002773**（setgen − dit）；**mean(Δ) = −0.003786**、**max(Δ) = −0.002773**。
- 判据：PASS 要求 mean(Δ) ≤ +0.005 且 max(Δ_seed) ≤ +0.020 且两臂无坍塌 → **全部满足**。
- 坍塌检查：四臂 20 个 val 点全部 finite；18k/19k/20k 三个点均 < 1.95；速度场每维 std 的 5% 分位 0.76–0.80 ≫ 1e-4 → **无坍塌**。
- **诚实解读**：setgen 的 val-flow-loss 在两个 seed 上都略低于 DiT（差 0.3–0.4%）。Δ 的绝对值远小于两臂自身的 seed 间波动（1.0887 vs 1.0926，差 0.0039），**因此这是“统计上不劣且略优”，不是“集合结构带来增益”**。

### 5.2 C2 · 质量地板（正式，128 图/臂）

口径：docs/51 §0.3 + `scripts/_b0_quality_floor.py`（与 docs/47 B0 同口径）—— `eval_caps_v2.json` 32 caption × seeds 0–3 × 40 步 × CFG 1.0。

| 臂 | R = median(cross-caption RMS) / median(same-caption seed RMS) | 同 caption 换 seed RMS 中位 | 跨 caption RMS 中位 | 判据 | 结论 |
|---|---:|---:|---:|---|---|
| setgen (S) | **0.1283** | 1.2281 | 0.1576 | ≥0.50 PASS / ≥0.30 GRAY | **FAIL** |
| dit (G) | **0.1586** | 1.2432 | 0.1971 | ≥0.50 PASS / ≥0.30 GRAY | **FAIL** |

- **两个臂都远低于 0.30**：R ≈ 0.13/0.16 意味着“换 caption 的潜变量差异”只有“换 seed 的差异”的 1/6——**20k 预算下模型输出几乎与 caption 无关**，与 docs/47/48 对 20k 模型的既有观测（跨 caption RMS 0.10–0.20 vs 换 seed 1.19–1.21、文本条件极弱）一致。
- 因 R<0.30 是 docs/51 §0.3 列明的**独立 FAIL 条件**，C2 判定为 FAIL；盲看（`runs/f1_setgen/c2/blind/blind_sheet.png`，云端实例）未再要求人工评分（但已生成，可作为“生成不可辨认”的视觉补充证据）。
- **描述性差异（允许记录）**：R_S (0.1283) < R_G (0.1586)，即 setgen 在“caption 敏感度”这一维上**更弱**；由于两臂都 FAIL，不得据此作任何架构主张。

### 5.3 训练与算力实测（4090）

| 项 | dit | setgen |
|---|---|---|
| 20k 步耗时 | 32 min（10.2–10.7 it/s） | 38 min（8.8–9.5 it/s，+9–10%） |
| 峰值显存 | ~3.9 GB | ~3.9 GB |
| 参数（w560/d12） | 84,471,584 | 84,768,641（+0.35%） |

- 20k 步远低于 docs/51 登记预算（≤1.5 h/臂），**未触发 STOP 的预算条款**。
- **C1 扩展规则被触发但未执行**：四臂 `best_step=20k`，且 17k→18k/18k→19k/19k→20k 的逐点 val 降幅为 0.0202–0.0297（均 > 0.015），满足 docs/51「两臂一起从 0 重训 30k」的触发条件；**本次未跑 30k**，因为 C2 已判 FAIL，而 §0.3 对 C2 FAIL 规定「不扩预算」。该 30k 扩展仍然挂起，若将来要启用必须另立口径（新的 30k 模型需要自己的 C2，不能沿用本次 20k 的 C2 结论）。**此为对预注册执行顺序的偏离，在此显式记录。**
- C2 采样（256 图，40 步）+ 盲看 sheet + 指标：并行执行，GPU 利用率 99%。

### 5.4 与预注册的一致性核对

| 预注册条款 | 执行情况 |
|---|---|
| C1：2 seeds × 2 臂 × 20k、同 init/data seed、setgen 从 dit 共享初始化 | ✅ 全部执行（共享初始化实测拷贝 204 个参数张量，max abs diff = 0.0） |
| C1：独立 `eval_val_flow.py`、val[256:768]、batch 32、seed 20240101、1000 次 bootstrap | ✅ |
| C1：Δ 判据 + 坍塌定义 | ✅ PASS（§5.1） |
| C1：扩展规则（只一次，30k） | ⚠️ 触发但未执行（见 §5.3，显式偏离记录） |
| C2：128 图/臂、32 caption × 4 seed、40 步、CFG 1.0、R 公式以 `_b0_quality_floor.py` 为准 | ✅ 执行（§5.2） |
| C2：盲看 64 图/臂 + 两名评审 | ⚠️ sheet 已生成，**未做人工评分**（R<0.30 已独立判 FAIL，评分不再影响归档） |
| G 阶段：仅 C2 PASS 时执行 | ✅ 未执行（按停止规则） |
| 唯一归档矩阵与 `f1_verdict.py` | ✅ `F1-NO-GO(generation)` |
| 不写 C3 Gaussian / 不做 D2 D3 / 不追 40k-80k | ✅ 均未做 |

### 5.5 数据与环境完整性（云端侧实测）

| 项 | 校验 |
|---|---|
| `latents.npy` 上传后 MD5 | `1ee53304401c89ed751ec9def338e95a`（与本机逐位一致，122,880,128 B） |
| `text_emb.npz` | 云端用 CLIP-L（hf-mirror 拉取 openai/clip-vit-large-patch14）重算 15,000 条，1,799,518,004 B；**与本机文件字节数一致但 MD5 不同**（float16 累加与平台差异），形状/dtype 一致 |
| 参考图 512 张 | 本机按 val[256:768] 导出 PNG → 云端 md5 `5d93c1e7ce830fc7cbf1c5868d4c24cd`，与本机一致 |
| 云端环境 | torch 2.7.1+cu126 / diffusers 0.29.1 / transformers 4.38.2（用户级 pip，无 root） |
| 代码冻结 | git commit `5f81173`（F1 代码 + docs/51 v1.1 + docs/52 冻结），`runs/f1_setgen/freeze_manifest.draft.json` 的必需文件 0 缺失 |

### 5.5.1 云端原始产物**尚未回传**（重要边界）

本节的 C1/C2 数字来自云端脚本的**实际执行输出**（已在会话内逐位转录进 `runs/f1_setgen/{c1_curve,c2_r,verdict}.json`），但**云端原始文件**（4 份 `eval_*.json` 的逐图 loss、4 份 `val_loss.csv` 曲线、C2 的 256 张生成图与 `latents.npy`、盲看 sheet、**4 个 `model_best.pt`（唯一副本，~1.3 GB）**）**仍留在云端实例磁盘上，尚未回传本机**。

原因（2026-11-16 10:20 经端脑云 API 实测）：实例 `2121906736830234624` 是 **7 小时周套餐（`wt_time_plan`）**，可用窗口 2026-11-15 18:07:47 起、**01:07:47 到期自动关闭**（`close_way: expired`），容器随即销毁（WebSSH 入口 502）；**磁盘按平台承诺保留到 2026-11-19 01:09**（控制台显示「2 天 14 小时后释放」）。但重开需要一台空闲 GPU，而该显卡已被他人占用：`operate_type=4`（MACHINE_WITHOUT_GPU）返回 `30011 当前应用状态不允许该操作`，`operate_type=2`（MACHINE）返回 `50000 mission_kind not found`，用户 10:02 的新开机尝试 3 秒即失败。

**因此：**
- 归档结论本身**不受影响**——C1/C2 的数值、判据、扩展规则触发判定与 `F1-NO-GO(generation)` 已固定在本仓库 JSON 与本文件 §5.0–§5.4 中；
- 但**四个 checkpoint 可能永久丢失**（若在 2026-11-19 01:09 前无法重开），届时**不可复现、不可重跑 C2**；
- 恢复步骤与回传通道已写死在 `runs/f1_setgen/README_artifacts.md` §5.2 与 `scripts/f1_pack_artifacts.sh`、`scripts/f1_serve_artifacts.sh`、`scripts/emit.sh`。

### 5.6 评测工具链 smoke（全部非正式，Phase L 阶段）

| 工具 | 冒烟产物 | 实测摘要 | 判定 |
|---|---|---|---|
| `scripts/eval_val_flow.py` | `runs/setgen_prep/smoke/eval_val_flow_smoke.json` | dit_pilot val[256:768] 512 张：mean **1.987798**、median 1.934509、std 0.263173、bootstrap 95% CI(mean) [1.965682, 2.009412]；全 val 1500 复现 dit **1.997292** / setgen **1.997473**，与 pilot `val_loss.csv` 完全一致 | PASS |
| `scripts/make_blind_sheet.py` | `runs/setgen_prep/smoke/blind_sheet/` | 16 caption ×4 seed = **64 图/臂，128 图**；`blind_key.csv` 128 行、`blind_scores.csv` 128 行（UTF-8 无 BOM）；sheet 1338×2666，无标签、固定 seed 洗牌；manifest arms=`setgen,dit` | PASS |
| `scripts/eval_f1_generator.py` | `runs/setgen_prep/smoke/eval_f1_smoke.json` | 合成 32 caption×4 seed=128/臂：CMMD setgen **0.014364** vs dit **0.015017**，ratio **0.9565**，95% CI [0.9095, 1.0143]；KID-CLIP 附录 9.375e-5 vs 9.846e-5；CLIP-score 0.2799 vs 0.2821；latent R 0.9998/0.9987（pilot 未训练，R 无科学意义） | PASS（机制） |
| formal-shape 检查 | `runs/setgen_prep/smoke/eval_f1_smoke_512x1.json` | 512 groups ×1 seed/臂；CMMD ratio 1.0617，CI [1.0391, 1.0845]；仅证明 512 组可跑，不是 C3 结果 | PASS（机制） |

> 以上 smoke 的数字全部来自 **pilot / 合成样本**，不得进入正式表，也不得据此写“setgen 更好/更差”。

## 6. 诚实边界

1. **C1 PASS 不等于 F1 成功**：C1 只证明「集合结构在 val-flow-loss 上不劣于 learned-PE DiT」（本轮甚至略优 0.3%）；C2 质量地板 FAIL 说明**两臂在 20k 预算下都没有产出可辨认、与 caption 相关的图像**，因此 F1 的生成侧主张终止，归档为 **F1-NO-GO(generation)**。
2. **R < 0.30 的根因是 20k 预算下的文本条件弱，不是 setgen 特有**：dit 的 R 同样只有 0.1586；这与 docs/47/48 的既有观测一致。因此本结论**不能**外推为「集合生成器无效」——它说明的是「在冻结 VAE 特征 + 64 token + 20k 步这个预算下，生成侧还不可用」。
3. **L2 的 27.447 dB 是冻结 VAE 的上限**：F1 的 S 臂输出最终也经同一 VAE 解码，任何生成质量不会超过该重建上限；这不是模型性能，是表征上限。
4. **300 步 pilot 无学习结论**：两臂 val 都在 2.00 附近，只用于验证训练链路；不可用它判断架构。
5. **L7 是 4060 小 batch 外推**：4090 真实 batch32 的吞吐可能因 flash-attn 路径不同而偏离 4–5×；Phase C 首日必须用实际 step 时间回填预算。（本轮 4090 实测已回填，见 §5.3。）
5. **qwen15k 为合成分布、256² 为算力受限分辨率**：与 docs/45/50 的边界相同，不得外推真实照片域。
6. **`setgen` 的“集合”是受控近似**：K 固定 64、μ/σ 为每槽位可学习元数据（非生成目标）；不检验变长/自适应 K/任意分辨率；这些必须另立预注册（docs/51 §8 已写）。
7. **L7 v2 仍不是端到端吞吐**：full-step 不含 dataloader、CLIP 文本编码和日志 I/O；4090 的 batch32 数字仍是外推，正式前必须在服务器实测。
8. **评测 smoke 不是科学结果**：`eval_f1_smoke.json` 用的是 300 步 pilot / 合成样本，`eval_f1_smoke_512x1.json` 只验证 512 组形状；不得把 CMMD/KID 的 smoke 差异写成 setgen 优劣。盲看 smoke 也没有人工评分，不产生可辨认率。

## 7. 复现命令

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"
$cpy = "D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\python\python.exe"
cd D:\Pi

# L1–L2 数据 + VAE 审计（ComfyUI python）
& $cpy -u scripts\audit_vae_fallback.py

# L3–L6 smoke
& $py -u scripts\_setgen_smoke.py

# L7 bench v2（full step；默认写 bench_local_v2.json）
& $py -u scripts\_setgen_bench.py

# 300 步真实数据 pilot（非正式）
& $py -u scripts\train_v2_fast.py --arm setgen --data runs\real\qwen15k\latents.npy `
  --split_json runs\real\qwen15k\split_v2.json --text_npz runs\real\qwen15k\text_emb.npz `
  --steps 300 --batch 8 --lr 1e-4 --width 128 --depth 4 --heads 4 --text_dropout 0.1 `
  --val_every 100 --val_batch 32 --save_best --out runs\setgen_prep\pilot\setgen_pilot

# 端到端采样冒烟（ComfyUI python）
& $cpy -u scripts\sample_v3.py --ckpt setgen=runs\setgen_prep\pilot\setgen_pilot\model_best.pt `
  --caps_file runs\setgen_prep\smoke\smoke_caps.json --n 1 --seeds 0 --steps 4 --cfg 1.0 `
  --out runs\setgen_prep\smoke\sample_smoke

# M1 公平性（共享初始化 + 前 100 batch 数据流 SHA256）
& $py -u scripts\_setgen_fairness.py

# C1 独立评测 smoke（val[256:768] 512 张）
& $py -u scripts\eval_val_flow.py --ckpt runs\setgen_prep\pilot\dit_pilot\model.pt --arm dit `
  --data runs\real\qwen15k\latents.npy --manifest runs\real\qwen15k\manifest.json `
  --split_json runs\real\qwen15k\split_v2.json --val_offset 256 --val_limit 512 `
  --val_batch 32 --val_seed 20240101 --n_boot 1000 `
  --out runs\setgen_prep\smoke\eval_val_flow_smoke.json

# C2 盲看 smoke（setgen/dit 各 128 张合成 pilot 图）
& $py -u scripts\make_blind_sheet.py --gen setgen=runs\setgen_prep\smoke\eval_f1_inputs\setgen `
  --gen dit=runs\setgen_prep\smoke\eval_f1_inputs\dit --out runs\setgen_prep\smoke\blind_sheet `
  --n_captions 16 --seeds 0,1,2,3 --seed 20240101 --thumb 160 --cols 8

# G 阶段指标 smoke（ComfyUI python，需 transformers/CLIP）
& $cpy -u scripts\eval_f1_generator.py --gen setgen=runs\setgen_prep\smoke\eval_f1_inputs\setgen `
  --gen dit=runs\setgen_prep\smoke\eval_f1_inputs\dit --images_npy runs\c2_go_no_go\images_256.npy `
  --split_json runs\real\qwen15k\split_v2.json --ref_offset 256 --ref_limit 512 `
  --clip_dir D:\Pi\.cache\clip-vit-large-patch14 --n_boot 1000 `
  --out runs\setgen_prep\smoke\eval_f1_smoke.json

# Phase C 冻结清单 draft（默认只生成 draft；正式前需 git 干净后用 --phase_c）
& $py -u scripts\make_freeze_manifest.py
```

## 8. 产物清单

| 路径 | 内容 |
|---|---|
| `scripts/audit_vae_fallback.py` | L1/L2 审计脚本 |
| `scripts/_setgen_smoke.py` | L3–L6 smoke |
| `scripts/_setgen_bench.py` | L7 本机 bench（v2 full step） |
| `scripts/_setgen_fairness.py` | M1 公平性检查 |
| `scripts/eval_val_flow.py` | C1 独立 val-flow-loss 评测 |
| `scripts/make_blind_sheet.py` | C2 盲看 sheet 生成 |
| `scripts/eval_f1_generator.py` | G 阶段 CMMD/KID/CLIP 指标 |
| `scripts/f1_verdict.py` | C1/C2/G 唯一归档与 verdict 生成 |
| `scripts/make_freeze_manifest.py` | Phase C 冻结清单生成器 |
| `runs/setgen_prep/data/latent_audit.json` | 数据/切分审计（17/17 PASS） |
| `runs/setgen_prep/data/vae_ref_512.json/.md` | 冻结 VAE val512/val256 PSNR |
| `runs/setgen_prep/smoke/smoke.json` | model-eng smoke（全 PASS） |
| `runs/setgen_prep/smoke/smoke_lead.json` | Lead 复核 smoke（全 PASS） |
| `runs/setgen_prep/smoke/smoke_lead_accept.json` | Lead 最终独立复核（L3–L6 全 PASS，ratio 0.378） |
| `runs/setgen_prep/smoke/fairness_lead_accept.json` | Lead 独立公平性复核（all_pass=true） |
| `runs/setgen_prep/smoke/eval_val_flow_lead_accept.json` | Lead 独立 C1 评测 smoke（64 图） |
| `runs/setgen_prep/smoke/eval_f1_lead_accept.json` | Lead 独立 G 指标 smoke（点估计与 eval-eng 一致） |
| `runs/setgen_prep/smoke/blind_lead_accept/` | Lead 独立盲看 sheet 复核（与 eval-eng 版本 SHA256 相同） |
| `runs/setgen_prep/smoke/bench_local.json` | 4060 v1 bench（fwd+bwd，仅参考） |
| `runs/setgen_prep/smoke/bench_local_v2.json` | 4060 v2 full-step bench（L7 正式证据） |
| `runs/setgen_prep/smoke/fairness.json` | M1 公平性（all_pass=true） |
| `runs/setgen_prep/smoke/eval_val_flow_smoke.json` | C1 评测 smoke |
| `runs/setgen_prep/smoke/blind_sheet/` | C2 盲看 smoke（setgen/dit 各 64 图） |
| `runs/setgen_prep/smoke/eval_f1_smoke.json` | G 指标 smoke（合成 128/臂） |
| `runs/setgen_prep/smoke/eval_f1_smoke_512x1.json` | G 指标 formal-shape 512 组 smoke（非正式） |
| `runs/setgen_prep/pilot/setgen_pilot/`、`dit_pilot/` | 300 步真实数据 pilot（非正式） |
| `runs/setgen_prep/pilot/pilot_manifest.json` | pilot 清单（non_formal=true，含命令/SHA256） |
| `runs/setgen_prep/smoke/sample_smoke/` | 端到端采样冒烟图 |
| `runs/setgen_prep/protocol_audit.md` | docs/51 v1.0 独立审计报告（见 docs/51 v1.1 修订记录） |
| `runs/f1_setgen/caps_c3_512.json` + `.meta.json` | G 阶段 512 caption 清单（val[256:768]，含 sha256/rows） |
| `runs/f1_setgen/freeze_manifest.draft.json` | Phase C 冻结清单 draft（phase_c_ready=false） |
