# 55 Step 1 · patch=2 / w768-d16 / 50k DiT 单臂：生成地板「造尺子」预注册（v1.0 冻结版）

> 日期：2026-11-18　｜　性质：**预注册（v1.0 冻结版；本文件冻结后，Step 1 的配置/判据/停止规则不得修改；偏离必须写入 `runs/genfloor/dit_p2_s0/deviation_log.md`）**
> 依据：[docs/54](54_π训练架构最优路线.md) §5 Step 1、§7、§8；[docs/53](53_生成地板前置筛查_预注册.md) §10；[docs/48](48_B0_C_A30执行结果与裁决.md)；[docs/52](52_NO-GO分支_本地准备结果.md) §5.3；结构参照 [docs/49](49_C2重建GoNoGo_预注册.md)、[docs/51](51_NO-GO分支_F1_VAE特征集合生成器_预注册.md)
> 一句话：**在「20k 步 / 12k 图 / 64 token / 84M」这一档的本机非正式结论（docs/53 §10）指向"生成地板未过"之后，Step 1 用一个更强的 DiT 单臂把 token 带宽拉回标准（patch 4→2，256 token × 16 维），同时把容量升到 w768/d16、把预算拉到 50k；它不评架构，只回答"这条栈在 qwen15k 合成域 / 256² / 12k 训练图预算内能不能生成可辨认、且对 caption 有反应的图像"，为后续任何 π vs DiT 比较造一把可复用的尺子。**
>
> **状态：v1.0 冻结 · 正式 run 启动前 0 个正式 run · 本文指标除已登记的 20 步 preflight 外，均为"待执行/预期"，不含任何 Step 1 结果数字。**

| 版本 | 日期 | 状态 | 说明 |
|---|---|---|---|
| v0.1 | 2026-11-18 | 草案（未冻结） | 初稿：按 docs/54 §5 Step 1 起草；判据/配置/降级/预算/边界待 Lead 与用户确认（§12 的 T1–T8） |
| **v1.0** | **2026-11-18** | **冻结版** | Lead 签认：T1–T8 已关闭（§12），20 步 D0/D1 preflight 已登记（§3.5/§4.1），正式 run 使用 D1 档（true b32 + gradient checkpointing，`non_formal:false`，但本机 4060 结果仍须 4090 复核） |

---

## 0. 先登记：唯一问题、判据与授权范围

### 0.1 唯一问题

> **在 qwen15k 合成域、256²、split_v2 的 12,000 张训练图、单卡（本机 RTX 4060 Laptop 8GB）预算内，把 DiT 的 token 带宽从 patch=4（64 token × 64 维）拉到 patch=2（256 token × 16 维），并同步升容量到 width=768 / depth=16、训练 50,000 步、目标 batch=32 之后，模型能否产出 `R_CFG1.0 ≥ 0.30` 且盲看 `≥ 50%` 可辨认的图像？**

- 若能 → 记为 **STEP1-PASS（生成地板过门）**：获得后续生成侧对照可用的"尺子"；但只授权 **正式复现 + 写下一阶段预注册**，不授权任何架构优劣主张（§0.4）。
- 若不能 → 记为 **STEP1-FAIL**：承认"该栈在此预算下不可生成"，按 docs/54 §5 Step 1 出口转方法论/负结果叙事；**不把 50k 继续往上扩，也不加任何模块**（§6）。

> 本协议**不回答**"π vs DiT 谁更好"、不回答"函数基元/集合生成是否有效"、不回答"patch=2 单独贡献多少"——Step 1 只有一个 DiT 臂，是"造尺子"，不是"评架构"。

### 0.2 判定规则（先登记，后执行）

**唯一主判据（G-STEP1）——三项全部满足才 PASS，任一项不满足即 FAIL：**

| 项 | 判据 | 测量口径（冻结） |
|---|---|---|
| **① R（caption 敏感度粗代理）** | **`R_CFG1.0 ≥ 0.30`** | `R = median(同 seed 跨 caption latent RMS) / median(同 caption 换 seed latent RMS)`；`eval_caps_v2.json` **32 条 caption × seeds 0–3 × 40 步 × CFG 1.0 = 128 个 latent**；由 `scripts/eval_b0_cfg_sweep.py` 生成并计算（公式与 `scripts/_b0_quality_floor.py` 完全一致） |
| **② 盲看可辨认度** | **`dit_p2_s0` 的 64 图盲看可辨认比例 ≥ 50%** | `scripts/make_blind_sheet.py`：`eval_caps_v2` 前 **16 条 caption × seeds 0–3 = 64 图/臂**；两名评审独立对每图打 0/1"可辨认出 caption 描述的主体/场景"；**每名评审各自的可辨认比例均 ≥ 50%**（保守口径）；同时报合并比例与 Wilson 95% CI |
| **③ seed 多样性守卫（防"退化换分"）** | **`same_caption_seed_rms.median ≥ 0.90 × 1.1700 = 1.053`**，且 `> 1e-6` | 同一 CFG 1.0 的 128 个 latent 上计算；1.1700 为 `dit_base_s0` CFG 1.0 的 same-caption seed RMS 中位数（docs/53 §9.2，既有基线实测，不是 Step 1 结果）。若低于阈值，即使 R≥0.30 也判 **FAIL（退化换分）** |

**辅助报告（不参与过门）：**

- **CFG 2.5 的 R**：只报数、只作诊断。**即使 CFG 2.5 的 R ≥ 0.30，也不能替代 CFG 1.0 判据、不能改判**（docs/53 §9.3 已证 CFG 可把 R 刷高而不改善画质）。
- **val-flow loss**：全量 val 1500（`split_v2.json`）的 mean / median / std / pooled；只作训练过程监控与坍塌检测，**不作生成质量判据**（docs/43 §10、docs/53 §10）。
- **same-caption seed RMS / cross-caption RMS 原始值**：必须与 R 一起报出；不允许只报 R。
- **图**：每 CFG 至少 1 张 caption0 的 seed0–3 网格，供人工目视辅助判断（不替代盲评）。

### 0.3 唯一归档矩阵

| 条件 | verdict | 后续 |
|---|---|---|
| 50k 完整跑完 + ①②③全过 | **STEP1-PASS** | 授权正式复现（4090 b32）+ 下一阶段预注册 |
| 50k 完整跑完 + ①②③任一不过 | **STEP1-FAIL** | 按 docs/54 §5 Step 1 出口转方法论/负结果；不扩预算、不加模块 |
| 任一 STOP 触发（NaN/塌陷/超时/OOM 不可恢复，见 §6） | **STEP1-STOP** | 记录原因；不得用缩短预算的结果声称 PASS |
| 评测/冻结/工具链未通过（§8 前置门） | **INVALID** | 修好后从 0 重跑；已跑的记为 smoke，不进入结果表 |
| D2（b16×grad_accum2）得到的结果 | 上述 verdict 前加 **`LOCAL-`** 前缀并标 `non_formal:true` | 只能作为本地预筛；PASS 只授权 formal b32 复现，不直接作为正式"地板过门"引用 |

- **不设 GRAY 档**：本协议只有 PASS / FAIL / STOP / INVALID，避免"接近 0.30"在事后被解释为通过。边界值按登记公式与 Wilson CI 原样报告，不做事后调阈值。
- `scripts/_b0_quality_floor.py` / `eval_b0_cfg_sweep.py` 的 `b0_verdict` 是 B0 旧三档（PASS≥0.50 / GRAY 0.30–0.50 / FAIL<0.30），**Step 1 判据以本表数值 R≥0.30 为准**，不得把旧字段 `GRAY` 误读成 Step 1 FAIL。

### 0.4 过门只授权什么、不授权什么

**STEP1-PASS 只授权：**

1. 用**同一冻结配置**在 RTX 4090 / batch 32 上做一次**正式复现**（若本机是 D2，则这一步是必须的；若本机是 D0/D1 真 b32，则按 docs/54 §8 也需 4090 复核后才可作正式引用）；
2. 写下一阶段预注册（Step 2 数据规模 / 或后续 π vs DiT 对照）。

**STEP1-PASS 不授权：**

- 不授权宣称"π 架构输/赢 DiT"——本协议只有 DiT 单臂；
- 不授权宣称"patch=2 本身带来了收益"——本配置同时改了 token 带宽、width、depth、步数，是**组合升级**，不能归因到单一变量（§10 边界 5）；
- 不授权直接启动 C3/D2/D3、不授权 50k 以上、不授权加 REPA/x-pred/CFG 等任何模块；
- 不授权外推到真实照片域或 256² 以外分辨率。

---

## 1. 背景：为什么下一步是 Step 1

### 1.1 已经发生的事实（引用既有文档，非本协议结果）

| 证据 | 事实 | 指向 |
|---|---|---|
| [docs/48](48_B0_C_A30执行结果与裁决.md) B0 | π R=0.1240、DiT R=0.1571，盲看 **0/128 可辨认** | 64 token / 84M / 20k 档生成地板未过 |
| [docs/52](52_NO-GO分支_本地准备结果.md) §5.2 | DiT 自己的 R=**0.1586**，远低于 0.30 | 不是 setgen 特有问题；连最强基线也读不懂 caption |
| [docs/53](53_生成地板前置筛查_预注册.md) §9–§10 | CFG 1.0→3.0：R 0.148→0.411（v）/ 0.272→0.708（x），**图仍是抽象纹理**；x-pred、REPA 同样只抬 R、不抬画质 | 采样侧/预测目标/表征对齐三个便宜杠杆都不能救视觉可用性 |
| [docs/54](54_π训练架构最优路线.md) §1/§3/§5 | 病灶 2 = token 带宽只有标准 DiT 的 1/4；Step 1 = patch 4→2（256 token × 16 维）、w560→768、d12→16、50k、b32，仅 DiT 单臂 | **先修跑道，再谈架构** |

**推论（docs/54 §1 的判据）**：在"生成地板未过"这个更强的约束下，比较任何模块（π vs DiT、setgen vs DiT）都不可识别。Step 1 的 ROI 不是"再调一个模块"，而是**把输入带宽与容量抬到能生成的标准档位**，从而得到一把后续可复用的尺子。

### 1.2 Step 1 的具体变动（组合升级，不是单变量消融）

| 维度 | 旧基线 `runs/genfloor/dit_base_s0`（docs/53 §9.1） | Step 1（本协议） | 变动 |
|---|---|---|---|
| token 化 | patch=4 → **64 token × 64 维**（8×8 网格，每 token 32×32 px） | patch=2 → **256 token × 16 维**（16×16 网格，每 token 16×16 px） | token 数 ×4；空间分辨率 8×8→16×16；总潜维不变（4096） |
| 骨干 | DiT，width=560 / depth=12 / heads=8 | DiT，**width=768 / depth=16 / heads=8** | 按当前 `ArmConfig` 构造实测参数量 84,471,584 → **210,534,928（×2.49）**（代码构建值，不是训练结果） |
| 步数 | 20,000 | **50,000** | ×2.5 |
| batch | 16（本机 4060） | **32（目标；4060 可能需降级，见 §4）** | ×2（若真 b32） |
| 预测目标 | v-pred（默认） | **v-pred（固定，不用 x-pred）** | 不变；docs/53 §10 已证 x-pred 不改善视觉 |
| 臂 | DiT 单臂 | **DiT 单臂** | 不变；不评架构 |

> **重要诚实边界（先写在这里）**：这是 docs/54 §5 Step 1 指定的**组合升级**，不是"只改 patch 的消融"。若 PASS，不能写"patch=2 有效"；若 FAIL，也不能写"patch=2 无效"——只能写"该组合配置在该预算下是否过地板"。真正的 patch/宽度/深度归因需要另立多臂预注册（不在本协议范围）。

### 1.3 与 Step 0 的关系

- [docs/54](54_π训练架构最优路线.md) §5 Step 0 的三件事（`--text_mask`、逐样本 text dropout、val 用满 1500）是本协议的前置背景，但 **Step 1 不依赖 Step 0 的 A/B 结论来决定配置**：本协议按 docs/54 §2.4「新协议一律开」的规则，固定 `--text_mask` 开启、`--text_dropout_mode sample`。
- 若 Step 0 的 `dit_mask_s0` A/B 结果在 Step 1 开跑后才出，**不得回溯修改 Step 1 配置**；Step 1 的配置以本文件冻结版为准。

---

## 2. 数据与输入（冻结，不可改）

| 项 | 值 | 校验/说明 |
|---|---|---|
| 数据根 | `runs/real/qwen15k/` | 15,000 张 Qwen-Image 生成图，1024² 源图 → 256² 中心裁方/bicubic（manifest 记录） |
| 潜变量 | `runs/real/qwen15k/latents.npy`：`(15000,4,32,32)` float16，SD1.5 VAE `latent_dist.mode() × 0.18215` | 训练时按 manifest 的 `latent_channel_mean/std` 逐通道 z-score 后再 `patchify(patch=2)` |
| 训练 split | `runs/real/qwen15k/split_v2.json` 的 `train`：**12,000** 张 | prompt-disjoint（docs/45/49 口径） |
| 监控/正式 val | `split_v2.json` 的 `val`：**1,500** 张（`--val_max 0` 全量） | **训练内建 val 与最终评测均用全量 1500**；不得退回 `val[:256]` |
| test split | `split_v2.json` 的 `test`：**1,500** 张 | 本协议不使用；不得在 test 上调任何超参 |
| split 互斥 | train / val / test 两两交集为空、并集 15000 | 按 `split_v2.json` 结构复核（2026-11-18） |
| 文本嵌入 | `runs/real/qwen15k/text_emb.npz`：`emb (15000,77,768) float16`、`pooled (15000,768)`、`mask (15000,77) bool`、`null_emb (1,77,768)`、`null_pooled (1,768)`、`null_mask (1,77)` | CLIP-L/14 冻结；`--text_npz` 直接读，不在训练中跑 CLIP |
| 评测 caption | `runs/real/qwen15k/eval_caps_v2.json`：**32 条** | 沿用 docs/47/48/52/53 的 B0 口径，保证与既有 DiT R=0.1483 / 0.1586 同口径可比 |
| 冻结要求 | 以上文件的 SHA256 必须写入 `freeze_manifest.json`（§8.2） | 任一文件 SHA 变化 = 本协议失效，须重新冻结 |

> **不可改**：数据切片、`latents.npy`、`text_emb.npz`、`eval_caps_v2.json`、VAE/CLIP 权重在 Step 1 期间全部冻结。**禁止**为了"过地板"而换更简单的数据、换 512²、换更少 caption，或把 val 图混入 train。

---

## 3. 模型与训练配方（冻结）

### 3.1 模型规格

| 项 | 值 |
|---|---|
| 臂 | `--arm dit`（`pi/models/arms_v2.py::DiTBackbone`） |
| token 化 | `--patch 2`：VAE latent `(4,32,32)` → `patchify` 为 **256 token × 16 维**（16×16 网格） |
| 宽度/深度/头数 | `--width 768 --depth 16 --heads 8`（`mlp_ratio=4.0`，`dropout=0.0`） |
| 文本条件 | CLIP-L 77×768；`--text_mask` **开启**（cross-attn key padding mask；True=保留有效 token） |
| 预测目标 | `--pred v`（rectified flow：`z_t=(1−t)z_0+t z_1`，`t~sigmoid(N(0,1))` clamp `[1e-3,1−1e-3]`，回归 `v=z_1−z_0`） |
| 参数量（预期） | 按当前 `ArmConfig(n_tokens=256, token_dim=16, text_dim=768, text_len=77, width=768, depth=16, heads=8)` 构建 = **210,534,928**（代码构建值，非训练结果；用于预算/显存评估） |

### 3.2 优化与训练超参（全部写死）

| 项 | 值 |
|---|---|
| 优化器 | AdamW，`lr=1e-4`，`weight_decay=0.01`，`fused=True` |
| 学习率调度 | `CosineAnnealingLR(T_max=args.steps)`，**从第 1 步开始 cosine，无 warmup**（与 `train_v2_fast.py` 实际实现一致） |
| 精度 | bf16 autocast（forward）；loss/优化器 fp32；grad clip norm=1.0 |
| batch | **32（目标）**；本机按 §4 分级降级，**不得静默改** |
| 步数 | **50,000**（完整跑完；不早停，见 §6.2） |
| EMA | `--ema_decay 0.999 --ema_every 10`；`model_best.pt` = **EMA 权重**按全量 val-flow 选 best |
| text dropout | `--text_dropout 0.1 --text_dropout_mode sample`（逐样本独立 10%，不是整 batch 丢） |
| 随机种子 | `--seed 0 --init_seed 0 --data_seed 20240101`（唯一一次正式 run；不设 seed 1） |
| 文本/数据加载 | `--text_npz runs\real\qwen15k\text_emb.npz`；`--split_json runs\real\qwen15k\split_v2.json` |
| 监控 | `--val_every 1000 --val_batch 32 --val_max 0 --save_best`；`--log_every 1000` |
| checkpoint | `--ckpt_every 5000`（仅用于断电/中断续训；`ckpt.pt` 约 3.4 GB，覆盖写） |
| 加速开关 | **不启用 `--compile`**（未在本配置验证，且引入额外变量）；**不启用 `--repa`/`--pred x`/aux 损失** |
| 超时硬上限 | D0 `--max_hours 48`；D1 `--max_hours 60`；D2 `--max_hours 24`（§4） |

### 3.3 完整训练命令（D0：真 b32；这是要冻结的命令模板）

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"
cd D:\Pi

# D0：patch=2 / w768 / d16 / 50k / b32（先尝试；OOM 按 §4 降级，不得静默改参数）
& $py -u scripts\train_v2_fast.py --arm dit `
  --data runs\real\qwen15k\latents.npy `
  --split_json runs\real\qwen15k\split_v2.json `
  --text_npz runs\real\qwen15k\text_emb.npz `
  --patch 2 --text_mask --text_dropout 0.1 --text_dropout_mode sample `
  --steps 50000 --batch 32 --lr 1e-4 --width 768 --depth 16 --heads 8 `
  --val_every 1000 --val_batch 32 --val_max 0 --save_best `
  --ema_decay 0.999 --ema_every 10 `
  --seed 0 --init_seed 0 --data_seed 20240101 `
  --log_every 1000 --ckpt_every 5000 --max_hours 48 `
  --out runs\genfloor\dit_p2_s0
```

**命令冻结要求**：正式 run 的启动命令必须逐字保存到 `runs/genfloor/dit_p2_s0/freeze_manifest.json` 与 `train.log` 首行；若实际命令与上面有任何字符差异（含路径分隔符、参数顺序除外），结果文档必须贴出完整实际命令并说明差异，否则记 INVALID。

### 3.4 训练期监控口径（每 1000 步）

- **过程曲线（唯一每 1000 步口径）**：训练脚本内建 `eval_val_raw()` 在 `split_v2.json` 的 **val 1500** 上计算 `val_loss`（`--val_max 0`，`--val_batch 32`），写 `val_loss.csv`；z0/t 使用 `torch.Generator(device=dev).manual_seed(20240101)`，按 batch 顺序 `randn`/`rand`——该口径与 `scripts/eval_step01.py` 的 docstring 明确对齐。
- **独立复核（必须做，不是可选）**：训练结束后用 `scripts/eval_step01.py` 对 `model_best.pt` 跑全量 val 1500（命令见 §5.4），要求其 `loss.mean` 与 `val_loss.csv` 中 `best_step` 对应值的差 **≤ 1e-4**；否则该 run 记 INVALID，先修工具再重跑。
- **中间 step 的独立复核（可选，冻结前决定）**：`train_v2_fast.py` 目前只保存最终 `model.pt` 与 `model_best.pt`，`ckpt.pt` 不含 `cfg/args`，`eval_step01.py` 不能直接读 `ckpt.pt`。若要求 10k/20k/30k/40k 的独立复核，须在冻结前给训练脚本加 `--snapshot_every`（保存与 `model.pt` 同构的 `model_payload`）；未加则只以 `val_loss.csv` 为过程曲线、以最终 `model_best.pt` 的独立复核为终点审计，**不得把"未独立复核的中间点"写成正式结论**。
- **不早停**：即使 val 在 20k 后变平或回升，也继续跑到 50k（docs/46：20k 内无早停点；本协议把"无早停"扩展到 50k，避免预算截断）。`best_step` 由 `model_best.pt` 自动记录；最终判决用 `model_best.pt`（EMA best），同时报 `model.pt`（final）作为描述性对照。

### 3.5 启动前必须回填的预检（preflight）记录

| # | 检查 | 通过条件 | 产物 |
|---|---|---|---|
| P1 | `eval_step01.py` 对 `dit_base_s0/model_best.pt` 在 `split_f1_monitor.json` 的 val256、`--val_batch 32` 上的复算 | 与 `val_loss.csv` 的 `best_val=1.1035718619823456` 差 **≤1e-4**（GPU 口径；若只能 CPU，必须注明 CPU RNG 不等价，不能作为对齐证据） | `runs/genfloor/dit_p2_s0/preflight/eval_step01_align.json` |
| P2 | 20 步真实数据 preflight（按 §4 选择 D 档） | 正常退出；记录 `it/s`、峰值显存、外推 50k 总时长 | `runs/genfloor/dit_p2_s0/preflight/bench_D{0,1,2}.json` |
| P3 | 磁盘 | 可用空间 ≥ 20 GB（模型+ckpt+采样图） | `preflight/disk.txt` |
| P4 | 冻结 manifest | §8.2 全部字段齐全、`git_status_clean=true` | `freeze_manifest.json` |
| P5 | 文档版本 | 本文件 `v1.0` 已签认并记录 SHA256 | `freeze_manifest.protocol` |

> P1–P5 任一不过 → **不得启动正式训练**；若强行启动，结果记 INVALID，不进入结果表。

**2026-11-18 preflight 回填：**
- **P1 PASS**：`scripts/eval_step01.py --ckpt runs/genfloor/dit_base_s0/model_best.pt --split_json runs/real/qwen15k/split_f1_monitor.json --val_batch 32` → mean=`1.103572`，与 `best_val=1.1035718619823456` 差 <1e-6（产物 `runs/genfloor/dit_p2_s0/preflight/eval_step01_align.json`）。
- **P2 PASS（D1）**：D0 被拒（peak 10.39GB、0.104 it/s）；D1 peak 6.22GB、0.8 it/s，外推 50k≈17.4h（`_preflight/bench_D0.json` / `bench_D1.json`）。
- **P3 PASS**：D 盘可用 177 GB（`preflight/disk.txt`）。
- **P4/P5**：`freeze_manifest.json` 与本文件 v1.0 一起生成；见 §8.2 与附录 A。

---

## 4. 本机 4060 8GB 的分级降级规则（显式、先登记、不得静默改）

> **背景**：本机为 **NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB**（2026-11-18 环境事实）。Step 1 的 210.5M 参数 + 256 token 在 b32 下很可能超出 8GB；因此**先登记降级阶梯**，任何档位的选择都必须写进 `freeze_manifest.execution_tier` 并在结果文档中显式披露。
>
> **2026-11-18 preflight 实测结果（登记，见 `_preflight/bench_D0.json` / `bench_D1.json`）**：
> - **D0（b32，无 grad checkpoint）**：未 OOM，但 `peak_allocated=10.39GB`（WDDM 共享内存换页）→ 实际 loop **0.104 it/s**（9.6 s/step），外推 50k ≈133h，按 §4.2 的 `<7.5GB` 条件判 **D0 不可用（非 OOM，但换页级慢）**。
> - **D1（b32 + grad checkpoint）**：`peak_allocated=6.22GB`、`peak_reserved=6.56GB`、loop **0.8 it/s**（1.25 s/step），外推 50k ≈**17.4h** → **按 §4.2 选 D1**。
> - D2 不再需要（D1 已满足显存与时间预算）。

### 4.1 降级阶梯

| 档 | 条件 | 训练配置 | 等效 batch | 正式性 | 记录 |
|---|---|---|---|---|---|
| **D0** | 默认，先尝试 | `--batch 32`，`--grad_checkpoint` 关 | 32 | **formal candidate**（若在 4090 上跑通即为正式；在 4060 上跑通也须标"4060 b32，待 4090 复核"） | tier=`D0` |
| **D1** | D0 在 20 步 preflight 或前 100 步 OOM | `--batch 32 --grad_checkpoint`（activation checkpointing，约慢 20–30%） | 32 | **formal candidate**（b32 真 batch；仅省显存，不改数学） | tier=`D1`；记录 `oom_at`、`peak_mem_before` |
| **D2** | D1 仍 OOM | `--batch 16 --grad_accum 2`（**需先实现并烟测**；见 §4.3） | **32（等效）** | **`non_formal:true`**（每步 micro-batch 16，非真 b32） | tier=`D2`；verdict 前加 `LOCAL-` |
| **STOP** | D2 仍 OOM，或 `--grad_accum` 未实现/未烟测 | — | — | — | 记 **STEP1-STOP**，不再换参、不再降 batch |

> **禁止**：D2 之后继续改 width/depth/heads/lr/steps；禁止用 b16 裸跑（无 grad_accum）冒充 b32；禁止把 `--patch 4` 或 `--text_mask` 关掉作为"降级"；禁止用 `--compile` 换速度后不记录。

### 4.2 降级判定程序（20 步 preflight）

1. **D0 preflight**：用 §3.3 完整命令，仅把 `--steps 20 --val_every 0 --log_every 10 --ckpt_every 0 --max_hours 1`，输出到 `runs\genfloor\dit_p2_s0\_preflight\d0`；正常结束且 `nvidia-smi` 观测峰值 < 7.5 GB → 选 D0。
2. **D1 preflight**：D0 OOM → 在 D0 命令加 `--grad_checkpoint`，重复 20 步；正常结束 → 选 D1。
3. **D2 preflight**：D1 OOM → 在 D1 基础改 `--batch 16 --grad_accum 2`（若 `--grad_accum` 已实现），重复 20 步；正常结束 → 选 D2，标 `non_formal`。
4. **仍 OOM** → STOP；把三档 preflight 日志/峰值显存写入 `preflight/oom_report.json`，本协议不再继续（换显卡/换模型需另立预注册）。

**preflight 只用于选择档位与校准预算，不进入正式结果表；它也计 20 步×若干次的时间成本（≤0.5h）。**

### 4.3 D2 实现缺口（冻结前必须关闭）

- 当前 `scripts/train_v2_fast.py` **没有 `--grad_accum` 参数**（2026-11-18 核对）。D2 要执行的语义是：每 2 个 micro-batch（各 16）做一次 `optimizer.step()`，`loss = (loss_micro_1 + loss_micro_2) / 2`，梯度裁剪在 `optimizer.step()` 前对**累积后**的梯度执行，EMA 按**优化器步**更新（每 10 个 optimizer step）。
- 冻结前必须：实现 `--grad_accum`（或等价的 `--micro_batch`），在 b16 上跑 **50 步 smoke**，验证：① 前 100 个数据/噪声/文本 dropout 序列与 D0 的同一 `data_seed` 前缀一致（除 batch 切分方式外）；② 优化器步数 = `steps / grad_accum` 且 scheduler 的 `T_max=steps` 语义一致；③ 产出 `model.pt`/`model_best.pt` 可被 `eval_step01.py` 读取。上述任一不满足 → D2 不可用，按 STOP 处理。
- **D2 是 non_formal**：即使 R/盲看达标，也只能写 `LOCAL-STEP1-PASS`，必须用 4090 真 b32 复现后才可改称正式过门。

### 4.4 训练中途 OOM / 断点续训

- 每个 `--ckpt_every 5000` 的 `ckpt.pt` 是唯一合法续训入口；`--resume` 续训的 `step` 必须与中断前 `steps_done` 一致，scheduler/optimizer 状态必须恢复（`train_v2_fast.py` 已实现）。
- **中途允许的唯一降级**：D0→D1（仅加 `--grad_checkpoint`，数学等价）；必须在 `deviation_log.md` 写 `config_change_at_step`、原因、前后峰值显存，并把最终结果正式性降级为"待复核"。D1→D2 的中途降级**不允许**（micro-batch 改了数据流语义，必须从 0 重跑并按 D2 标 non_formal）。
- 断电/系统重启：从最近 `ckpt.pt` `--resume` 续训，不算重跑；步数连续即可。不得用 resume 改变任何超参。

---

## 5. 度量与评测口径（冻结）

### 5.1 主指标 R（latent caption 敏感度）

**定义（严格按 `scripts/_b0_quality_floor.py::arm_metrics` 的实际公式）：**

- 输入：`eval_caps_v2.json` 的 32 条 caption × seeds `0,1,2,3`，每条 caption×seed 生成 1 张（`sample_v3.py --n 1`），共 **128 个 latent**；40 步；CFG=1.0（主）/2.5（只报）。
- `same_caption_seed_rms`：同一 caption 内 4 个 seed 的两两 latent RMS，所有 caption 合并后取**中位数**；
- `cross_caption_rms`：同一 seed 下 32 条 caption 的两两 latent RMS，所有 seed 合并后取**中位数**；
- `R = cross_caption_rms.median / same_caption_seed_rms.median`；若分母为 0 / 缺失 → R=null → **FAIL（ERROR）**。
- 同时报 `same_caption_seed_rms` 与 `cross_caption_rms` 的 `min/p10/median/mean/p90/max`（脚本已输出）。

**评测命令（冻结）：**

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"
cd D:\Pi

# R：CFG 1.0（主判据）+ CFG 2.5（只报）；内部调用 sample_v3.py（ComfyUI python）
& $py scripts\eval_b0_cfg_sweep.py `
  --ckpt dit=runs\genfloor\dit_p2_s0\model_best.pt `
  --caps_file runs\real\qwen15k\eval_caps_v2.json `
  --seeds 0,1,2,3 --n 1 --steps 40 --cfgs 1.0,2.5 `
  --out runs\genfloor\dit_p2_s0\eval_cfg
```

- 输出：`runs\genfloor\dit_p2_s0\eval_cfg\cfg1.0\dit\{latents.npy,meta.json,*.png}`、`cfg2.5\dit\...`、`s0_cfg_r.json`（含 `arms["1.0"].R`、`arms["2.5"].R`、same/cross stats）。
- **R 的 bootstrap 95% CI（只报告，不改变阈值）**：由冻结前新增的 `scripts/step1_verdict.py` 按 caption 分组、固定 seed `20240101`、1000 次重采样计算；不得用不同重采样种子挑选有利区间。
- **禁止**：在 val 上调 CFG / 步数 / seed 选择；CFG 必须是 1.0（主）与 2.5（附）；步数必须是 40；caption 集必须是 `eval_caps_v2.json` 全 32 条。任何"只报前 N 条"或"换 caption 子集"都记 INVALID。

### 5.2 盲看（human blind review）

- **生成**：用 §5.1 中 CFG 1.0 的 `dit` 目录（meta 记录 128 张采样图；目录另有 `grid.png` 汇总图，不参与盲看）作为 Step 1 臂；以 `runs\genfloor\s0_cfg\cfg1.0\dit`（`dit_base_s0` 20k，同样为 128 张采样图，docs/53 既有产物）作为**第二臂**，调用 `scripts/make_blind_sheet.py` 生成两臂混合盲看 sheet。
- **抽样**：`--n_captions 16 --seeds 0,1,2,3` → 每臂 64 图、两臂共 128 图；固定洗牌 `--seed 20240101`。Step 1 判据**只统计 `dit_p2_s0` 的 64 图**；基线臂仅用于盲看内部对照，不作为 Step 1 判据的一部分（结果文档必须写明这一点，防止把基线的可辨认率混入）。
- **评审**：**两名评审**独立打分（0/1"可辨认出 caption 描述的主体/场景"），互不查看 `blind_key.csv`；评审不得是本次训练的执行者，至少一名由 Lead 指定。`blind_scores.csv` 的 `reviewer` 列必须填写姓名/代号。
- **判定**：每名评审各自对 `dit_p2_s0` 的 64 图计算 `k/n` 与 **Wilson 95% CI**；**两名评审的比例均 ≥ 50%** 才算 ②通过。若两人不一致（一人≥50%、一人<50%），按**较低者**判 FAIL（保守；不设第三评审翻盘）。
- **命令**：

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"
cd D:\Pi

& $py scripts\make_blind_sheet.py `
  --gen dit=runs\genfloor\dit_p2_s0\eval_cfg\cfg1.0\dit `
  --gen base=runs\genfloor\s0_cfg\cfg1.0\dit `
  --n_captions 16 --seeds 0,1,2,3 --seed 20240101 `
  --out runs\genfloor\dit_p2_s0\blind
```

- 产物：`blind_sheet.png`、`blind_key.csv`、`blind_scores.csv`、`blind_manifest.json`、`blind_instructions.md`。
- 若 `make_blind_sheet.py` 的未来版本要求恰好两个 `--gen`（当前实现即如此），上述"Step 1 臂 + dit_base_s0 臂"的配对是**标准操作**；不得把同一目录重复两次（会造成重复图与记忆偏差）。

### 5.3 seed 多样性守卫（硬条件）

- 取 §5.1 CFG 1.0 的 `same_caption_seed_rms.median`：
  - **≥ 1.053**（= 0.90 × 1.1700，`dit_base_s0` CFG1.0 的 same-caption seed RMS 中位数，docs/53 §9.2）→ 守卫通过；
  - **< 1.053** → 判 **FAIL（退化换分）**，无论 R 多高；
  - **< 1e-6** → **FAIL（ERROR，seed 坍塌）**。
- 同时报告：该值相对 1.1700 的比值、CFG1.0 与 CFG2.5 各自的 same-caption seed RMS、以及 R 的原始分子/分母。**不得用 CFG2.5 的 seed RMS 替代 CFG1.0 守卫值。**

### 5.4 val-flow loss（辅助，不过门）

- **主报告**：`model_best.pt` 在 `split_v2.json` 的 **val 1500** 全量上的 `eval_step01.py` 结果（mean / median / std / pooled / 逐图 loss），固定 `--val_batch 32 --val_seed 20240101`。
- **训练曲线**：`val_loss.csv` 每 1000 步一个点（全 1500），用于报告收敛趋势、`best_step`、坍塌检测；不用于过门。
- **对比**：可对 `dit_base_s0/model_best.pt` 跑同一命令作为描述性基线（64 token/20k/84M，非 Step 1 对照臂）；**不得**把 val-flow 下降写成"生成质量提升"。

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"
cd D:\Pi

# 全量 val 1500：Step 1 最终模型
& $py scripts\eval_step01.py `
  --ckpt runs\genfloor\dit_p2_s0\model_best.pt `
  --data runs\real\qwen15k\latents.npy `
  --manifest runs\real\qwen15k\manifest.json `
  --split_json runs\real\qwen15k\split_v2.json `
  --val_batch 32 --val_limit 0 --val_seed 20240101 `
  --out runs\genfloor\dit_p2_s0\eval_step01\val1500_best.json

# 与旧基线逐图配对 Δ（辅助；非过门判据）
& $py scripts\eval_step01.py `
  --ckpt runs\genfloor\dit_p2_s0\model_best.pt `
  --compare runs\genfloor\dit_base_s0\model_best.pt `
  --data runs\real\qwen15k\latents.npy `
  --manifest runs\real\qwen15k\manifest.json `
  --split_json runs\real\qwen15k\split_v2.json `
  --val_batch 32 --val_limit 0 --val_seed 20240101 `
  --out runs\genfloor\dit_p2_s0\eval_step01\val1500_vs_base.json
```

### 5.5 统计与报告纪律

- 所有连续量报 `mean ± std`（逐图）与 median；R 报点估计 + 按 caption 分组 bootstrap 95% CI；盲看报每人 `k/n` + Wilson 95% CI + 合并比例。
- 不得只报有利的 CFG/seed/caption 子集；不得因结果接近阈值而换算法、换 bootstrap 种子、换 caption 顺序。
- 结果文档必须同时给出 `val_loss.csv` 曲线、`eval_step01` JSON、`eval_cfg/s0_cfg_r.json`、`blind_scores.csv` 的路径；任何数字必须能追溯到文件。
- R 的公式以 `_b0_quality_floor.py` / `eval_b0_cfg_sweep.py` 的**实际实现**为准；若实现与本协议文字不一致，以本协议文字为准并修正脚本（冻结前完成），不得用脚本 bug 事后解释。

---

## 6. 停止规则、失败规则与"不扩张"条款

### 6.1 STOP 触发条件（任一发生即停，不得继续烧预算）

| # | 触发 | 处理 |
|---|---|---|
| S1 | 训练 loss 或 val_loss 出现 **NaN / Inf** | 立即停止（不 silent resume）；保存日志与最近 ckpt；若为可复现的代码 bug，修好后从 0 重跑（仅一次）；否则记 STEP1-STOP |
| S2 | **坍塌**：连续 3 个 val 点（任意位置）`val_loss ≥ 1.95` **且** `v` 每维 std 的 5% 分位 ≤ 1e-4；或 `same_caption_seed_rms.median < 1e-6` | 立即停止；记 STEP1-STOP（坍塌），不再续训、不换学习率救 |
| S3 | **OOM 不可恢复**：D0→D1→D2 三档均 OOM，或 `--grad_accum` 未实现/烟测失败 | 停止；记 STEP1-STOP；按 §4.1 处理，不再改配置 |
| S4 | **超时**：训练进程外推总时长 > 本档 `--max_hours`（D0:48h / D1:60h / D2:24h），或实际墙钟 > 该值 | 停止；记 STEP1-STOP；不得用剩余 step 的部分结果冒充完整 50k |
| S5 | **预算超限**：总 GPU 时间/磁盘/人工超出 §7 登记值 1.25× | 停止；记 STEP1-STOP；追加预算需另立预注册 |
| S6 | **数据/代码冻结破坏**：`latents.npy`/`text_emb.npz`/`split_v2.json`/`eval_caps_v2.json` 任一 SHA256 变化，或 `git_status_clean=false` 时强行启动 | 停止；记 INVALID，需重新冻结 |

> S1–S6 的优先级高于 PASS/FAIL；任何 STOP 都不能被解释为 PASS，也不能用"再跑久一点"绕过。

### 6.2 不早停

- **50k 必须完整跑完**（docs/46：20k 内无早停点；本协议把预算拉到 50k 是 docs/54 的设计，不是"跑到收敛为止"）。
- val 曲线变平/回升只记录、不停止；`model_best.pt` 记录 best step，最终判决用它，但 `model.pt` 的 50k 终态也要报告。
- 如果 `best_step` 远早于 50k（例如 <30k），结果文档必须写"50k 预算被截断为 early-best"，并说明这可能是过拟合/噪声；**不得**用 early-best 冒充"50k 完整训练"。

### 6.3 不扩张条款（失败后的唯一出口）

- **不跑 60k/80k/100k**；不跑 seed 1/2；不跑第二个宽度/深度；不跑 REPA/x-pred/CFG 叠加；不加任何模块。以上任一需要另立预注册（新文档、新预算、新判据）。
- 若 STEP1-FAIL：按 docs/54 §5 Step 1 出口"承认该栈在此预算不可生成，转方法论（docs/43 §9 F2）"。如果后续要改数据规模（Step 2），必须另立预注册并按 docs/54 §7 预算表执行，不能在本协议内"顺便"扩数据。
- 若 STEP1-PASS：只授权正式复现 + 下一阶段预注册；不得直接进入 π vs DiT 架构对照（那需要另立同数据/同参数/同预算的预注册）。

---

## 7. 预算与工时估算（本机 ¥0；粗估，非实测）

### 7.1 估算依据（把每一项乘数写清）

| 因子 | 取值 | 来源/依据 |
|---|---|---|
| 基线吞吐 | RTX 4060 Laptop 8GB，w560/d12/b16：`74.68 ms/it` full-step（不含 dataloader/CLIP 编码）；20k ≈ **0.41–0.45 h** | docs/52 §3.5 L7（`bench_local_v2.json`）；与 `dit_base_s0` 实际 20k=1971s（0.55h，含 val256/日志）同量级 |
| 步数因子 | 50k / 20k = **2.5×** | 本协议 §3.2 |
| patch2 因子 | 每步约 **5–7×**（注意力 O(N²)，token 数 4×；不是纯线性 4×） | docs/54 §3 结构性推断（未在本项目实测） |
| 容量因子 | params 210,534,928 / 84,471,584 = **2.49×**（FLOPs 近似同比例） | §3.1 代码构建值 |
| batch 因子 | b32 / b16 = **2×**（仅 D0/D1 真 b32；D2 去掉此项） | 本协议 §4 |
| 合并粗估 | `0.41–0.45h × 2.5 × 5–7 × 2.49 × 2 ≈ 26–39h` → **30–40h 量级**（D0；D1 +20–30%） | 上述因子连乘；非线性/显存换页未计，误差 ±30–50% |

### 7.2 预算登记表

| 路径 | 配置 | 训练工时（粗估） | 采样+R | 人工盲评 | 费用 |
|---|---|---|---:|---:|---:|
| **D2（本机 4060，non_formal）** | patch2/w768/d16/b16×grad_accum2/50k | **10–20h（粗估；中心 15–20h）** | 0.5–1h | 2–3h | **¥0** |
| D0/D1（真 b32，本机 4060） | patch2/w768/d16/b32（D1 加 grad ckpt） | **30–40h（D1 36–50h）** | 0.5–1h | 2–3h | ¥0 |
| 4090 正式复现（仅 PASS 后） | 同配置 b32 | 按 docs/54 §7 另计（不在本协议 ¥0 预算内；需实测 step 时间后回填） | 0.5–1h | 2–3h | 以实际租用计 |

- **本协议的登记预算：本机 ¥0；计划工时 10–20h（D2 non_formal 路径；中心 15–20h，乐观下界按 0.41h 基座 ×5×2.49≈10.2h）+ 评测/盲评 3–4h。** 若 Lead 选择 D0/D1 真 b32 路径，必须把工时上限改为 30–50h 并在冻结前改本表；不能沿用 10–20h 的登记值。
- 磁盘：`model.pt`≈0.85 GB、`model_best.pt`≈0.85 GB、`ckpt.pt`≈3.4 GB、采样 PNG+latents≈1–2 GB，总计 **<10 GB**；启动前实测可用 **179 GB**（2026-11-18），P3 要求 ≥20 GB 即可。
- 电费/机器折旧不计入 ¥0（本机自用）；若使用外部 4090，按 docs/54 §7 的 ¥0–50 口径另记，且设备信息必须进 freeze_manifest。
- **预算硬上限**：D2 ≤24h、D0 ≤48h、D1 ≤60h；超出即 STOP（§6.1 S4/S5）。

---

## 8. 冻结与启动前置条件

### 8.1 冻结前必须就绪的代码/工具

| 项 | 状态（2026-11-18） | 冻结要求 |
|---|---|---|
| `scripts/train_v2_fast.py` `--patch {2,4}` | ✅ 已存在（本协议核对） | 冻结版本 SHA256 入 manifest |
| `--text_mask`、`--text_dropout_mode sample`、`--val_max`、`--ema_every` | ✅ 已存在 | 同上 |
| `scripts/eval_step01.py` | ✅ 已交付（task-1，2026-11-18；smoke 产物在 `runs/genfloor/_eval_smoke/`） | 必须过 P1（§3.5）后冻结 |
| `scripts/eval_b0_cfg_sweep.py` / `sample_v3.py` / `make_blind_sheet.py` | ✅ 已存在（docs/53 工具链） | 冻结版本 SHA256 入 manifest |
| `scripts/step1_verdict.py` | ✅ 已交付（`scripts/step1_verdict.py`，task-3，2026-11-18；smoke 在 `runs/genfloor/_verdict_smoke/`） | 冻结前新增：读 `eval_cfg/s0_cfg_r.json` + `blind_scores.csv` + `blind_key.csv` + `val_loss.csv`，按 §0.2/§0.3 生成唯一 `step1_verdict.json`（含 R bootstrap CI、Wilson CI、seed 守卫、verdict） |
| `--grad_accum`（D2 必需） | ✅ 已实现（2026-11-18；synthetic smoke 通过；本协议选 D1，D2 不需要） | 仅在选择 D2 时要求；实现+烟测通过后冻结（§4.3） |
| `--snapshot_every`（可选中途复核） | ⛔ 不实现（T6 决策：不加；内建 val_loss 每 1000 步 + 终点 eval_step01 复核足够） | 若要求 10k/20k/30k/40k 独立复核则实现；否则不要求（§3.4） |

### 8.2 `freeze_manifest.json` 最小 schema（正式 run 前生成）

```json
{
  "schema_version": "step1_freeze_v1",
  "protocol": {"path": "docs/55_Step1_patch2_DiT_预注册.md", "version": "v1.0", "sha256": "<...>"},
  "git_commit": "<git rev-parse HEAD>",
  "git_status_clean": true,
  "execution_tier": "D0|D1|D2",
  "non_formal": false,
  "command": "<完整 PowerShell 命令，逐字>",
  "files_sha256": {
    "scripts/train_v2_fast.py": "<...>",
    "pi/models/arms_v2.py": "<...>",
    "pi/models/latent_patch.py": "<...>",
    "pi/train/losses_v2.py": "<...>",
    "pi/utils/common.py": "<...>",
    "scripts/eval_step01.py": "<...>",
    "scripts/eval_b0_cfg_sweep.py": "<...>",
    "scripts/sample_v3.py": "<...>",
    "scripts/make_blind_sheet.py": "<...>",
    "scripts/step1_verdict.py": "<...>",
    "runs/real/qwen15k/latents.npy": "<...>",
    "runs/real/qwen15k/manifest.json": "<...>",
    "runs/real/qwen15k/split_v2.json": "<...>",
    "runs/real/qwen15k/text_emb.npz": "<...>",
    "runs/real/qwen15k/eval_caps_v2.json": "<...>"
  },
  "environment": {"gpu_name": "NVIDIA GeForce RTX 4060 Laptop GPU", "vram_mib": 8188,
                  "driver": "<...>", "cuda": "12.8", "torch": "2.8.0+cu128", "bf16": true},
  "preflight": {"it_per_s": "<实测>", "peak_mem_gb": "<实测>", "estimated_total_h": "<外推>"},
  "formal_start_utc": "<...>",
  "smoke_runs": [{"non_formal": true, "path": "runs/genfloor/dit_p2_s0/_preflight/...", "steps": 20}]
}
```

**冻结规则**：`git_status_clean` 必须为 true；`protocol`/代码/数据的 SHA256 必须齐全；`execution_tier` 与 `non_formal` 必须与 §4.1 一致。**当前工作区不干净（含 docs/54、train_v2_fast.py 等未提交改动，HEAD=57a2aa1），因此在提交并记录 commit SHA 之前，本协议不能进入 v1.0 冻结，也不能启动正式 run。**

### 8.3 启动 checklist（逐项打勾才允许 `train_v2_fast.py` 正式 run）

1. [ ] §8.1 全部代码/脚本就绪，`eval_step01.py` 通过 P1 对齐；
2. [ ] §8.2 `freeze_manifest.json` 已生成，`git_status_clean=true`；
3. [ ] §4.2 preflight 已选档，`execution_tier` 已写入；
4. [ ] §3.5 P1–P5 全过，磁盘/显存记录在案；
5. [ ] 本文件已从 v0.1 升为 v1.0 并经 Lead/用户签认（附录 A）；
6. [ ] 结果文档模板 `docs/56_Step1_patch2_DiT_结果.md` 已建（或明确由谁写）。

---

## 9. 产物清单（规划）

| 路径 | 内容 |
|---|---|
| `docs/55_Step1_patch2_DiT_预注册.md` | 本协议（v0.1 草案 → v1.0 冻结） |
| `docs/56_Step1_patch2_DiT_结果.md` | 最终结果与裁决（执行后写；本协议不预填数字） |
| `scripts/step1_verdict.py` | 冻结前新增：唯一归档脚本（R/盲看/守卫/verdict） |
| `runs/genfloor/dit_p2_s0/freeze_manifest.json` | 协议/代码/数据 SHA256、环境、execution_tier、启动时间 |
| `runs/genfloor/dit_p2_s0/model.pt` | 50k final（EMA 权重，与训练脚本约定一致） |
| `runs/genfloor/dit_p2_s0/model_best.pt` | 50k 内 EMA best（按全量 val-flow；最终判决用） |
| `runs/genfloor/dit_p2_s0/loss.csv` / `val_loss.csv` / `train.log` | 训练与监控曲线 |
| `runs/genfloor/dit_p2_s0/ckpt.pt` | 最近一次 5k 断点（覆盖写；仅续训用） |
| `runs/genfloor/dit_p2_s0/_preflight/` | D0/D1/D2 20 步 preflight 日志、峰值显存、it/s、OOM 报告 |
| `runs/genfloor/dit_p2_s0/eval_step01/` | 全量 val 1500 的 JSON（best/final/与基线 compare） |
| `runs/genfloor/dit_p2_s0/eval_cfg/` | CFG 1.0/2.5 采样（latents + meta + PNG + `s0_cfg_r.json`） |
| `runs/genfloor/dit_p2_s0/blind/` | `blind_sheet.png`、`blind_key.csv`、`blind_scores.csv`、`blind_manifest.json`、`blind_instructions.md` |
| `runs/genfloor/dit_p2_s0/step1_verdict.json` | 唯一 verdict（`STEP1-PASS/FAIL/STOP/INVALID` + 全部证据路径） |
| `runs/genfloor/dit_p2_s0/deviation_log.md` | 任何配置偏离/中途 OOM/resume 记录（无偏离也要写"无"） |

> 结果文档必须把以上路径写全；**不得**用临时目录/临时脚本的数值替代正式产物。

---

## 10. 诚实边界（结果文档必须写）

1. **本机 4060 的 b16/D2 结果一律 `non_formal:true`**：不是正式对照，不得作为正式结论引用；正式引用需 4090 b32 + 冻结 manifest 复现（docs/54 §8 同款边界）。
2. **patch=2 的收益是结构性推断**：docs/54 §3 的"每步 5–7×"是外推，未在本项目实测；Step 1 可能 PASS 也可能 FAIL，协议不预设结果。
3. **qwen15k 是 Qwen-Image 合成分布、256²**：所有结论只适用于该数据/分辨率；不得外推真实照片域、其他数据分布或更高分辨率。
4. **R 是 caption 敏感度代理，不是语义正确率**：docs/53 §9.3 已证 CFG 可把 R 从 0.148 刷到 0.411 而图仍不可辨认；因此本协议把"盲看 ≥50%"设为与 R 并列的硬门，**禁止只看 R 下结论**。
5. **组合升级不可归因**：Step 1 同时改 patch/width/depth/步数/batch；PASS 不能写成"patch=2 的功劳"，FAIL 不能写成"patch=2 无效"；真正的变量拆解需另立多臂预注册。
6. **单 seed**：只有 seed 0（init 0 / data 20240101）；没有 seed 方差，PASS 的点估计不是效应量；禁止把单 seed 结果写成"显著优于"任何基线。
7. **盲评主观性**：64 图/臂 + 两名评审的 Wilson CI 约 ±12 个百分点；若比例接近 50%，按"两名评审均≥50%"保守判；最终以正式复现的盲评复核为准。
8. **val-flow 不是生成质量**：docs/43 §10 / docs/53 §10 已证 val-flow 可下降而图仍不可辨认；本协议不拿 val-flow 单独裁决。
9. **D2 的 b16×grad_accum2 只是等效 batch 的工程近似**：若实现/烟测不通过（§4.3），不得用它冒充 b32；其结论一律 non_formal。
10. **不改变既有 NO-GO**：docs/50（C2 重建）、docs/52（F1 generation）继续有效；本协议不翻案、不把 Step 1 的 PASS/FAIL 解释为对函数基元或集合生成的原则性判决。
11. **若 Step 0 的 mask A/B 后续显示 `--text_mask` 不是主因**：Step 1 仍按本协议执行（mask 开），因为 Step 1 要回答的是"带宽+容量"而非"mask 归因"；不得把 Step 1 的结果回溯解释成 mask 的功劳/责任。
12. **预注册本身的可执行性依赖 `eval_step01.py` 与冻结 manifest**：若两者未就绪，任何"结果"都只是 smoke，不得进入结果文档的正式表。

---

## 11. 与既有文档的关系（不改写、不翻案）

| 文档 | 关系 |
|---|---|
| [docs/54](54_π训练架构最优路线.md) | 本协议是 §5 Step 1 的执行级预注册；不改变其路线/预算/出口定义 |
| [docs/53](53_生成地板前置筛查_预注册.md) | 本协议沿用其 R/盲看/seed 守卫口径与 `eval_caps_v2`/工具链；Step 1 是"抬带宽+容量"的下一步，不是对 docs/53 的翻案 |
| [docs/52](52_NO-GO分支_本地准备结果.md) / [docs/50](50_C2重建GoNoGo_结果.md) | 两份 NO-GO 结论继续有效；本协议不据此启动 C3/D2/D3 |
| [docs/49](49_C2重建GoNoGo_预注册.md) / [docs/51](51_NO-GO分支_F1_VAE特征集合生成器_预注册.md) | 借鉴其预注册结构（判据表/停止规则/freeze_manifest/诚实边界）与统计口径（Wilson/paired bootstrap/seed 守卫） |
| docs/48 B0 / docs/47 20k 阶段审查 | Step 1 的背景证据（R=0.124/0.157、0/128 可辨认、20k 无早停） |

---

## 12. Lead 决策记录（冻结前关闭 T1–T8，2026-11-18）

| # | 决策 | 依据/落点 |
|---|---|---|
| T1 | **执行档位 = D1**（b32 + `--grad_checkpoint`，true batch 32，`non_formal:false`；本机 4060 结果仍须 4090 复核） | D0 preflight peak 10.39GB/0.104 it/s 被 §4.2 拒绝；D1 peak 6.22GB/0.8 it/s，外推 50k≈17.4h，满足预算；D2 不需要 |
| T2 | `--grad_accum` 已实现并通过 smoke（synthetic `--patch 2 --grad_accum 2`；`accum=1` 与旧行为逐步 loss 对齐）；本协议不使用 | `scripts/train_v2_fast.py`，§4.3 |
| T3 | `scripts/step1_verdict.py` 已交付并 smoke（PASS/FAIL/PENDING/STOP/D2 五类） | `scripts/step1_verdict.py`、`runs/genfloor/_verdict_smoke/` |
| T4 | 盲看第二臂 = `runs/genfloor/s0_cfg/cfg1.0/dit`（`dit_base_s0` CFG1.0）；**只统计 `dit_p2_s0` 的 64 图** | `make_blind_sheet.py` 双目录；§5.2 |
| T5 | seed 守卫保留硬门 `same_caption_seed_rms.median ≥ 0.90 × 1.1700 = 1.053`；`step1_verdict.py` 运行时显式 `--guard_ref 1.1700`（因为 `eval_b0_cfg_sweep.py` 的 `guard_ref` 字段是单臂自比） | §0.2 ③、§5.3 |
| T6 | **不实现 `--snapshot_every`**；过程曲线以训练内建 `val_loss.csv`（每 1000 步、全量 val1500）为准，终点用 `eval_step01.py` 复核 | §3.4 |
| T7 | 结果文档 = `docs/56_Step1_patch2_DiT_结果.md`，由 Lead 在训练/评测结束后写；数字只从 `step1_verdict.json` 与登记 JSON 读取 | §9 |
| T8 | **本文件 v1.0 已于 2026-11-18 由 Lead 签认冻结**（附录 A）；冻结后仅允许 D0→D1 等价降级（本协议已直接选 D1） | 附录 A |

> 冻结后不再开放上述开口；任何新开口必须另立预注册。

---

## 附录 A：冻结签认（已生效）

> **冻结声明**：本文件 `docs/55_Step1_patch2_DiT_预注册.md` 于 **2026-11-18** 由 **Lead（本次实验执行负责人）** 签认，版本由 **v0.1 草案** 升为 **v1.0 冻结版**（`protocol_sha256` 见 `runs/genfloor/dit_p2_s0/freeze_manifest.json` 的 `protocol.sha256`）。自冻结时起，Step 1 的数据切片（`split_v2.json` 的 train/val/test）、模型配置（patch=2 / 256 token / w768 / d16 / heads8 / 210,534,928 参数的构建口径）、训练命令（§3.3）、降级档位（§4.1 的 D0/D1/D2）、判据（§0.2 的 R≥0.30 / 盲看≥50% / seed 守卫≥1.053）、停止规则（§6）与预算上限（§7.2）**不得改动**。任何偏离必须写入 `runs/genfloor/dit_p2_s0/deviation_log.md` 并在 `docs/56_Step1_patch2_DiT_结果.md` 中显式报告。冻结前的所有 run 均为 smoke/preflight，标 `non_formal:true`，不进入结果表。本冻结声明不改变 docs/50（C2 NO-GO）与 docs/52（F1 NO-GO）的既有结论，也不授权任何"π vs DiT"架构主张。
