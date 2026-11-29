# 80 同规模 DiT 对照（Arm-D）· 预注册 v1.0（冻结：D1+D2 / A 档 / 不跑 seed1）

> 本文档为「预注册 + 结果」合并稿（版本收尾 2026-11-29）：原结果文档内容已并入下文，原结果文档编号已归并至本文档。


> 日期：2026-11-24（v1.0 冻结 20:55）　｜　性质：**预注册 v1.0（冻结，待 23:00 上云）**；用户 2026-11-24 决定：**先做"同规模 DiT 对照"、暂不扩到 qwen30k**。
>
> **决策已定（2026-11-24，用户拍板）**：① **跑 D1 + D2 两个 DiT 配置**；② 盲评走 **A 档**（DiT 单表 64 题 + 复用 M3 的 π 5 人票）；③ 评审人数**等结果出来再定**（先按 5 人准备，必要时按 docs/78 最低 2 人）；④ **不跑 seed1**。**云端训练 23:00（6 折时段）开始。**
> 上游：[docs/75 M3](75_完整版π架构v1_真实照片256.md)、[docs/78 M3 预注册](78_M3_云端放大_预注册_v1.md)、[docs/78 M3 结果（π 5 人盲评 37.5%→M3-FAIL）](78_M3_云端放大_预注册_v1.md)、[docs/03 云端算力与价格](03_云端算力方案.md)、[docs/33 Cephalon API](33_Cephalon_API对接说明.md)
> 一句话：**沿用 M3 的 qwen15k / 60k 步 / b32 / patch2 / 30 步 cfg3.0 完全相同配方，只把骨干从 `π_v2a` 换成标准 `DiT`（PixArt 式：自注意力 + 文本交叉注意力 + adaLN），用同批评审的配对盲看回答一个问题——**π 架构在 148M 这个规模上，相对同规模 DiT 到底有没有优势？** 这不是新门，不改 M2/STEP1/P3/M3 任何裁决。**

---

## 0. TL;DR

- **要回答的问题**：M3 里 π_v2a L(148M)/60k 的人评只有 37.5%（FAIL）。**同样是 148M、同数据、同步数、同采样，换成一个普通 DiT，会更好、更差、还是差不多？**
  - DiT 明显更好 → π 的三处"承重原创"（geo/op/g_c）不但没帮忙，可能有害 → **架构优势主张作废**。
  - DiT 与 π 相当 → **无可测架构优势**（差别在噪声/预算内）→ 不能宣称 π 好。
  - π 明显更好 → **有相对优势**的弱证据（单 seed、低功效），可作为是否继续加预算的理由。
- **做法（单变量）**：复用 M3 的 pi_v2a 训练配置（qwen15k 12k / 60k 步 / b32 / lr1e-4 / EMA0.9995 / patch2 256 token×16 / text_mask / text_dropout0.1 / 30 步 cfg3.0 / 16 cap×4 seed），**只改 `--arm pi_v2a` → `--arm dit`**。
- **两个 DiT 配置**：
  - **D1（主，纯架构消融）**：DiT **w512 d24 h8 = 140.04M**，**与 π 同宽/同深/同 heads/同 token 网格/同算力**；与 π 的 148.53M 差 **−5.7%**，差额恰是 π 独有的 op 头 + 概念头 + geo 参数——即"π 去掉三处原创"。
  - **D2（可选，参数对齐）**：DiT **w576 d20 h8 = 147.88M**（−0.4%），挡"π 只是参数更多才赢"的质疑；代价是更浅更宽（depth 20 vs 24）。
- **唯一主判据**：**同批 5 名评审的配对盲看**（DiT 64 图判断表，格式与 M3 完全一致；π 侧沿用 M3 已得的 5 人票），报 **π vs DiT 的 per-caption 可辨认率差 + 每位评审配对差 + bootstrap 95%CI**；**绝对 ≥50% 地板只作附带读数**（本实验回答"相对"问题）。
- **预算**：5090 深夜 6 折 ≈ ¥1.52/h；同一 mission 串跑 D1+D2：数据重建~1h + D1~2.7h + D2~2.7h + 采样 ~0.5h ≈ **≤8 GPU·h ≈ ¥12**；本预注册上限 **≤¥40 / ≤12 GPU·h**。
- **出口**：把"π vs DiT 同规模"对照写进 docs/80；给出 **ADVANTAGE / NO-ADVANTAGE / INCONCLUSIVE** 三态之一，并明确"是否值得继续投入 30k"。

---

## 1. 动机：为什么先做这个，而不是扩到 30k

- M3 已证明：把 π 从 M2 的 44M/20k 放大到 **148M/60k**，生成从"0/16 纯噪声"改善到"部分 caption 有可辨主体"，但 **5 人盲评合并仅 37.5%（FAIL）**。此时有两个方向：
  1. **加数据**（qwen30k，24k train）——更贵（要扩量构建 + 更长训练），且**仍不知道 π 架构本身是否有用**。
  2. **加对照**（本方案）——便宜（~¥12），能直接回答"π 的原创到底值不值"，**决定要不要继续为 π 烧钱**。
- 用户决定：**先看对照，再谈 30k**。本预注册即执行方向 2。
- 关键先说清**能答与不能答**：
  - 能答：在 **148M / 12k数据 / 60k步 / 单seed / 256²** 这一格子里，π 与普通 DiT 的**相对**人类可辨认率差。
  - 不能答：谁"最终能过门"（两者都可能仍 <50%）；大盘面/大数据/多 seed 的统计显著性（本实验功效低，见 §6.5）。

---

## 2. 合规声明（不改任何既有裁决）

- 本实验是**独立对照实验**，**不**改写 M2（A-1/A-2 PASS、Q-B FAIL）、STEP1-FAIL、P3 C-FAIL、M3-FAIL 的任何结论。
- **不设"过门"**：Arm-D 不追求 ≥50%，也不宣布 M3-PASS/FAIL；它只产出**相对对照**。
- 停止规则硬：预算/预检任一触发即 STOP；不得改评测门、不得把 R/val 当判据、不得重评/剔评审。

---

## 3. 设计：单变量对照

### 3.1 保持不变（与 M3 Arm-A 逐项一致）

| 项 | 值 |
|---|---|
| 数据 | qwen15k，12,000 train / 1,500 val（prompt-disjoint），服务器由 part_aa 重建（PSNR 27.72 dB，同 M3） |
| 文本 | `text_emb.npz`（CLIP-L 77×768）+ `--text_mask` + `--text_dropout 0.1`（**默认 batch 模式，同 M3 实跑**） |
| 表征 | 冻结 SD-VAE，patch=2 → 256 token × 16 维 |
| 目标/精度 | `--pred v`，bf16 |
| 优化 | AdamW **lr=1e-4** / wd0.01 / cosine / warmup500 / **EMA 0.9995** / clip1.0 |
| 步数/batch | **60,000 步 / batch 32**（与 M3 实跑一致：5090 上 b32，peak 12.5GB） |
| 验证 | 每 2k 步 val-flow（val[0:64]），`--save_best`（EMA 权重） |
| 采样 | `model_best.pt`，**16 cap × 4 seed × 30 步 / cfg3.0**，同 `runs/m2/qb/caps16.npz`，同 VAE/sf |
| 评测图 | 与 M3 **同一批 64 张 π 图**（`runs/m3/cloud/samples/pi_v2a/`，已拉回本地，直接复用，不重采） |

### 3.2 唯一变量：骨干

| 臂 | 骨干 | 参数 | 相对 π 参数 | 相对 π 算力(d·w²) | 说明 |
|---|---|---:|---:|---:|---|
| **Arm-A（已有）** | `pi_v2a` w512 d24 h8 | **148.53M** | — | 1.00 | geo 偏置 + 文本算子(FiLM+低秩) + g_c + 每 block 交叉注意力 |
| **Arm-D1（主）** | `dit` w512 d24 h8 | **140.04M** | −5.7% | **1.00** | PixArt 式：self-attn + **文本 cross-attn** + adaLN；**与 π 同宽深/同算力**，差额=π 独有模块 |
| **Arm-D2（可选）** | `dit` w576 d20 h8 | **147.88M** | −0.4% | 1.05 | 参数对齐版，挡"π 赢在参数多"；更浅更宽 |

> 参数为在本仓库 `pi/models/arms_v2.py` 上实测（`scripts/_dit_param_scan*.py`）。

### 3.3 为什么是 D1 为主、D2 为辅（权衡写清）

- **D1 = 最干净的单变量**：同宽/同深/同 heads/同 token 网格/同 FLOPs，**唯一差别就是 π 的三处原创模块**。这正是"控制变量法"想要的：把 π 的加料去掉，看结果变好还是变差。参数少 5.7%，但少的**恰好就是被检验的模块**，因此这是**正确的消融对照**，不是缺陷。
- **D2 = 堵"参数不对齐"的嘴**：参数同为 ~148M，但 depth 从 24 降到 20、width 升到 576，引入"更浅"混淆；算力 +5%。
- **推荐两个都跑**（各 ~2.7h、~¥5），用"夹逼"给出稳健结论：若 D1、D2 都 ≳ π → 结论稳；若两者分裂 → 说明对配置敏感，需登记。若只够跑一个，跑 **D1**。

### 3.4 精确训练命令（服务器，替换 `--arm` 并给对应 width/depth）

```bash
DATA=runs/real/qwen15k
# D1（主）：同宽深、同算力的纯架构消融
python scripts/train_v2_fast.py --arm dit --patch 2 \
  --data $DATA/latents.npy --text_npz $DATA/text_emb.npz --split_json $DATA/split_v2.json \
  --width 512 --depth 24 --heads 8 --pred v --text_mask --text_dropout 0.1 \
  --ema_decay 0.9995 --steps 60000 --batch 32 --val_every 2000 --val_max 64 --save_best \
  --log_every 500 --max_hours 8 --out runs/m3b/cloud/dit_D1_w512d24_s0
# D2（可选）：参数对齐
python scripts/train_v2_fast.py --arm dit --patch 2 \
  --data $DATA/latents.npy --text_npz $DATA/text_emb.npz --split_json $DATA/split_v2.json \
  --width 576 --depth 20 --heads 8 --pred v --text_mask --text_dropout 0.1 \
  --ema_decay 0.9995 --steps 60000 --batch 32 --val_every 2000 --val_max 64 --save_best \
  --log_every 500 --max_hours 8 --out runs/m3b/cloud/dit_D2_w576d20_s0
```

> 先各跑 **200 步 smoke**（`--steps 200 --val_every 0`）确认 loss 下降、无 NaN、无 OOM，再正式跑。

### 3.5 稳定性预期（DiT 不继承 π 的 bounded 补丁）

- M3 里 π 24 层必须用 `v2_op_mode=bounded + v2_geo_cap`（`legacy` 在 lr1e-4 于 ~1k 步 NaN）。那是 **π 的无界文本算子**导致；**DiT 没有该算子**，用标准 adaLN-Zero 残差，**lr=1e-4 应稳定**（历史 DiT 基线即此配方）。
- `--v2_*` 参数对 `dit` 无影响（只有 π 系读），无需传。
- 若 DiT 也出现 NaN：先降 lr 到 5e-5 重试一次并**登记 deviation**（但两臂 lr 必须一致才可比；若必须改，π 侧保持原样并在结果里注明不等 lr）。

---

## 4. 数据与复用

- **qwen15k**：服务器端由 `scripts/m3_server_bootstrap.sh`（part_aa ModelScope 镜像直下 + `prep_qwen_dataset.py`）重建，与 M3 完全同源同流程。**D1/D2 在同一 mission 串跑，只重建一次**。
- **π 侧样本免重采**：直接复用 `runs/m3/cloud/samples/pi_v2a/`（64 图 + meta.json，已拉回本地）与 5 人盲评票（`runs/m3/cloud/blind/human_review_5raters.json`）。
- **解码/采样**：与 M3 同（`sample_v3.py` + 本地 VAE `vae-ft-mse`；`lat/sf` 口径，勿二次去标准化）。
- 服务器若 diffusers/torch 编码 latents 与本地有微差（M3 已登记，同分布），不影响对照（两臂在同一次重建上训练）。

---

## 5. 采样与指标（仅记录，不作判据）

- DiT 采样：`model_best.pt`（EMA）+ 16 cap × 4 seed × 30 步 cfg3.0，`--save_latents`。
- 计算与 M3 相同的 R（cross/same）与 same-caption seed RMS，仅记录（docs/53：R 非可辨认度）。

```bash
python scripts/sample_v3.py --ckpt dit=runs/m3b/cloud/dit_D1_w512d24_s0/model_best.pt \
  --caps_npz runs/m2/qb/caps16.npz --seeds 0,1,2,3 --steps 30 --cfg 3.0 --save_latents --out runs/m3b/cloud/samples
python scripts/m2_qb_metrics.py --dir runs/m3b/cloud/samples/dit
python scripts/m2_qb_blindsheet.py --dir runs/m3b/cloud/samples/dit --out runs/m3b/cloud/blind
```

---

## 6. 主判据：配对人工盲评

### 6.1 原则
- **同一批评审、同一判据、同一 16 caption、同一 4 seed** 分别判 π 与 DiT；**匿名**（不显示来源臂）。
- π 侧票**沿用 M3**（同一 5 人、同一 64 图、同一判断题式页面）；DiT 侧新做一张**同格式 64 图判断题页**（复用 `scripts/m3_make_blind_html.py` 思路，仅换样本目录）。
- **配对发生在"评审"层**：每位评审都有一个 π 率与一个 DiT 率（同一个人、同一标准），5 对 → 可做配对比较；per-caption 汇总再做 Wilson/自助法 CI。

### 6.2 两种执行档（择一，按评审可投入程度）
- **A 档（默认，负担小）**：DiT 只做一张 64 题新盲评；π 用 M3 已有 5 人票。缺点：π/DiT 不同会话（但同人同图同指令，可接受，需登记）。
- **B 档（金标准，负担×2）**：做**同一会话的双臂混排**盲评——每 caption 8 张（π×4 + DiT×4）随机混排、隐藏臂，共 128 题；一次性同标准判完。最干净，但评审工作量翻倍。

### 6.3 统计口径
- 每臂：per-caption 可辨认率（任一 seed 可辨=1）、per-image 率、Wilson 95%CI。
- **配对差**：`Δ = rate(DiT) − rate(π)`；报每位评审 Δ（n=5）与合并 Δ；用 **caption 级 bootstrap（重采 16 caption × 评审）95%CI**；caption 级一致性用符号/ McNemar（描述性，见功效声明）。
- 评审间一致性：每臂各算 Fleiss κ（M3 的 π 侧 κ=0.04，供对照）。

### 6.4 预设决策规则（先注册，避免事后挑）

| 观测 | verdict |
|---|---|
| Δ 的 95%CI 含 0，或 \|Δ\|<15pp | **NO-ADVANTAGE（π 无可测优势）** |
| Δ ≥ +15pp 且 CI 下界 >0，且 ≥3/5 评审同向 | **ADVANTAGE(弱证据)** —— 仅表示"值得进一步按更大预算验证"，不宣称过门/大胜 |
| Δ ≤ −15pp 且 CI 上界 <0 | **π DISADVANTAGE（架构拖后腿）** |
| 其余/两配置 D1、D2 结论相反 | **INCONCLUSIVE**（登记，不外推） |

> 附带读数（非判据）：每臂绝对 ≥50% 是否达到——若 DiT 反而过 50% 而 π 未过，是强"不利 π"信号；若都 <50%，则"该预算都过不了门，架构不是主因"。

### 6.5 功效诚实声明
- 仅 **16 caption、单 seed、60k 步、单格预算**；即使 Δ=15pp 也未必达统计显著。**本实验是"筛选/方向"判断，不是"优势证明"**。任何 ADVANTAGE 都要标"弱、单 seed、待复现"。

---

## 7. AI 预筛（廉价先行，绝不作判据）

- 训练完先按 `m2_qb_blindsheet` 拼表目视 + 记录"AI 预筛可辨认数"，**仅用于**：① 若 DiT 完全纯噪声（0/16 且目视噪声）→ 可直接进入人评前先修配方/重跑一次；② 给评审前心里有数。
- **已知教训**：M3 的 AI 预筛 8/16 比人评 37.5% 乐观。**AI 预筛只筛选，最终一律以人评为准**。

---

## 8. 预算与时间（5090，深夜 6 折 ≈ ¥1.52/h）

| 阶段 | 估算 | 备注 |
|---|---|---|
| 环境/兼容冒烟 | ~0.1h | cu128 冒烟（M3 已验证 torch 2.7.dev+cu128 可跑） |
| qwen15k 服务器重建 | ~1.0h | part_aa 镜像直下 + prep（D1/D2 共用，只一次） |
| D1 训练 60k b32 | ~2.7h | 与 M3 π 同算力，≈6.2 it/s |
| D2 训练 60k b32 | ~2.7h | 可选；+5% 算力 |
| 采样+指标（两臂） | ~0.4h | 30 步×16×4×2 |
| **合计** | **~7–8 GPU·h ≈ ¥11–12** | 单 mission 串跑最省 |
- **本预注册上限 ≤12 GPU·h / ≤¥40**；超限 STOP。`supplying` 起计费，跑完立刻 `close`。

---

## 9. 停止规则

1. 预检（OOM/NaN/兼容）失败 → 修配置/降规模**一次**；仍失败 → STOP。
2. 累计 > **12 GPU·h / ¥40** → STOP。
3. DiT 出现与 π 相同的发散且降 lr 仍不学 → STOP，登记"该预算下两架构都学不动"。
4. 不得改评测门、不得把 R/val 当判据、不得事后剔评审/改判据。

---

## 10. 交付物与落盘

| 产物 | 路径 |
|---|---|
| 本预注册 | `docs/80_M3b_同规模DiT对照_预注册_v1.md` |
| DiT 训练 ckpt（拉回本地） | `runs/m3b/cloud/dit_D1_w512d24_s0/{model_best.pt,model.pt,loss.csv,val_loss.csv}`（D2 同理） |
| DiT 采样 | `runs/m3b/cloud/samples/dit/`（64 图 + grid + metrics.json） |
| 盲评页（DiT 或双臂） | `runs/m3b/cloud/blind/blind_review.html`（复用/扩展 `m3_make_blind_html.py`） |
| 盲评汇总（π vs DiT 配对） | `runs/m3b/cloud/blind/human_review_pi_vs_dit.json`（扩展 `m3_aggregate_blind.py`） |
| 结果文档 | `docs/80_M3b_同规模DiT对照_预注册_v1.md` |
| 运行记录 | `runs/m3b/cloud/train_run_info.json` |
| 证据索引 | `runs/paper/evidence_index.json`（E20 起） |

---

## 11. 与既有结论对照

- **不翻案**：M2（A-1/A-2 PASS、Q-B FAIL）、STEP1-FAIL、P3 C-FAIL、M3-FAIL 全部不变。
- 本实验**只回答**"π vs 同规模 DiT 的相对可辨认率"。它**不能**：
  - 让 M3-FAIL 变成 PASS；
  - 单独证明"π 架构好/坏"到可发表强度（单 seed、16 cap、低功效）；
  - 外推到真实照片域（qwen15k 为 Qwen-Image 合成分布）。
- 若结论为 **NO-ADVANTAGE / DISADVANTAGE**：足以支持"**不要再为 π 加预算做 30k**"，route A 进一步收口。
- 若 **ADVANTAGE（弱）**：才值得讨论是否用 qwen30k / 更多 seed 做一次"有功效"的复现——但仍需用户另批预算与预注册。

---

## 12. 一句话

**同数据、同步数、同采样、同评审，只把 π_v2a L(148M) 换成同规模 DiT（D1 同宽深/同算力 140M 为主、D2 参数对齐 148M 为辅），用 5 人配对盲看回答"π 架构到底有没有相对优势"——便宜（~¥12）、不改任何旧结论、为"要不要继续为 π 烧 30k"提供方向性证据。**

---

## 附录 A：参数扫描实测（`pi/models/arms_v2.py`，patch2/256token/text 77×768）

| 配置 | 参数(M) | vs π_v2a | d·w² 相对算力 |
|---|---:|---:|---:|
| π_v2a w512 d24 h8 | **148.53** | — | 1.00 |
| dit w512 d24 h8（D1 主） | **140.04** | −5.7% | **1.00** |
| dit w576 d20 h8（D2 对齐） | **147.88** | −0.4% | 1.05 |
| dit w608 d18 h8 | 148.43 | −0.1% | 1.06 |
| dit w544 d22 h8 | 145.00 | −2.4% | 1.03 |

> 复算：`python scripts/_dit_param_scan2.py`。注：D2 用 w576/d20 而非 w608/d18，因 depth 20 更接近 π 的 24、width 更接近 512，几何混淆更小。

## 附录 B：Open decisions（已定 2026-11-24）

1. **跑 D1 + D2** ✅（两个都跑，夹逼结论）
2. **盲评 A 档** ✅（DiT 单表 64 题 + 复用 M3 π 5 人票；配对在评审层）
3. **评审人数**：**待结果出后用户再定**（先按 5 人准备，最低 2 人）。
4. **seed1**：**不跑** ✅（单 seed 足够做方向判断）。


---


## 81 M3b 同规模 DiT 对照 · 结果（D1/D2 训练+采样完成；人工盲评待做）

> 日期：2026-11-25　｜　性质：**结果文档（训练/采样已完成；A 档人工盲评待评审后定 verdict）**；预注册 [docs/80](80_M3b_同规模DiT对照_预注册_v1.md)
> 机器：Cephalon **RTX 4090 24GB**（mission `2125330656023965696`，state=succeed，已 `close` 关机）；5090 排队 9h+ 始终未供机，已关闭
> 一句话：**同数据/同 60k 步/b32/同采样下，标准 DiT 两配置（D1 同宽深 140M、D2 参数对齐 148M）都训练正常（val 0.9289@60k，与 π-M3 的 0.934 相当甚至略低），采样 R≈1.27–1.29（seed 不塌）。是否"π 架构有/无相对优势"取决于人工盲评，A 档待评审。**

---

### 0. TL;DR（机器可给的部分）
- **D1（dit w512 d24 h8，140.04M）**：60k 步 b32，`RESULT OK`，val 1.98→**0.92886@60k**（best 0.92886@60k，单调），峰值 **9.76GB**，6.8 it/s。
- **D2（dit w576 d20 h8，147.88M，参数对齐）**：60k 步 b32，`RESULT OK`，val 1.98→**0.928855@60k**，峰值 **9.50GB**，8.0 it/s。
- **采样（16cap×4seed×30步 cfg3.0，同 caps16）**：D1 R=**1.2921**（同cap换seed RMS 0.9486 / 跨cap 1.2257）；D2 R=**1.2679**（0.9527 / 1.2079）——seed 多样性不塌。
- **对照 π-M3（Arm-A，5090，148.53M/60k/b32）**：val **0.934@60k**、R=**1.095**、同cap seed RMS 1.030。
- **人工盲评：待做（A 档）**——DiT 单表 64 题判断题页已生成；π 侧复用 M3 的 5 人票（per-caption 37.5%）。评审人数待用户定。verdict（ADVANTAGE / NO-ADVANTAGE / INCONCLUSIVE）在盲评后按 docs/80 §6.4 三态规则给出。

### 1. 训练事实

| 臂 | 骨干 | 参数 | 步数/batch | val@60k(best) | 峰值显存 | 吞吐 | 结果 |
|---|---|---:|---|---:|---:|---:|---|
| D1 | dit w512 d24 h8 | 140.04M | 60000/b32 | **0.92886** | 9.76GB | 6.8 it/s | RESULT OK |
| D2 | dit w576 d20 h8 | 147.88M | 60000/b32 | **0.928855** | 9.50GB | 8.0 it/s | RESULT OK |
| π-M3(参照) | pi_v2a w512 d24 h8 | 148.53M | 60000/b32 | 0.934 | 12.46GB | 6.21 it/s | M3-FAIL(人评37.5%) |

- 两 DiT 配置 val 曲线几乎重合、收敛到 ~0.929，**低于 π-M3 的 0.934**（flow 拟合层面 DiT 至少不差于 π）。
- 均无 NaN、无 OOM。DiT 用标准 adaLN-zero + lr1e-4，稳定（不需 π 的 bounded 补丁）。

### 2. 采样指标（仅记录，不作判据）
| 臂 | 同cap换seed RMS(中位) | 跨cap RMS(中位) | R=cross/same |
|---|---:|---:|---:|
| D1 | 0.9486 | 1.2257 | 1.2921 |
| D2 | 0.9527 | 1.2079 | 1.2679 |
| π-M3(参照) | 1.030 | 1.128 | 1.095 |
- 注：R 是 caption 敏感度诊断，**不是可辨认度**（docs/53 教训）。

### 3. 偏差登记（vs docs/80）
1. **机器换成 RTX 4090**（预注册首选 5090）：5090 排队 9h+ 始终 waiting 未供机，4090 供机即用；b32/峰值 ~10GB 完全适配 24GB，训练结果不受硬件影响（同 60k/同 batch/同数据）。
2. **数据用本地 latents.npy 直接上传**（未在服务器端由 part_aa 重建）：节省 ~40min；latents/text_emb/manifest 全为本地同一管线、行序与统计自洽。（M3 π 用的是服务器重建 latents，两者同分布；此处为全本地自洽。）
3. 训练耗时：D1 ~2.5h + D2 ~2.4h（4090），加采样；机器 09:16–17:29 段计费，**mission total_consume=17,784（同 M3 口径约 ¥17.8）**。

### 4. 产物（已回传本地）
| 产物 | 路径 |
|---|---|
| ckpt（两臂 model_best.pt） | `runs/m3b/cloud/dit_D1_w512d24_s0/model_best.pt`(561MB)、`runs/m3b/cloud/dit_D2_w576d20_s0/model_best.pt`(593MB) + 各 loss.csv/val_loss.csv |
| 训练日志 | `runs/m3b/cloud/train.log`（含 smoke+D1+D2 全程） |
| 采样图（64/臂） | `runs/m3b/cloud/samples/dit_D1/`、`dit_D2/`（png + grid.png + metrics.json + latents.npy + meta.json） |
| 盲评拼图 | `runs/m3b/cloud/blind/dit_D1/`、`dit_D2/`（blind_sheet.png/html + blind_meta.json） |
| **A 档判断题盲评页（分臂，自包含）** | `runs/m3b/cloud/blind/dit_D1/blind_review.html`(8.3MB)、`runs/m3b/cloud/blind/dit_D2/blind_review.html`(8.1MB) |
| **A 档合并盲评页（D1+D2 混排匿名，一次打完 128 题，推荐）** | `runs/m3b/cloud/blind/combined/blind_review.html`(16.4MB)；汇总脚本 `scripts/m3b_aggregate_combined.py` |
| **直观对比页（原图 / π / DiT-D1 + 问题记录框，供优化）** | `runs/m3b/cloud/compare/compare_pi_vs_dit.html`（18.8MB）；原图 `runs/m3b/cloud/compare/orig/`；生成脚本 `scripts/m3b_make_compare_html.py`、`scripts/m3b_decode_originals.py` |

### 4b. π vs DiT 生成相似度（诊断，2026-11-26）

同 caption、同 seed（sample_v3 对两臂用**相同初始噪声 z0 + 相同文本**）配对比较（n=64）：

| 指标（中位） | π vs DiT 配对(同cap同seed) | 基线：跨seed(同cap) | 基线：跨caption(同seed) |
|---|---:|---:|---:|
| latent 余弦 | **0.714** | 0.338 | 0.280 |
| 像素余弦 | 0.858 | 0.789 | 0.745 |
| 像素 Pearson | **0.533** | 0.315 | 0.197 |

- **配对 latent 余弦 0.71 ≈ 跨seed基线(0.34) 的 2.1×、跨caption(0.28) 的 2.5×**；像素 Pearson 0.53 vs 0.31/0.20。→ 两模型在**相同 (文本,噪声) 输入**下映射到**显著对齐**的 latent：学的函数高度相似（同数据/同步数下，π 的 geo/op/g_c 在此规模未产生明显不同的行为）。
- **画面目视**：两臂构型一致（同 seed），DiT(D1) 普遍更锐利/干净、π 更糊/更扭曲——与用户"DiT 人像稍优"一致。
- 说明：一部分相似来自"共享同 seed 噪声+文本"（跨seed基线也非零），但配对 vs 跨seed 的显著差距表明**模型函数层面也高度重合**。产物：`runs/m3b/cloud/compare/overlap_pairs.png`（列=π seed0 | DiT seed0 | |差|×3）、`similarity.json`、脚本 `scripts/m3b_compare_similarity.py`。
- 含义（仅诊断，不作判据）：高重合 + DiT≥π 是 **NO-ADVANTAGE（π 架构无相对优势）** 的强旁证；最终 verdict 仍以人工盲评为准。

### 5. 待办
- **人工盲评（A 档）**：把 `blind_review.html` 发给评审（人数待用户定；判据=每张能否辨认 caption 主体/场景）；导出 JSON。
- **汇总**：`python scripts/m3b_aggregate_blind.py --pi runs/m3/cloud/blind/human_review_5raters.json --dit 人名=导出.json ...`（π 用 M3 5 人票；配对在评审层）。
- 按 docs/80 §6.4 三态给 verdict，补全本文件；更新 docs/75/06/README + evidence_index。
- **不改** M2/STEP1/P3/M3 任何既有裁决；单 seed、16 cap，只能筛方向不能强证。
