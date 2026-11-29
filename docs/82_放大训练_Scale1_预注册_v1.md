# 82 放大训练（Scale-1）· 预注册 v1.0（冻结：单卡 RTX4090 串行 π→DiT 两臂 / 80k）

> 本文档为「预注册 + 结果」合并稿（版本收尾 2026-11-29）：原结果文档内容已并入下文，原结果文档编号已归并至本文档。


> 日期：2026-11-26（v1.0 冻结 2026-11-27）　｜　性质：**预注册 v1.0（冻结，2026-11-27 经用户确认后上云）**；承接 [docs/80 M3b](80_M3b_同规模DiT对照_预注册_v1.md) 的诊断与用户 2026-11-26 决策。
> 上游：[docs/75](75_完整版π架构v1_真实照片256.md)、[docs/78](78_M3_云端放大_预注册_v1.md)、[docs/80](80_M3b_同规模DiT对照_预注册_v1.md)、[docs/03 云端价格](03_云端算力方案.md)
> 用户决策（2026-11-26）：**预算 ~¥50；优先放大 π；能并行就并行（前提：并行不劣于串行）；采纳"（c）量化目标"**——以 val-flow≈0.40–0.50（本口径）+ KID 代理 + 沿途 checkpoint 标定 + 人工可辨为最终门。
> **执行决策（2026-11-27，用户，本文件据此冻结）**：**① 单卡 RTX4090；② π 与 DiT 两臂都跑（串行：先 π 后 DiT），各 80k 步；③ 按 §3.1「仅 1 张卡 → 串行」执行，不做单卡双任务并行。** 预算上限仍 **≤¥50**（单卡串行卡·时≈并行，见 §7）。

> 一句话：**不再在"两个都不能用"的 ~150M 档比烂。同步把数据（12k→24k）与参数（148M→~327M）各放大 ~2×，用"沿途 checkpoint + KID/loss 曲线"标定出"loss 到多少才出能看的图"，直接朝"可用"设计一次训练；π 为主，DiT 同规模作可用尺度对照（预算/机器允许才并行）。**

---

## 0. TL;DR

- **目标问题**：把生成推到"**人眼可用**"（可辨 ≥50% 地板）需要多大的 **数据 × 参数**；并用客观曲线把"loss↔质量"关系量出来，不再靠单项比烂。
- **两臂（同规模、同数据、同步数）**：
  - **Arm-π（主，必做）**：π_v2a **w768·d24·h12 = 327.1M**（bounded + geo_cap）。
  - **Arm-DiT（第二任务，本轮必跑）**：DiT **w768·d24·h12 = 314.5M**（与 π 差 4%，参数对齐）。
- **数据**：qwen30k（part_aa+part_ab → 30k，**24k train / 3k val / 3k test**，prompt-disjoint）。
- **步数**：**目标 80k、上限 100k，b32**（数据翻倍、步数上调）；**沿途快照 20/40/60/80/100k**。
- **标定**：每个关键快照用 `eval_kid_clip.py` 算 **KID-CLIP / CLIP-score / 多样性**（vs 留出 val 分布）+ 采 16cap×4seed 网格 → 画 **KID vs step / loss vs KID** 曲线，标定"usable 的 loss 量级"。
- **可用门（最终）**：最佳快照做 16cap×4seed 人工盲评，**可辨 ≥50%** 记为"达到可用地板"。**不宣称架构优劣**，只回答"这个规模能否可用 + loss 对应量级"。
- **并行规则**：≥2 张卡 → π、DiT 各占一卡并行（各全速，wall=max、卡·时=sum，严格不劣于串行）；仅 1 张卡 → **串行**（π 先、DiT 后），不做单卡双任务（会更慢/OOM）。
- **预算**：≤¥50（详见 §7；4090×2 并行估 ≈¥42；6 折时段更低）。

---

## 1. 背景与本轮修正（为什么不再"比烂"）

- docs/80 已证：π(148.5M) 与 DiT(140M) 在**同数据/同步数/同 seed**下 latent 余弦 0.71（基线 0.34），构型几乎一致、DiT 略清晰。但**两者都不可用**（M3 π 人评 37.5%）。
- **结论边界修正**：在"都不可用"的区间，"谁略好/略烂"**不构成架构结论**；准确说法只是"该档未测出可用差异，也无法否证 π 优势"。**架构差异只有在"可用"尺度才有意义**。
- 因此本轮目标从"比烂"改为"**奔向可用 + 量化 loss↔质量**"。用户判断（有依据）：π 的底层设计可能需要**更多数据**才能拟合到相似特征，故**数据与参数同步放大**是更高效的一步（符合 scaling law：固定算力下 N、D 同增才 compute-optimal）。

## 2. 量化目标（预注册，先立后跑）

- **本口径 loss 定义**：v-pred flow-MSE，latent 逐通道标准化。**predict-zero 基线≈2.0**；当前 M3 π val≈0.934（≈解释 53% 方差）。
- **预测目标（可证伪假设）**：出"能看/可用"的图大概要到 **解释方差 ~75–80%，即本口径 val ≈ 0.40–0.50**。本轮用沿途曲线**验证或推翻**此数。
- **客观代理（主用）**：**KID-CLIP**（生成 vs 留出 val 分布，越小越好）、**CLIP-score**（图文对齐）、**多样性**（同 cap 换 seed 的 1−CLIP 余弦）。⚠️ KID-CLIP 为 CLIP 特征 MMD，**不可与 Inception-KID 跨论文比较**，只在本实验内部纵向看趋势。
- **最终可用门**：最佳快照 **16cap×4seed 人工盲评 per-caption 可辨 ≥50%**。KID/loss 只做先导与选模，不替代人评。

## 3. 模型与训练配方（冻结）

| 项 | Arm-π（主） | Arm-DiT（必跑） |
|---|---|---|
| 骨干 | π_v2a **w768·d24·h12 = 327.1M** | DiT **w768·d24·h12 = 314.5M** |
| 表征 | 冻结 SD-VAE + patch2（256 token×16） | 同 |
| 数据 | qwen30k 24k train / val[0:64] 监控 | 同 |
| 精度 | bf16 | bf16 |
| batch | b32 | b32 |
| 步数 | **目标 80k，上限 100k**（每 2k val；每 20k 快照） | 同 |
| 优化 | AdamW lr1e-4 / wd0.01 / cosine / warmup500 / EMA0.9995 / clip1.0；**v2_op_mode=bounded, v2_geo_cap** | lr1e-4，其余同（无 v2 补丁） |
| 采样 | 16cap×4seed×30步 cfg3.0 | 同 |

- **π 关键**：24 层深度已是 bounded 稳定区；本轮只加宽（512→768），**沿用 bounded+geo_cap**（M3 已证 legacy 会 NaN）。
- **上机先 200 步 smoke**（两臂）确认无 NaN/OOM 再正式跑。
- **命令（服务器 /home/<user>/pi）**：
```bash
# π 主臂
python3 scripts/train_v2_fast.py --arm pi_v2a --patch 2 \
  --data runs/real/qwen30k/latents.npy --text_npz runs/real/qwen30k/text_emb.npz --split_json runs/real/qwen30k/split.json \
  --width 768 --depth 24 --heads 12 --pred v --text_mask --text_dropout 0.1 \
  --v2_op_mode bounded --v2_geo_cap --v2_pos none --ema_decay 0.9995 \
  --steps 80000 --batch 32 --val_every 2000 --val_max 64 --save_best --ckpt_every 20000 --log_every 500 --max_hours 14 \
  --out runs/scale/cloud/pi_327m_s0
# DiT 对照臂
python3 scripts/train_v2_fast.py --arm dit --patch 2 \
  --data runs/real/qwen30k/latents.npy --text_npz runs/real/qwen30k/text_emb.npz --split_json runs/real/qwen30k/split.json \
  --width 768 --depth 24 --heads 12 --pred v --text_mask --text_dropout 0.1 --ema_decay 0.9995 \
  --steps 80000 --batch 32 --val_every 2000 --val_max 64 --save_best --ckpt_every 20000 --log_every 500 --max_hours 14 \
  --out runs/scale/cloud/dit_314m_s0
```

### 3.1 并行 vs 串行（满足用户"不劣于串行"）
- **≥2 张卡**：开两个实例（各 1 卡），π 与 DiT 并行；每臂全速 → wall≈max(Tπ,TDiT)、卡·时=Tπ+TDiT = **与串行相同成本、更短 wall**。**判定**：仅在"每臂全速（独占一卡）"时并行；若只能挤一卡 → 不用并行。
- **仅 1 张卡**：**串行**（先 π 后 DiT）。禁止单卡双任务（互相拖慢≈串行甚至更慢 + OOM 风险）。
- 简言之：**并行只在"独占卡"时用，保证不劣于串行；否则串行。**

## 4. 数据：qwen30k（服务器端构建）

- 源：`part_aa`(15k) + `part_ab`(15k, 21.5GB, 已探测可用) → 抽取/合并去重 → **30k**，**prompt-disjoint 24k/3k/3k**；VAE 编码 latents + CLIP 编码 text_emb（服务器有 diffusers）。
- 脚本：`scripts/_ms_download.py`（或 bootstrap 扩展下 part_ab）→ `prep_qwen_dataset.py --tar part_ab` → `build_qwen30k.py`。产物 `runs/real/qwen30k/{latents.npy,text_emb.npz,split.json,caps}`。
- 口径：`latents.npy = raw×sf`；训练内部 `(L-cmean)/cstd`，采样 `*cstd+cmean`，**勿二次去标准化**。
- 磁盘/带宽：下载 43GB + 编码 30k 图，约 1–1.5h/实例（GPU 计费）。

## 5. 沿途标定协议（本轮核心：把 loss↔质量量出来）

1. **快照**：`--ckpt_every 20000`；用快照助手把 `ckpt.pt` 另存为 `snap_{step}.pt`（避免覆盖）。
2. **采样**：对快照 40k / 60k / 80k（及 100k，若跑）各采 **64 个留出 val caption × 4 seed = 256 图**（KID 需要足够样本）+ 16cap×4seed 网格（人看）。
3. **客观指标**：`eval_kid_clip.py --gen arm=<dir> --val_latents runs/real/qwen30k/latents.npy --split_json runs/real/qwen30k/split.json`（服务器有 diffusers+CLIP）→ KID-CLIP / CLIP-score / 多样性。
4. **出曲线**：`KID-CLIP vs step`、`val_loss vs KID-CLIP` → 读出"KID 开始进入低平台/可用"对应的 **val_loss 量级**，验证 §2 的 0.40–0.50 假设；并看是否**在 256² 上平台化**（→ 下一步转 512² 而非继续堆参数）。
5. **选模**：以 KID-CLIP 最低 + 人评为准选最佳快照。

## 6. 判据与出口

| 观测 | 出口 |
|---|---|
| 最佳快照 人工盲评 ≥50% | **USABLE 达成**：记录"可用所需 loss/KID 量级 + 规模档"，作为标尺 |
| KID 持续下降但人评仍 <50% | **未达但接近**：记录曲线与差距，按曲率决定"再 1.5× 规模"或"转 512²" |
| KID 在 256² 平台化（加步不降） | **256² 分辨率墙**：结论=该分辨率上限，下一版提 512² |
| smoke OOM/NaN | 修配置/降 batch 一次；仍失败 STOP |

> **不作架构优劣结论**（除非两臂都跑到可用档且差异显著，那才另议）。不改 M2/M3/M3b 既有裁决。

## 7. 预算（≤¥50）与时间

| 项 | 4090×2 并行估算 |
|---|---|
| 数据构建 2×~1.3h | 2.6 卡·h |
| π 80k @~2.5 it/s ≈ 8.9h；DiT 80k @~3.0 it/s ≈ 7.4h | 16.3 卡·h |
| 快照采样+KID（2 臂 ×3 快照） | ~1 卡·h |
| **合计** | **≈20 卡·h ≈ ¥40（@¥2/h）**，6 折更低 |

- 上限 **¥50**；优先保 π，DiT 若预算不足可砍。超 ¥50 STOP。`supplying` 起计费，跑完立即 `close`。
- 若仅 1 卡串行：≈16h 串行 + 数据，卡·时相近、wall 更长，仍在预算内。

## 8. 交付物
- 本预注册 `docs/82...`；结果 `docs/82_放大训练_Scale1_预注册_v1.md`。
- ckpt 快照、Qwen30k 数据报告、KID/loss 曲线图、抽样网格、人工盲评页（复用 m3b 生成器，分臂标签版+盲评版）。
- 证据索引 evidence_index 追加。

## 9. 诚实边界
1. **loss 不可跨设定搬运**；0.40–0.50 是本口径的**可证伪假设**，以实测曲线为准。
2. **256² 分辨率**与**qwen 合成域**是并列限制；本轮只测"规模"能否破局，不外推真实照片。
3. 单 seed、16 cap 人评功效有限；**KID 是指标非判决**。
4. 并行仅"独占卡"时采用，保证不劣于串行。

## 10. 一句话
**数据×参数各 ~2×（qwen30k + π 327M 为主、DiT 314M 对照），80–100k 步、沿途快照算 KID + 采样，标定"loss/KID 到多少才可用"并直取可用地板；π 优先、独占卡才并行、不劣于串行、≤¥50；只回答"能否可用+对应量级"，不宣架构优劣。**


---


## 83 放大训练（Scale-1）· 结果

> 日期：2026-11-27 → 2026-11-28（人工盲评 2026-11-29）　｜　性质：**执行结果（已完成，含正式人评）**；预注册 [docs/82](82_放大训练_Scale1_预注册_v1.md) v1.0（2026-11-27 冻结）。
> 机器：Cephalon **RTX4090 24GB**（ssh_time，mission `2126262152618827776`），2026-11-28 17:11 已 `close`（state=succeed）。
> 一句话：**数据×参数各 ~2×（qwen30k + 327M/314M）、80k 步后，生成相较 M2/M3 明显改善；但 5 人人工盲评（per-caption 合并）显示 π 37.5% 未过 50% 门、DiT 53.8% 勉强过且依赖 1 名宽松评审——"可用"只能说 DiT 勉强触边、π 未达。** 另：π-327M 在 lr1e-4 后段发散、**lr5e-5 才稳定跑满 80k**（val 0.908）。

---

### 0. 结论速览
| 项 | π_v2a 327M | DiT 314M |
|---|---|---|
| 训练步数 | **80,000**（lr5e-5；lr1e-4 发散见 D5） | **80,000**（lr1e-4） |
| val-flow（本口径） | **0.9082 @80k（全程单调下降，best@80k）** | best **0.9233@62k**，终 0.9435 |
| it/s / 峰值显存 | 2.42 / 9.68GB | ~3.8 / — |
| R = cross/same | 1.115 | 1.281 |
| KID-CLIP↓（vs qwen15k 留出代理） | 0.309 | **0.202** |
| CLIP-score↑ / 多样性↑ | 0.215 / 0.136 | **0.232 / 0.162** |
| 作者目视可辨认度 | 清晰可辨（构图干净） | 清晰可辨（脸更锐，个别文字伪影） |
| **人工盲评 per-caption 合并（5人）** | **37.5%（30/80）❌** | **53.8%（43/80）✅** |
| 人工盲评（4 名严格评审，去 jgg 宽松者） | 23.4%（15/64）❌ | 42.2%（27/64）❌ |

> ⚠️ KID/CLIP 为最终 checkpoint、参考分布用 qwen15k 留出代理；仅内部对比。**沿途 KID-vs-step 曲线缺失**（D6）。**人工盲评 verdict 见 §11。**

---

### 1. 关键结果（三条）
1. **规模+数据放大明显改善**：148M/12k（M3 人评 37.5%）→ **327M/30k/80k**，采样网格中狐狸骑士、汽车、肖像、鲸、舞者、街景、青蛙、日落等**多数清晰可辨认**（见 §5）。但**5 人盲评更严**：π 37.5% 未过、DiT 53.8% 勉强过 50% 门且依赖 1 名宽松评审 → **"可用"只能说 DiT 勉强触边、π 未达；作者目视偏乐观**。
2. **π-327M 的 lr 敏感性（新发现）**：lr1e-4 在 ~28k 后 val 1.143→1.54 发散；lr **5e-5 完全修复**、稳定跑满 80k（val 0.908）。→ 327M 档 π 需按 scaling 缩放 lr（~5e-5）。
3. **val-loss 与感知质量再次分叉**：π val-flow 更低（0.908 vs 0.923），但 DiT 的 KID/CLIP/多样性更好，且人评 DiT≥π。**val-flow 不能当画质判据**。

> 不宣称架构优劣（单 seed、16cap、代理 KID、评审异质性大）。记录：该规模可出多数可辨图、π 的 lr 稳定性问题、DiT 感知与人评略优但仅勉强。

---

### 2. 训练事实
| 臂 | 骨干 | 参数 | 步数/batch | lr | val 曲线（2k/10k/20k/40k/60k/80k） |
|---|---|---:|---|---|---|
| π | pi_v2a w768 d24 h12（bounded+geo_cap） | 327.10M | 80000 / b32 | **5e-5** | 1.948 / 1.728 / 1.546 / 1.088 / 0.934 / **0.908** |
| DiT | dit w768 d24 h12（adaLN-Zero） | 314.46M | 80000 / b32 | 1e-4 | 1.940 / 1.688 / 1.435 / 1.061 / 0.925 / 0.944（best 0.9233@62k） |

- 均 bf16、EMA0.9995、patch2 256token、text_mask+text_dropout0.1、grad_checkpoint。π 重跑 33075s（9.19h）；DiT ~5.9h。

### 3. 数据
- `qwen30k`：n=**30000**，split **24000/3000/3000**（prompt-disjoint seed0），latents std≈[0.90,1.08,0.83,0.71]（已修 build_qwen30k std=0 bug）。

### 4. 采样与指标（16cap×4seed×30步 cfg3.0）
- R（caption 敏感度）π 1.115 / DiT 1.281；同 cap 换 seed RMS π 1.116 / DiT 1.034。
- KID-CLIP↓ π 0.309 / **DiT 0.202**；CLIP↑ π 0.215 / **DiT 0.232**；多样性↑ π 0.136 / **DiT 0.162**。
- **人工盲评（5 人，2026-11-29 正式；§11）**：per-caption 合并 **π 37.5%（30/80，Wilson[27.7,48.5]）未过；DiT 53.8%（43/80，[42.9,64.3]）勉强过**。DiT 在 5/5 评审均 ≥ π；异质性大（jgg 极宽松，余 4 人严）。

### 5. 直观对比
- π 网格：`runs/scale/cloud/extracted/samples/pi_327m/grid.png`；DiT：`.../dit_314m/grid.png`
- 盲评拼图：`runs/scale/cloud/extracted/blind/{pi_327m,dit_314m}/blind_sheet.png`

### 6. 偏差与坑（详见 runs/scale/cloud/deviation_log.md）
- D1 part_ab 大 tar 续段→拼接+skip15450；D2 build_qwen30k std=0→NaN 已修；D3 CLIP xet 卡死→plain HTTPS；D4 数据构建 ~3h；**D5 π lr1e-4 发散→lr5e-5 重跑**；**D6 KID-vs-step 目录名 bug 缺失**。

### 7. 预算（实际）
- `total_consume` = **48,960 ≈ ¥49.0**（≤¥50 ✅）。机器已 close。

### 8. 产物（已回传本地 runs/scale/cloud/）
- ckpt：`pi_327m_s0/model_best.pt`(val0.908)、`dit_314m_s0/model_best.pt`、`pi_327m_lr1e4_best.pt`、loss/val csv
- 采样：`extracted/samples/{pi_327m,dit_314m}/`；盲评：`extracted/blind/{...}/`；`kid_final.json`、`results_scale.tar.gz`
- 盲评工具/结果：`runs/scale/cloud/blind/scale1_blind_review.html`、`scale1_verdict.json`、`README_SCALE1_BLIND.md`

### 9. 出口与下一步
- **可辨认度（人评裁决）**：5 人 per-caption 合并 π **37.5% 未过**、DiT **53.8% 勉强过**；4 严格评审下均 <50%。→ **DiT 略优、仅勉强触边；π 未达；非"两臂都可用"。**
- 下一步：(a) 结论定稿：**DiT 略优、差异主要在人像**（不再扩样）；(b) 数据×参数继续放大或换 512²（见 docs/86）；(c) 若要 KID-vs-step 重跑快照采样（修 D6）。
- 不改 M2/STEP1/P3/M3/M3b 既有裁决。

### 10. π vs DiT latent / 像素重合度（同 caption 同 seed 配对）
| 指标（中位） | 配对 π vs DiT | 基线：同cap换seed | 基线：同seed换cap |
|---|---:|---:|---:|
| latent 余弦（flat） | **0.794** | π 0.390 / DiT 0.489 | π 0.311 / DiT 0.206 |
| latent 余弦（token-mean） | 0.961 | — | — |
| 像素 cos / Pearson | 0.916 / 0.713 | — | — |

- 整体高度重合（0.794≈换seed 2×）；**人像最分化**：latent 0.708 < 非人像 0.813；像素 0.903 < 0.936。最低配对全为人像（浮世绘眼镜男 0.622 等）。
- 目视（`portrait_compare_pi_vs_dit.png`）：c12/c08/c03 **π 脸部重影/五官错位**、DiT 脸干净；c09 蓝紧身女 **DiT 文字乱码、π 更完整**。
- 结论：π 与 DiT 高度同源，**人像是 π 薄弱点（重影）**；与"π val 低但感知不占优"一致。数据/脚本：`latent_overlap_pi_vs_dit.json`、`pixel_overlap_pi_vs_dit.json`；`scripts/scale_latent_overlap.py`、`scale_pixel_overlap.py`。

### 11. 人工盲评正式 verdict（5 人，2026-11-29）
> 工具：`scale1_blind_review.html`（128 题：两臂各 64，随机混排隐藏臂）；判据：per-caption 可辨（同 cap 任一 seed 判"是"）≥50%。汇总：`scripts/scale1_make_verdict.py` → `scale1_verdict.json`。

**逐评审 per-caption 可辨（是/16）**：
| 评审 | π 327M | DiT 314M | Δ(DiT−π) |
|---|---:|---:|---:|
| echo | 6 | 7 | +1 |
| U1（reviewer） | 3 | 8 | +5 |
| U2（reviewer） | 1 | 3 | +2 |
| 7 | 5 | 9 | +4 |
| jgg（完整CSV） | 15 | 16 | +1 |
| **合并（5人 ×16=80）** | **30/80 = 37.5%** | **43/80 = 53.8%** | — |
| Wilson 95%CI | [27.7%, 48.5%] | [42.9%, 64.3%] | — |

- **判据（≥50%）**：**π NOT-USABLE（37.5%）**；**DiT USABLE（53.8%，勉强）**。

![Scale-1 blind verdict](assets/paper/fig_scale1_blind_verdict.png)
*左：每评审 π vs DiT（5/5 DiT≥π）；右：合并率±Wilson；红虚线=50% 门。*
- **DiT ≥ π 在 5/5 评审**（配对 caps 均值 +2.6 ≈ +16pp；sign 检验 p=0.0625，弱显著）。
- **异质性/敏感性**：`jgg` 极宽松（π15/16、DiT16/16），其余 4 人很严（π1–6、DiT3–9）。**去掉 jgg：π 23.4%（15/64）、DiT 42.2%（27/64），两臂均 <50%** → **DiT 的"过线"脆弱**，不能写成"DiT 明确可用"。
- **诚实结论**：本 5 人面板下 **DiT 略优于 π（方向一致但功效弱）、仅勉强触 50% 边；π 未达**；按用户确认以本 5 人定稿、**不再扩样**；**差异主要在人像**（与 §10 latent 人像最分化 0.708<0.813 + `portrait_compare` 一致）。**不宣称架构优劣。**

### 12. 一句话
**Scale-1（30k/327M/314M/80k）相较旧档明显改善；5 人盲评：π 37.5% 未过、DiT 53.8% 勉强过（且依赖 1 名宽松评审）；π-327M 需 lr5e-5；val-loss 与感知/人评分叉；人像是 π 的薄弱点。**
