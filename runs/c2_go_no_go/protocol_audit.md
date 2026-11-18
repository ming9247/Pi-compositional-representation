# docs/49 C2 重建-only Go/No-Go 预注册协议 · 独立审计

> 审计人：eval-harness（独立于 docs/49 作者）
> 日期：2026-11-15
> 审计对象：`docs/49_C2重建GoNoGo_预注册.md`（全文，134 行）
> 交叉依据：`docs/43_架构下一步路线图.md` §6、`docs/48_B0_C_A30执行结果与裁决.md` §6
> 审计方式：**静态审计**（读协议、读 `pi/models/gaussian_tokenizer.py`、`pi/models/patch_ae_256.py`、`scripts/train_c2_tokenizer.py`、`scripts/train_patch_ae_256.py`、`runs/real/qwen15k/split_v2.json`、`runs/c2_go_no_go/data_check.json`、`runs/c2_go_no_go/vae_audit_details.json`）。未跑正式评测/训练，未产生任何正式指标。

---

## 0. 结论摘要（先看这个）

**总体结论：协议的科学方向与 G1/G2/G3 框架是对的，但以当前文字不能直接作为“先注册、后执行”的判决书。** 有 **7 条 must-fix**（其中 3 条会直接改变 G2 的胜负解释、1 条影响 G1 的模型选择公平性、1 条使 G3 不可执行、1 条使预注册不可核验、1 条是现成实现 bug），修完之前不应启动正式长训练/正式指标记录。

| # | 检查项 | 结论 | 等级 |
|---|---|---|---|
| 1 | 4096 维口径（K×d vs 几何量） | **需修改**：K×d 只是内容维，几何量 5K 是逐图必须随 latent 传输的信息；按当前口径，1024/2048/4096 三个预算点的 C2 实际总维是 2304/3328/5376，对 patch AE 的 1024/2048/4096 分别多 **+125%/+62.5%/+31.25%** | **must-fix M1** |
| 2 | 8×8 patch AE 定义 | **需修改**：术语有两种常见含义；须写死“8×8 latent grid（每 token 32×32 px，64 token）”，并固定 width/depth/参数量；附录 `patch=8px（32×32×4）` 用当前 `PatchAE256` **无法构建**（其强制 32px/token） | **must-fix M2** |
| 3 | G2 RD 判据可执行性 | **需修改**：`高于`、`不被支配`、`差值`、哪个 K 配置参与判决都未定义；无法从协议推出唯一判决 | **must-fix M3** |
| 4 | G3 时延代理（4060→4090） | **需修改**：`略超`、外推公式、4090 具体型号/TGP、判决统计量均未定义；`4060<20ms ⇒ 4090 必然通过` 在 CPU/启动开销主导时不成立 | **must-fix M4** |
| 5 | G1/G2 模型选择口径 | **需修改**：训练监控用 val[:256]，正式评测用 val[:512]，前 256 张参与了选 checkpoint → 选择泄漏；且 `model_best.pt` vs `model_best_ema.pt` 未指定 | **must-fix M5** |
| 6 | 预注册完整性 / 结果后改判据 | **需修改**：docs/49 当前在 git 中是 untracked，无 SHA256/commit；已存在 `pilot_c2_k256` 的 val 指标，必须明确 pilot 非正式并冻结协议/代码 hash | **must-fix M6** |
| 7 | PSNR 实现正确性 | **需修改（实现层）**：`train_c2_tokenizer.py` 的 `evaluate()` pooled PSNR 把 batch 乘了两次，batch=8 时 pooled 偏低约 9 dB；不得用该列作为正式 pooled 指标 | **must-fix M7** |
| 8 | PSNR 公式口径 | **可执行**（公式清楚）；需补 clamp / std(ddof) / pooled 定义 / fp32 / 逐图像 MSE 细则 | should-fix S1 |
| 9 | 数据与索引 | **可执行**：`images_256.npy` = (15000,256,256,3) uint8，split val=1500，`data_check.json` 已逐像素抽验；行序 = manifest | 无需修 |
| 10 | C2 架构规格 | **基本可执行**：K=256,d=16,splat_grid=64 的实现已存在；但参数公平性与“同量级”不成立（见 M2） | 部分需修 |
| 11 | 训练配方 | **大体可执行**；缺“延长到 20k”的精确定义与 checkpoint 选择规则 | should-fix S2/S3 |
| 12 | 产物清单 | **部分可执行**：评测脚本本次交付；`rd_curve.png` 的生成器/汇总口径未定义 | should-fix S4 |

> 一句话：**不改 M1–M7，跑出来的数字无法支撑“C2 是否在同等率下优于 patch AE”的结论；改了之后协议可以执行。**

---

## 1. Must-fix（按修复优先级）

### M1（最高优先）· 4096 维口径把“几何量”当成免费信息，系统性偏向 C2

**协议原文（docs/49 §2）**：K=256、d=16 → K×d=4096 内容维；μ/σ/α 的 5 维/基元“单独披露，不计入 4096 内容维”，附录另报 K×(d+5) 敏感性。

**问题**：C2 的 μ、σ、α 是**编码器从每张输入图预测出来的、解码器必须接收的张量**（`pi/models/gaussian_tokenizer.py::PrimitiveEncoder.forward` 返回 `mu, sigma, h, alpha`；`PrimitiveDecoder.splat` 用它们做 Gaussian splatting）。它们不是固定网格位置那种“全图共享、零信息”的结构先验，而是**逐图 side information**，必须计入率。patch AE 的 8×8 网格位置是固定结构，不需要传输位置码；C2 的自适应几何恰恰是它要证明的“函数基元”卖点。把作为 treatment 的几何量排除在预算之外，等于**用被测变量本身给实验组让利**。

**量化影响（协议 §2.2 的三个预算点全部受影响）**：

| 预算点（协议称“内容维”） | C2 配置 | C2 内容维 K×d | C2 几何维 5K | C2 实际总维 K×(d+5) | patch AE 总维（8×8,c） | C2 相对 patch AE 的实际维数溢价 |
|---|---:|---:|---:|---:|---:|---:|
| 1024 | K=256,d=4 | 1024 | 1280 | **2304** | 64×16 = 1024 | **+125.0%** |
| 2048 | K=256,d=8 | 2048 | 1280 | **3328** | 64×32 = 2048 | **+62.5%** |
| 4096 | K=256,d=16 | 4096 | 1280 | **5376** | 64×64 = 4096 | **+31.25%** |

补充：§2.2 的 token 扫描 K=64,d=64 总维 = 4416（+7.8%），K=128,d=32 总维 = 4736（+15.6%）。也就是说，**当前“主配置”K=256,d=16 恰好是几何溢价最大的配置**；如果 G2 用 K×d 比较而把 K=64/128 只当附录，等于把最有利于“基元少、几何少”的配置藏起来。

**修法（任选其一，必须写进协议且只选一个主口径）**：
1. **主口径改为总维**：每个预算点用 `K×(d+5)` 与 patch AE 的 `64×c` 对齐。若保持 K=256，则 4096 总维对应 d≈11（`256×(11+5)=4096`）；1024/2048 点同理重算 d。G2 的所有比较和 RD 曲线都按总维画。
2. **主口径保留 K×d，但加“等总维”对照**：在 4096 内容维之外，再加一个 `K=256, d=11 ≈ 4096 总维` 的 C2 点与 `patchAE 64×c, c=84`（5376 总维）对照；G2 的通过必须同时满足“内容维口径”和“总维口径”，否则只算敏感性分析。
3. **若坚持“几何量免费”**：必须在协议中明确论证“μ/σ/α 可从 h 或固定规则无损导出”，并给出可执行的反例检查；否则不能把 G2 结论写成“同预算”。

**影响**：不修则 G2 的“同预算”前提不成立，C2 在低预算点尤其占便宜；即使 C2 赢了也不能排除“多传 31–125% 的比特”这一解释。**这是本审计的第一 must-fix。**

---

### M2 · “8×8 patch AE”定义与参数量匹配不可执行；附录 8px 变体当前无法构建

**问题 A：术语歧义。** “8×8 patch AE”在项目里至少有两种读法：
- (i) **8×8 latent token 网格**：64 个 token，每 token 覆盖 32×32 px，`latent_ch=64` → 4096 维。这是 docs/49 §2.1 括号里想表达的主基线，也是 `pi/models/patch_ae_256.py` 实现的；
- (ii) **8×8 px 的 patch**：32×32=1024 个 token，若每 token 4 维也是 4096 维。这是 §2.1 附录提到的“patch=8 px”强基线。

当前协议只在 §2.1 的一句注释里区分，正文和 G2 判据都写“8×8 patch AE”，读者/实现者很容易做错。**必须把主基线写成不可歧义的形式**：`latent grid = 8×8（64 tokens，每 token 32×32 px），latent_ch=64，总维 4096`。

**问题 B：架构/参数量未固定。** 协议只说“同量级宽度/深度”“参数量与 patch AE 控制在 ±25% 内”，这不是可执行规格。当前实现的静态测算：
- `PatchAE256(PatchAE256Config(latent_ch=64))` 默认 `width=64, enc_blocks=1, dec_blocks=1` → **9.55M** 参数；
- `GaussTokenizer(GaussTokenConfig(K=256,d=16))` → **4.97M** 参数；
- 两者相差 **+92%**，远超 ±25%；而且 patch AE 在 c=16/32 时约 9.33/9.41M，C2 约 4.96M，同样约 +88%。这会让 C2 在“小参数”条件下比赛，赢了可能是架构，输了也难以解释。
- 把 patch AE `width` 降到 48：c=64 时约 5.43M，相对 C2 +9%，才落在 ±25% 内。**建议协议直接固定每个预算点的 patch AE width（例如 48），并把参数量表预先登记。**

**问题 C：附录的 8px 变体当前无法构建。** `PatchAE256.__init__` 有硬校验 `image_size == 32 * grid`（每 token 32×32 px）；要构造 32×32 token（每 token 8×8 px）需要 `image_size=32*32=1024`，在 256² 输入下会直接 `ValueError`。因此 §2.1 承诺的“patch=8 px 强基线”**目前不存在实现**。要么新增 `patch_ae_8px_256.py`，要么在协议里明确附录基线“可选、不参与 G2、本次不交付”，不能既写进产物又无法构建。

**修法**：
- 正文改为“latent grid 8×8（patch size 32 px，64 tokens × latent_ch），主配置 latent_ch=64”；
- 固定编码器/解码器 width、blocks、参数量（见上），在 §2.1 表格增加“参数量”一列并给出实测值；
- 附录 8px 变体：明确是否实现、用哪个文件/配置、若实现必须同样固定参数量并单独披露；若不做则删除该承诺。

---

### M3 · G2 的 RD 判据有三种无法落地的表述

**协议原文（docs/49 §0）**：“C2 的 PSNR **高于** 8×8 patch AE 同预算点，且 C2 的 RD 曲线**不被 patch AE 在任何已测预算点支配**”；同时“若 G2 的**差值** <0.2 dB，追加 seed 1 复测”。

**三个未定义点**：
1. **“高于”没有容差**：单 seed 的 ±0.1–0.3 dB 训练噪声下，严格 `>` 会让随机种子决定胜负；必须定义最小效应量/非劣界。
2. **“不被支配”没有定义**：是“每个预算点 C2 ≥ patch AE”，还是“只要 4096 点 C2 高、其它点允许低”？还是 RD 凸包意义下不被支配？三种解释可给出不同判决。
3. **“差值”指哪个差**：是 4096 主点差，还是三个预算点差值的最小值？seed1 规则对哪个量生效未写。

**建议写成如下可执行条款（示例，需 Lead 确认后写入协议）**：
- 固定主判决预算点集合 `B = {1024, 2048, 4096}`（总维或内容维按 M1 选择）；每个预算点的主配置固定为 `C2 K=256,d∈{4,8,16}` 对 `patchAE 8×8,c∈{16,32,64}`；K=64/128 扫描只作附录，不参与 G2。
- 定义 `Δ_b = mean_psnr(C2@b) − mean_psnr(patchAE@b)`（同一组 512 张 val、同一 fp32 评测脚本、逐图 PSNR 的算术平均）。
- **G2 PASS 当且仅当**：`Δ_4096 ≥ +0.2 dB`，且对所有 `b∈{1024,2048}` 有 `Δ_b ≥ −0.2 dB`（非劣），且不存在某个 `b` 使 `patchAE − C2 ≥ +0.2 dB`（即“不被支配”按 0.2 dB 容差定义）。
- 若 `|Δ_4096| < 0.2 dB`，按 §0 追加 seed 1，以 **2 seed 的每图 PSNR 均值的算术平均**重算 `Δ_4096` 再判决；若 seed 1 缺失/失败，报“无法判决”，不得用 seed 0 单方面通过。
- 同时报告 paired bootstrap（按同一张图配对重采样 10,000 次）的 95% CI；CI 作为解释性指标，除非协议另行把它设为门（不能结果出来后再改成门）。
- 任何“C2 在某个点更高”的附加结论必须列出全部预算点的表，不能只挑 4096。

**影响**：不修则结果出来后可以按“哪种解释有利”选择判据，G2 实质不可证伪。

---

### M4 · 4060→4090 时延代理不可执行；“必然通过”过强

**协议原文（docs/49 §0 G3）**：256² 单图解码 <20 ms（4090 级）；本机 4060 Laptop 作为保守代理；“若 4060 已 <20 ms，则 4090 **必然**通过；若 4060 **略超**，则按实测 FLOPs/带宽外推并明确标注”。

**问题**：
1. **“略超”没有数值边界**：20.1 ms 算略超、40 ms 算不算？不同处理会给出不同结论。
2. **外推公式不存在**：FLOPs 比值、带宽比值、是否含 CPU/启动开销、用 FP32 还是 TF32/FP16 峰值，全部未定义；而且 C2 的 `PrimitiveDecoder.splat()` 是 Python 分块循环（`pi/models/gaussian_tokenizer.py:174-190`），CPU 侧固定开销不会随 4090 的 GPU 算力线性缩小，纯 FLOPs 外推会高估 4090 收益。
3. **“必然通过”不成立**：若 4060 的 19.9 ms 中大部分是 CPU 调度/内存分配/启动开销，4090 可能仍是 ~15–19 ms；反之如果 GPU 占主导则会更快。应说“预期通过，需实测确认”，不能写“必然”。
4. **“4090 级”未定义**：RTX 4090 24GB（450W）与 4090D、4090 Laptop 性能差异明显；TGP/功耗墙必须写死。
5. **判决统计量未闭合**：G3 表写“计时 50 次中位数”，§4 又要求报 mean/median/p95；到底哪个数对 20 ms 负责？p95 超了但 median 没超怎么判？
6. **测量协议需固定**：decoder-only（encode 排除）、batch=1、fp32、TF32 关、warmup 20、每次 `torch.cuda.synchronize()` 包围、输入 prims 预先算好。

**修法（建议最保守且可执行）**：
- 固定目标：`RTX 4090 24GB（desktop, 450W）` 或明确写成 `4090-class（具体型号待定，不作为 G3 主判）`；本机代理固定为“RTX 4060 Laptop 8GB，TGP 以 `nvidia-smi -q -d POWER` 记录为准”。
- 判决统计量：**median**（50 次）<20 ms 为通过；同时报 mean/p95/min/max/峰值显存。
- 若 4060 median <20 ms：**G3 通过（代理方向）**，但结果文档必须写“4090 未直接实测，按代理推断”，不能写“4090 实测”。
- 若 4060 median ≥20 ms：**不允许用“略超”模糊处理**。要么 (a) 直接 NO-GO（最保守），要么 (b) 在协议中预注册唯一的 `t_4090_est` 公式（含 CPU 固定项，或直接用 4090 实测），并规定只有当 `t_4090_est < 20 ms − 安全裕量（如 2 ms）` 时才算通过；否则 NO-GO。
- 建议在正式评测前用**同一 decoder-only 脚本**在 4060 上先做一次 pilot，记录 GPU 型号、TGP、median/p95；若 pilot 已经 <20 ms，G3 不再需要外推（但仍需用正式 checkpoint 复测一次）。

> 备注：开发期一次非正式接口冒烟（随机权重、仅验证脚本路径）在 RTX 4060 Laptop 上得到 decoder-only median≈13.6 ms（fp32、TF32 关、warmup20/50）；这说明按当前实现 G3 很可能在 4060 上已通过，**但这不能替代正式 checkpoint 的正式测量**，也不能据此写“4090 必然”。

---

### M5 · G1/G2 的模型选择泄漏与 checkpoint 规则缺失

**问题 A：监控集嵌套在正式评测集里。** `docs/49 §1` 规定“前 512 张做 PSNR；前 256 张用于训练期监控”。`scripts/train_c2_tokenizer.py:125` 用 `va_idx[: args.val_limit]`（默认 256）做监控，并按该 256 张的 PSNR 保存 best；正式 G1 又用 val[:512]——**前 256 张既参与选 checkpoint，又参与判决**。这不是灾难性泄漏，但会让 G1 的 30.0 dB 门槛系统性偏乐观，且两个模型受影响程度未必相同（不同模型对同一子集的过拟合不同）。

**问题 B：best 到底是 raw 还是 EMA。** `train_c2_tokenizer.py:201-215` 同时保存 `model_best.pt`（raw）与 `model_best_ema.pt`（EMA shadow）；协议只写“保存 best”。如果评测时从两个里挑更高的，就是结果后选择（post-hoc selection）；而 `train_patch_ae_256.py` 只保存 raw best，两臂不对称。

**修法**：
- 监控集与正式评测集**不相交**：例如监控 `val[0:256]`，正式 G1/G2 用 `val[256:768]`（512 张）。`scripts/eval_c2_go_no_go.py` 已支持 `--val-offset 256`；协议要写明这一点。若坚持用 val[:512]，至少在结果文档同时报告 val[256:512] 的“未参与选择”子集作为敏感性分析。
- 预注册**唯一 checkpoint 选择规则**：两臂统一取 raw `model_best`（或两臂都实现 EMA 后取 EMA best），并禁止在正式评测阶段比较多个 checkpoint 选最高。建议在协议 §3 增加一行“正式评测使用 monitor split 上 early-stop 选出的 `model_best.pt`；不得用正式 512 张重新选模型”。
- 选择指标也要统一精度：`train_c2_tokenizer.evaluate` 用 bf16 autocast，`train_patch_ae_256.evaluate` 也用 bf16；最终 `eval_c2_go_no_go.py` 用 fp32。选择只看 monitor 的 bf16 指标没问题，但正式报告必须是 fp32 且同一脚本；两者不能混用。

---

### M6 · 预注册完整性：docs/49 未入库、pilot 指标已出现，必须冻结 hash

**事实**：
- `git status` 显示 `docs/49_C2重建GoNoGo_预注册.md` 为 `??`（untracked），没有 commit、没有 SHA256；`pi/models/gaussian_tokenizer.py`、`scripts/train_c2_tokenizer.py` 也 untracked。
- 已有 `runs/c2_go_no_go/pilot_c2_k256/train_log.csv`，记录 step 200/400 的 val PSNR（12.33/12.84 dB）——不管它是不是正式实验，**协议 §0“未见任何 val 指标前修正实现 bug”这句话的事实基础已经被打破**，必须明确 pilot 的定位。

**修法（在正式训练启动前完成）**：
1. `git add` + commit docs/49、模型文件、训练脚本、评测脚本；把 commit hash 与 `docs/49` 的 SHA256 写进 `runs/c2_go_no_go/protocol_audit.md` 或结果文档开头。
2. 在协议/结果文档中声明：`pilot_c2_k256` 为**非正式**冒烟（仅验证形状/速度），其 val 指标不用于任何判据；正式指标从 `formal_run_start_utc` 时间戳之后开始记录。
3. 如果 pilot 之后修改了模型结构/超参（包括 K、d、width、loss、lr），必须当作“实现修订”记录 diff，并重新冻结模型代码 hash；不得在正式结果阶段再改模型。
4. 结果文档必须给出“协议 hash vs 实际执行代码 hash”的比对，证明判据未在结果后改动。

---

### M7 · 实现层 must-fix：`train_c2_tokenizer.py` 的 pooled PSNR 算错（batch 倍）

**证据**：`scripts/train_c2_tokenizer.py:55`：
```python
sq += float(mse.sum().item()) * x.shape[0]   # mse 已经是逐图 MSE，又乘了一次 batch
```
随后 `:62`：
```python
pooled = -10.0 * np.log10(max(sq / max(tot_n, 1), 1e-12))
```
`tot_n` 是图片数，`sq` 实际是 `Σ_i mse_i × B`（B=batch），所以 `sq/tot_n = B × mean(mse_i)`，pooled PSNR 被压低 `10·log10(B)`；默认 batch=8 时约 **−9.0 dB**。`pilot_c2_k256/train_log.csv` 中 mean≈12.8 dB 而 pooled≈3.4 dB，差值≈9.4 dB，与这个 bug 一致。

**修法**：正式报告一律用 `scripts/eval_c2_go_no_go.py` 的 pooled 实现（按 `ΣSE / Σ像素数`）；若仍保留训练 CSV 的 pooled 列，修 `train_c2_tokenizer.py` 为 `sq += float(mse.sum().item())`（不再乘 batch）再重算，或在日志中删除该列以免误用。**注意：按任务约束本审计不改训练脚本，只报告。**

---

## 2. Should-fix（不改变判据，但影响可复现/解释）

### S1 · PSNR 精确口径补齐
协议 §4 只写 `pred,target∈[0,1]` 和 `10·log10(1/MSE)`，建议补：
- 输入从 uint8/255 转 float32；`pred = clamp(pred,0,1)`；`MSE_i = mean over H×W×C`（逐图）；若 `MSE_i=0` 用 1e-12 截断；
- **mean±std**：std 定义为样本标准差 ddof=1（或 ddof=0，二者必须固定一种；当前 `eval_c2_go_no_go.py` 用 ddof=1，`train_patch_ae_256.py` 用 ddof=0，需要在文档统一）；
- **pooled MSE-PSNR**：`-10·log10( Σ_i Σ_pixels (pred−target)² / (N·H·W·C) )`，不是逐图 PSNR 的均值、也不是逐图 MSE 的均值；
- 评测精度：fp32（不用 bf16 autocast），与训练监控精度分开声明；`eval_c2_go_no_go.py` 默认 fp32。
- 建议在 JSON 里固定字段名（见 S5）。

### S2 · 训练预算延长规则需可执行
`docs/49 §0`：“任一模型训练 12k 步后 val PSNR 仍在单调上升（最后 3 个 eval 点增幅 >0.15 dB），该模型及同表所有对照延长到 20k 步，预算一致。”
需明确：
- “最后 3 个 eval 点”= 10k/11k/12k（eval_every=1000）；
- “增幅 >0.15 dB”是 `PSNR(12k) − PSNR(10k) > 0.15`（总增幅），还是每相邻两点都 >0.15？建议前者，并同时报告每点；
- “延长到 20k”是**从 12k checkpoint 继续**还是**从 0 重跑 20k**？二者不可混用；建议预注册“从 12k 继续，cosine 重新按 12k→20k 调度”，两臂一致；
- 如果只有一个模型触发、但同表模型不触发，仍按“同表所有对照”全部延到 20k（协议已有“同表”但需列出表成员：G2 的 6 个主 runs + 2 个 K 扫描？建议只主 6 个，K 扫描独立）。

### S3 · 训练/评测的随机性与数据顺序
- `train_c2_tokenizer.py` 与 `train_patch_ae_256.py` 的 `np.random.RandomState(seed)` 数据 shuffle 逻辑相似，但 batch 内图像索引与增强都没有；需确认两臂**同 seed、同数据顺序、同 batch size**。
- 协议 §3 写“同 seed 策略”，建议明确“两臂都使用 seed=0 的同一 `RandomState` 排列；若某臂因显存降 batch，必须保持等效 batch=16（梯度累积）并记录”。
- 建议把实际 `batch`/`grad_accum`/`lr` 写进结果表；不要只写协议值。

### S4 · RD 曲线产物与汇总
`docs/49 §6` 要求 `runs/c2_go_no_go/rd_curve.png`，但当前没有生成器。
建议：
- 扩展 `eval_c2_go_no_go.py` 或新增 `scripts/make_rd_curve.py`：输入若干 eval JSON（每个含 `psnr.mean`、`dimension_accounting.content_dims/total_dims`、`val_offset`、`limit`），输出 CSV + PNG；
- 图中 x 轴必须标“内容维”还是“总维”（按 M1 的选择），不能只画一条不说明口径的线；
- 每个点标注 ckpt 文件名/step/seed。

### S5 · JSON schema 与数据指纹
建议在协议附录固定 eval JSON schema（本次 `eval_c2_go_no_go.py` 的 `schema: c2_go_no_go_eval/v1` 可直接采用），至少包含：`ckpt/type/step`、`n_eval/val_offset/indices`、`psnr.mean/std/median/pooled/per_image`、`latency` 全部统计量、`model.dimension_accounting`、`env.gpu/torch/cuda`。
同时记录 `images_256.npy`、`split_v2.json`、`manifest.json` 的 SHA256；`data_check.json` 已有抽样验证，但哈希才能保证后续不换数据。

### S6 · 参考基线口径统一
- `docs/43 §6` 仍写“当前冻结 VAE 只有 23.2 dB（manifest 记录）”，但 23.2 dB 是旧“古风 500 张”数据（`docs/31`）；`docs/49 §1` 正确改为 qwen15k 的 27.72 dB。建议在 docs/49 明确一句“23.2 dB 为 docs/31 旧数据，不再作为本协议参考”，避免读者拿错基线。
- `27.72 dB` 来自 `docs/45` 的“前 8 张均值”；`runs/c2_go_no_go/vae_audit_details.json` 实测 val 前 64 张 mean=27.75、std=3.82。建议正式结果使用同一批 512 张重测 VAE（只作为参考，不参与 G1/G2 判决），并注明样本量差异。
- “参考上限”措辞不准确：VAE 27.72 是参考基线，不是上限；C2 可以超过它。改为“参考基线”。

### S7 · G1 的统计不确定性
VAE 审计的逐图 PSNR std=3.82 dB（64 张），若正式 512 张分布近似，均值标准误约 `3.82/√512≈0.17 dB`；30.0±0.3 的 seed1 复测带只覆盖约 1.8 个标准误。建议：
- 报告 512 张 per-image PSNR 的 bootstrap 95% CI（不改变 G1 点估计门槛，但解释边界）；
- 若 CI 跨 30.0，结果文档必须明确写“在门槛噪声内”，不能只写 PASS/FAIL 绝对值；
- 若后续把 G1 判据改成“CI 下界 ≥30”，属于改判据，必须在结果前完成并重新冻结。

### S8 · 8×8 patch AE 的“同深度”与 token 数
- `PatchAE256` 默认 `enc_blocks=1, dec_blocks=1`；C2 的 `enc_blocks=2, dec_blocks=2`（虽然 C2 的块只加在 16×16 和 64×64 等少数位置）。严格“同量级深度”需要固定每个 stage 的 block 数并写表。
- C2 K=256（256 tokens）vs patch AE 64 tokens：即使总维相同，token 数/解码计算不同。建议在协议 §2.1 表格增加 `tokens` 列，并在 G2 结论里限定“这是等维率失真比较，不是等 token 数/等计算比较”；K=64/128 扫描用于回答 token 数影响，但只作附录。

### S9 · 附录 8px 基线若要做，必须单列
见 M2-C：当前 `PatchAE256` 无法构建 8px/token 版本。如果 Lead 决定实现，必须作为独立模型（例如 `patch_ae_8px_256.py`）并固定 width/param；如果不实现，协议 §2.1 应删除“另加强基线”的承诺或标为“本次不交付”。

### S10 · 4090 型号/TGP/测量环境
见 M4：至少记录 `nvidia-smi -q`（GPU 型号、TGP、clocks.max.sm、driver、CUDA runtime）；不同 4090 SKU 的 FP32/带宽差异可达 10–20%。

---

## 3. 逐项“可执行/需修改”结论清单（最终版）

| 检查项 | 状态 | 结论 |
|---|---|---|
| docs/49 §0 G1 判据（PSNR≥30.0，256 val） | **可执行，待 M5 修正样本选择** | 公式与阈值明确；但需把监控/评测拆分并固定 checkpoint 规则 |
| docs/49 §0 G2 判据（4096 维 RD vs patch AE） | **需修改** | 需 M1（总维口径）+ M2（patch AE 定义/参数）+ M3（判决规则） |
| docs/49 §0 G3 判据（<20ms，4090 级） | **需修改** | 需 M4（代理公式/型号/统计量） |
| §1 数据与预处理 | **可执行** | `images_256.npy` 已校验；建议补哈希（S5） |
| §2 C2 规格（K=256,d=16，splat 64） | **基本可执行** | 实现存在且接口匹配；几何量口径见 M1，参数量见 M2 |
| §2.1 8×8 patch AE 定义 | **需修改** | 术语、width/depth/参数、附录 8px 见 M2 |
| §2.1 参数量 ±25% | **需修改** | 当前默认 4.97M vs 9.55M（+92%），必须固定 width 或参数匹配 |
| §2.2 RD 预算点 1024/2048/4096 | **需修改** | 每个点的 geometry 溢价需按 M1 重算；K 扫描不参与主判据要写死 |
| §3 训练配方（loss/AdamW/steps/bf16） | **大体可执行** | 需补 checkpoint 选择（M5）与 12k→20k 延长定义（S2） |
| §4 PSNR 口径 | **可执行** | 建议按 S1 补精确条款；正式 pooled 必须用 `eval_c2_go_no_go.py`（M7） |
| §4 时延口径 | **需修改** | 同 M4；`eval_c2_go_no_go.py` 已实现 decoder-only/warmup20/50/sync/p95/peak |
| §4 视觉网格 | **可执行** | `eval_c2_go_no_go.py --grid-n 8` 输出 8 对 GT/Recon PNG；建议人工抽查记录 |
| §4 分解（K=64/128/256、利用率、覆盖率） | **可执行（需扩展脚本）** | 当前 eval 脚本未计算 α>0.1 利用率/ splat 覆盖率；需在 C2 eval 中增加（不影响 G1/G2） |
| §5 决策矩阵 | **可执行（条件同上）** | G2 的“更高且不被支配”按 M3 定义后才能填表 |
| §6 产物清单 | **部分可执行** | `eval_c2_go_no_go.py` 已交付；`rd_curve.png` 生成器待补（S4）；`docs/50` 结果文档待正式结果 |
| 结果后改判据风险 | **需修改** | M6：协议/代码 hash、pilot 定位、formal start 时间戳 |

---

## 4. 给 Lead 的最小行动清单（按顺序）

1. **M1**：决定 G2 主口径（建议“总维 K×(d+5)”），重算 1024/2048/4096 三个点的 `d`，把表写进 docs/49。
2. **M2**：把 patch AE 主配置写成“8×8 latent grid / 32px per token / latent_ch=64”，固定 `width`（建议 48，实测 5.43M vs C2 4.97M，+9%），补参数量列；决定 8px 附录是否实现。
3. **M3**：把 G2 写成可执行布尔式（固定点集、0.2 dB 容差、seed1 规则、paired bootstrap）。
4. **M4**：写死 4090 型号/TGP、median<20ms 判据、4060 代理通过/失败分支；禁止无公式的“略超外推”。
5. **M5**：监控 `val[0:256]`，正式评测 `val[256:768]`（用 `--val-offset 256`）；固定 `model_best.pt`（raw）为唯一正式 checkpoint。
6. **M6**：commit + SHA256 docs/49 与模型/训练/评测代码；声明 pilot 非正式；记录 formal start。
7. **M7**：修 `train_c2_tokenizer.py` 的 pooled 计算，或明确训练 CSV 的 pooled 列作废、只用 `eval_c2_go_no_go.py`。
8. （should-fix）S1–S10 可与正式训练并行处理，但 S4（RD 曲线生成器）和 S5（JSON schema）应在结果文档前完成。

---

## 5. 附：本次交付的评测脚本与审计边界

- 评测脚本：`scripts/eval_c2_go_no_go.py`
  - 默认 `--limit 512`、`--val-offset 0`（支持 `--val-offset 256` 避开监控泄漏）；
  - c2 / patchae 统一 `encode → decode` 接口，checkpoint 要求含 `model` 与 `cfg`；
  - PSNR：逐图 mean±std（ddof=1）+ median/min/max + pooled SSE/N；fp32；pred clamp；
  - 时延：decoder-only、batch=1、fp32、TF32 关、warmup20/50、每次 `torch.cuda.synchronize()`，报 mean/median/p95/std/min/max/peak allocated/reserved；
  - 网格：默认 8 对 GT/Recon 左右拼接 PNG；
  - JSON：`schema=c2_go_no_go_eval/v1`，包含 `model.dimension_accounting`（content/geom/total）与完整 latency 原始 50 次数值。
- 审计未做的部分（受 Lead 指示停止 GPU/大数据任务）：未跑正式 checkpoint、未在 512 张上做正式 PSNR/时延、未生成 `rd_curve.png`；M7 的 pooled bug 为静态代码审计发现，不在本次运行中复现。
- 审计不修改：`docs/49`、`pi/models/*`、`scripts/train_*.py`。本文件与评测脚本是本任务唯一写入产物。
