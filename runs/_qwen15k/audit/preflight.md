# qwen15k 实验预检审计报告

> 审计员：run-auditor（独立审计，只读）
> 审计时间：2026-11-13 20:08（Asia/Shanghai）
> 范围：qwen15k 数据完整性、`_qwen15k_queue.ps1` 训练配置、`train_v2_fast.py` 的训练/val 逻辑、`runs\_qwen15k` 已出现 run 的状态
> 方式：只读文件 + CPU numpy/tokenizer 校验；**未运行训练、未占用 GPU、未修改 scripts/docs/runs 训练目录**
> 审阅脚本：`scripts\_qwen15k_queue.ps1` SHA256 `70C963B4...64821`；`scripts\train_v2_fast.py` SHA256 `9DA8CCF8...2490`

## 0. 结论摘要

**预检结论：无 fail。数据完整性、8 个消融组合配置、scan 两臂配置、train/val 隔离逻辑均通过；2 项 warn（均为可操作提示，不阻断训练）。建议：允许按当前队列继续跑完 scan 与 2×2×2 消融。**

- 数据：15,000 张 latents、12,000/1,500/1,500 三组索引、15,000 条 caps、text_emb 三数组第一维均为 15,000；跨 split caption 重叠 0，latent 哈希全唯一（15,000/15,000），可推出任何 split 间不存在精确重复图。
- 配置：8 个消融 cell 恰好覆盖 pos×op×geo 全组合（000–111），无缺项/多项/flag 错配；scan 两臂为 pi_v2a+bounded 20k、dit width576 20k；共同超参与设计逐项一致。
- 当前 run：`scan_pi_op_20k` 训练中，配置行正确；截至快照 val 点数 13（step 13k），best val 1.3303 @ 13k 且仍在下降；无 NaN；`model_best.pt` 362.6 MB（正常）；GPU 上只有 1 个训练进程。
- 阻断项：**无**。唯一需要处理的是：现有 `runs\_qwen15k\report` 是 19:52 的**中间快照**，不能作为最终结果引用，全部跑完后必须重跑 `scripts\qwen15k_report.py`。

## 1. 检查表

### 1.1 数据完整性

| # | 检查项 | 期望 | 实测 | 结论 |
|---|---|---|---|---|
| D1 | `latents.npy` 总数/形状/类型 | 15,000 × (4,32,32) float16 | `(15000, 4, 32, 32)` float16，122,880,128 bytes；抽样有限值；通道均值/标准差与 manifest 最大绝对差 < 1e-6 | **pass** |
| D2 | train/val/test 数量 | 12,000 / 1,500 / 1,500 | 12,000 / 1,500 / 1,500；各自内部无重复 | **pass** |
| D3 | 索引范围与互斥 | 三组均在 [0,15000) 且两两不重叠、并集覆盖全部 15,000 | 两两交集均 0；越界 0；并集 15,000 个索引每个恰好出现 1 次 | **pass** |
| D4 | `caps_v2.json` 长度/内容 | 15,000 条非空英文 caption | 15,000 条，空串 0；词数 mean 11.31 / median 11 / min 3 / max 28 | **pass** |
| D5 | caption 重复/跨 split | 同 caption 组不跨 split；跨 split 重叠 0/0/0 | 15,000 条中唯一 14,891、重复组 88（多余 109 条）；跨 split 重叠 train-val/train-test/val-test = 0/0/0；跨 split 的 caption 组 0 | **pass** |
| D6 | `text_emb.npz` 形状 | emb (15000,77,768)、pooled (15000,768)、mask (15000,77)，第一维均 15,000 | 完全符合；emb/pooled float16、mask bool；null_emb (1,77,768)、null_pooled (1,768)、null_mask (1,77) | **pass** |
| D7 | text_emb 三数组行对齐 | 与 caps_v2 的 15,000 行一一对应 | 用构建时同一代 tokenizer（ComfyUI transformers 4.38.2）复算：`mask` 与 15,000 条 caps tokenization **全部一致（15000/15000）**；`pooled` 与 `emb` 按 mask 的逐行均值在 407 个抽样行上最大绝对差 0.00193（float16 量化级别）；`null_mask` 与空串 tokenization 一致 | **pass**（见 W2 版本注记） |
| D8 | `dedup_report` 跨 split 哈希重叠 | 0 / 0 / 0 | 报告值 0/0/0；独立重算全部 15,000 个 latent MD5 得到 15,000 个唯一哈希（无任何精确重复，因而跨 split 原始图哈希重叠必然为 0） | **pass** |
| D9 | `dedup_report` caption 重叠 | 0 / 0 / 0 | 报告值 0/0/0；独立按 caps_v2 + split_v2 重算同为 0/0/0 | **pass** |
| D10 | manifest 路径/数据行序 | 15,000 个路径存在；与 caps_full 顺序一致 | 15,000 个路径全部存在（合计 17.23 GB）；manifest basenames 顺序与 `caps_full.json` 的 image 顺序完全一致；无缺文件 | **pass** |
| D11 | `eval_caps_v2.json` | 32 条 val caption | 32 条；与 `val_caps[::step][:32]` 完全一致，且全部属于 val caption 集合 | **pass** |

### 1.2 训练配置

| # | 检查项 | 期望 | 实测 | 结论 |
|---|---|---|---|---|
| C1 | 共同超参 | batch 32、lr 1e-4、depth 12、heads 8、width 560、text_dropout 0.1、val_every 1000、val_batch 32、EMA 0.999/every10、seed 0、text_npz/split_json 路径正确 | queue `$common` 逐项匹配，无差异；`scan_pi_op_20k` checkpoint 的 `args` 也逐项复核一致 | **pass** |
| C2 | scan π 臂 | pi_v2a + bounded op，20,000 步 cosine，seed 0 | `scan_pi_op_20k`: `--arm pi_v2a --v2_op_mode bounded --steps 20000 --seed 0`；控制台实测 `v2_pos=none v2_op_mode=bounded v2_geo_cap=False`，params 90.40M | **pass** |
| C3 | scan DiT 臂 | dit width 576，20,000 步 cosine，seed 0 | `scan_dit_ref_20k`: `--arm dit --steps 20000`，extra 中 `--width 576`（在 common 的 560 之后，argparse 后者覆盖）；尚未启动（见 R6） | **pass**（静态） |
| C4 | 8 个消融组合 | p0/p1 × o0/o1 × g0/g1 全组合，每 cell 10,000 步、pi_v2a、seed 0 | 8 个 run 目录定义齐全，组合 `{000,001,010,011,100,101,110,111}` 无缺无多；p1 均带 `--v2_pos fourier`、o1 均带 `--v2_op_mode bounded`、g1 均带 `--v2_geo_cap`，flag 与名字完全对应，无错配 | **pass** |
| C5 | 训练只使用 train_idx | 采样索引仅来自 train（12,000），不得触达 val/test | `train_v2_fast.py` 第 218–225 行：`Tok = Tok_full[train_idx]`，循环 `torch.randint(0, N, ...)`（N=12,000）；`concept_tgt` 也按 N=12,000 生成 | **pass** |
| C6 | val 文本按 val_idx 取 | `get_text_val` 必须使用 val_idx 行 | 第 249–251 行：`make_text_source(..., sel=val_idx)`；`eval_val_raw` 按 val 本地序号逐 batch 取文本；`Tok_val = Tok_full[val_idx]` | **pass** |
| C7 | text_dropout 仅训练 | 不得影响 val | 仅训练循环第 404–408 行执行整 batch null 替换；`eval_val_raw` 没有 dropout 逻辑，且 `model.eval()` | **pass** |
| C8 | save_best/EMA 协议 | best 基于 EMA 权重，保存 best_val/best_step | 第 365–376 行：先 `ema.store`→`ema.copy_to`→算 val→保存 `model_best.pt`（payload 含 EMA 权重 + best_val/best_step）→`ema.restore`；当前 best 文件实测 best_val/best_step 与 val CSV 一致 | **pass** |
| C9 | 预算截断风险 | max_hours 不应提前截断；若发生必须标记 | queue scan maxh=4h、ablation maxh=2.5h；当前实测 ~7.5 it/s，20k 预计 ~0.74h、10k 预计 ~0.37h，余量充足；脚本在 `RESULT: STOPPED_OVER_TIME` 时会显式输出 | **pass**（运行时仍需逐 run 核对 RESULT） |

> 配置备注：`g0=geo off` 在本项目语境指 **geo cap 关闭**（`v2_geo_cap=False`，几何偏置本身仍默认 `v2_use_geo=True`），与 docs/44 的 B3「geo cap 消融」一致；不是关闭整个几何偏置。若后续报告把 g0 写成“无几何”会造成口径错误。

### 1.3 现有 run 状态（快照 2026-11-13 20:08）

| # | 检查项 | 期望 | 实测 | 结论 |
|---|---|---|---|---|
| R1 | `scan_pi_op_20k` 配置行 | pi_v2a / bounded / none / geo off / w560 / L12 | `[split] train=12000 val=1500 (from 15000)`；`arm=pi_v2a params=90.40M w560 L12 text=npz(dim768,len77) ... v2_pos=none v2_op_mode=bounded v2_geo_cap=False` | **pass** |
| R2 | `scan_pi_op_20k` val 曲线 | 每 1k 一个点，且随训练下降 | `val_loss.csv` 13 个数据点（1k…13k）；1.9633→…→1.3303，单调下降；无 NaN/inf | **pass** |
| R3 | `scan_pi_op_20k` best | best_val/best_step 与 CSV 一致 | CSV best = 1.330306 @ 13,000；`model_best.pt` 内 `best_val=1.3303056, best_step=13000`，一致 | **pass** |
| R4 | `model_best.pt` 大小 | 约 300–400 MB | 362,600,419 bytes（345.8 MiB），含 EMA 权重 + cfg + manifest，大小正常 | **pass** |
| R5 | NaN/塌陷 | 无 NaN；train loss 不异常抬升 | val 全有限；console 窗口 train loss 1.96→~1.00 平滑下降；当前无塌陷迹象（注意 `loss.csv` 尚未写出，最终按末 200 点复核） | **pass**（中间快照） |
| R6 | GPU 进程 | 只能有 1 个训练进程 | `nvidia-smi`：唯一 compute 进程 PID 9260（Type C，CUDA 11.x python），GPU util 94%、显存 5.2/8.2 GB；PID 45560 为 `.venv` 启动器父进程，不是第二个训练；其余均为 C+G 图形进程 | **pass** |
| R7 | `scan_dit_ref_20k` | 队列第二臂，等待 pi 完成后启动 | 目录尚不存在；`_qwen15k_queue.ps1 -Stage scan` 进程存活（PowerShell PID 17808，队列串行），属于预期“尚未开始” | **pass**（预期 pending） |
| R8 | 8 个 ablation | Stage=ablation 时启动 | `runs\_qwen15k` 下暂无 `abl_*` 目录，属于预期未开始 | **pass**（预期 pending） |
| R9 | 现有 `report` 快照 | 最终报告必须基于全部 run | `report/summary.json` 生成时间 19:52:52；其中 `scan_pi_op_20k` 仅 6 个 val 点、best 1.6674@6000，已明显落后于实际 13 点/1.3303@13000；`summary.md` 也标 pending | **warn W1** |

## 2. 发现的问题（按严重度）

### fail（阻断）
- 无。

### warn
- **W1｜现有 `runs\_qwen15k\report` 是训练中途快照，不能作为最终结果。** 生成时间 19:52:52，`summary.json` 里 `scan_pi_op_20k.status=pending`、`n_val_points=6`、best 1.6674@6000；截至本报告快照实际已 13 个 val 点、best 1.3303@13000。**处置：全部 run 完成后必须重跑 `scripts\qwen15k_report.py`，最终审计以重跑后的 report 为准。**
- **W2｜tokenizer 版本敏感（低风险，不影响当前训练）。** 用本机 `.venv` 的 transformers 4.57.6 对 15,000 条 caps 复算 attention mask，有 6/15,000 行与 npz 不一致（集中在含罕见 Unicode 标点的 caption）；用构建数据时的 ComfyUI transformers 4.38.2 复算则 **15,000/15,000 完全一致**。结论：npz 的 text_emb 行序没有错位，只是版本差异；只要训练继续使用预计算 npz（queue 正是如此）就不受影响。若未来从 caps 重新编码文本，必须固定使用构建时的 tokenizer/transformers 版本。

### info / 运营注意
- **内存：** 当前训练进程 WorkingSet ≈ 4.6 GB（`text_emb.npz` 在 train/val 两个 `make_text_source` 调用中各加载一次大数组）。在 16 GB 机器上仍安全，但**不要在训练期间并发运行加载 CLIP 模型或其他大内存审计脚本**；本轮审计的 tokenizer-only 校验已避开该风险。
- **随机性：** 各 cell 都用 `--seed 0`，但 p0/p1 的模型参数量不同，`set_seed(0)` 后模型初始化消耗的 RNG 次数不同，严格来说不同 cell 的训练 batch 顺序不是逐样本配对的。这与 docs/44 的既有协议一致，不构成 fail；做“配对比较”时需注意这一噪声来源。
- **磁盘：** `ckpt_every=5000` 生成约 1.45 GB/个的 `ckpt.pt`；D 盘当前剩余 162.8 GB，10 个 run 全跑完约增加 15 GB，空间充足。

## 3. 是否允许继续跑完消融

**允许（建议继续跑完 scan + 8 cell 消融）。** 预检未发现 fail，没有数据泄漏、配置错配或当前 run 异常：

1. 保持当前单 GPU 训练进程（PID 9260）与队列顺序：先完成 `scan_pi_op_20k`，再 `scan_dit_ref_20k`，最后集中跑 `abl_p*_o*_g*`。
2. 每个 run 完成后核对：`loss.csv` 行数 = 设计 steps（当前为每步一行）；`val_loss.csv` 点数 = steps/1000；`model.pt` 存在且 >300 MB；console 末行 `RESULT: OK`（若 `STOPPED_OVER_TIME` 或步数不足，标记为异常并重跑）。
3. 最终报告前**必须重跑 `qwen15k_report.py`**，不要使用 W1 指出的 19:52 快照；最终审计将独立重算 best_val/best_step、loss.csv 长度、末 200 train loss，并核对 summary/report 数字。
4. 若发现 `best_step == steps`（10k/10k 或 20k/20k），按报告脚本约定标 ⚠️（预算截断，不是收敛最优点），这不等于训练失败，但结论中必须写明。

## 4. 审计证据与复现命令

审计脚本与输出（均在 `D:\Pi\runs\_qwen15k\audit\`）：

- `data_integrity_check.py` → `data_integrity_check.out.txt`：split/caps/latents/text_emb/dedup 全量校验
- `config_check.py` → `config_check.out.txt`：queue 共同超参、scan 两臂、8 消融组合的静态解析与比对
- `text_mask_comfyui_check.txt`：用 ComfyUI transformers 4.38.2 tokenizer 对 15,000 条 caps 与 npz mask 的逐行一致性校验（15000/15000）

```powershell
# 只读复现
& D:\Pi\.venv\Scripts\python.exe -u D:\Pi\runs\_qwen15k\audit\data_integrity_check.py
& D:\Pi\.venv\Scripts\python.exe -u D:\Pi\runs\_qwen15k\audit\config_check.py
& D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\python\python.exe -c "..."  # 见 text_mask_comfyui_check.txt
```

> 本报告只描述截至 20:08 的快照；`scan_pi_op_20k` 的 best val/step 会随训练继续更新。最终审计以全部 run 完成后的独立重算值为准。
