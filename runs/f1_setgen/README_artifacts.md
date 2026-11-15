# F1 Phase C 产物清单与归档状态

> 生成时间：2026-11-15（Phase C 执行当夜）　｜　对应文档：[docs/51](../docs/51_NO-GO分支_F1_VAE特征集合生成器_预注册.md)（预注册 v1.1）、[docs/52](../docs/52_NO-GO分支_本地准备结果.md)（正式结果）

## 1. 结论

| 项 | 结果 |
|---|---|
| C1 · val 轴 | **PASS**（mean Δ = −0.003786；max Δ = −0.002773；四臂无坍塌） |
| C2 · 质量地板 | **FAIL**（R_S = 0.1283、R_G = 0.1586，均 < 0.30） |
| G 阶段 | **NOT_RUN**（按 docs/51 §0.3 停止规则） |
| **归档** | **`F1-NO-GO(generation)`** |

> 代码冻结提交：Phase C 实际执行时仓库 HEAD 为 **`5f81173`**（“F1 Phase C: freeze code, protocol and local prep for 4090 run”，含 docs/51 v1.1、docs/52、全部训练/评测脚本）；结果与文档提交为 `bc6fc40`（结果）与 `dff4a32`（正式 freeze manifest + 转录归档）。`runs/f1_setgen/freeze_manifest.json` 的 `git.commit` 记录的是**清单生成时**的 HEAD（`bc6fc40`），与执行时的代码冻结提交 `5f81173` 不同，特此说明。

## 2. 本机已有产物（已随 git 提交）

| 文件 | 内容 | 来源 |
|---|---|---|
| `runs/f1_setgen/freeze_manifest.json` | Phase C 冻结清单（`phase_c_ready=true`，git commit `bc6fc40`，必需文件 0 缺失，含实例/SKU/起止时间） | 本机生成 |
| `runs/f1_setgen/c1_curve.json` | C1 逐臂 val-flow-loss / CI / 坍塌守卫 / 扩展规则触发判定 | **转录自云端 stdout**（见 §4 说明） |
| `runs/f1_setgen/c2_r.json` | C2 两臂 R、同/跨 caption RMS 中位 | **转录自云端 stdout** |
| `runs/f1_setgen/verdict.json` | 唯一归档判定 | **转录自云端 stdout**（与云端 `scripts/f1_verdict.py` 打印一致） |

## 3. 仍在云端实例上的产物（尚未回传本机）

云端路径 `~/pi/runs/f1_setgen/`（实例 `wp08.unicorn.org.cn:32542` 的 WebSSH 账户 `ADQmV4`）：

| 云端文件 | 大小 | 说明 |
|---|---:|---|
| `verdict.json` / `c1_curve.json` / `c2_r.json` | <10 KB | 本机同名文件为转录版，云端版为脚本原始输出 |
| `c1/eval_dit_s0.json` … `eval_setgen_s1.json` | 4 个 | C1 逐图 loss + bootstrap CI 原始输出 |
| `c1/{dit,setgen}_s{0,1}/val_loss.csv` | 4 个 | 每 1000 步的 val loss 曲线（扩展规则判定的原始依据） |
| `c1/{dit,setgen}_s{0,1}/model_best.pt` | 4 × ~324 MB | **EMA best 权重（唯一副本，回传需 ~1.3 GB）** |
| `c1/queue.log` | — | 训练队列日志（含逐步时间戳） |
| `c2_r.json` | — | C2 指标（latents.npy 级别统计） |
| `c2/blind/blind_sheet.png` | 7.8 MB | 128 图盲看 sheet（未做人工评分） |
| `c2/blind/blind_key.csv` / `blind_scores.csv` / `blind_manifest.json` | <1 MB | 盲看 key 与评分模板 |
| `c2/gen/{setgen,dit}/*.png`（各 128 张）+ `latents.npy` + `meta.json` | 各 ~20 MB | C2 原始生成图与潜变量 |
| `logs/c2_sample.log` | — | C2 采样日志 |
| `cfgs/cfg{1.0,1.5,2.5}/` | 部分 | CFG 候选采样（**未完成**：C2 FAIL 后按停止规则中止，仅为过程副产物，不构成 CFG 选择结果） |

> **重要**：`model_best.pt` 只存在于该实例。若实例被销毁，四个 C1 checkpoint 将不可恢复；C1/C2 的数值结论仍由上表 JSON 固定，但无法复现或重跑 C2。

## 4. 转录说明（诚实边界）

本机的 `c1_curve.json` / `c2_r.json` / `verdict.json` 是在云端 WebSSH 会话中，由以下脚本**实际执行**并打印出的结果，于会话内逐位转录回本机：

- `scripts/f1_verdict.py`（云端：`python3 scripts/f1_verdict.py --c1-dir runs/f1_setgen/c1 --c2-r runs/f1_setgen/c2_r.json ...`）→ 打印 `verdict: F1-NO-GO(generation)`；
- `scripts/_b0_quality_floor.py`（云端：对 `c2/gen/{setgen,dit}` 计算 R）→ 打印两臂 R 与分位数；
- `scripts/c1_curve.py`（云端：解析 4 份 `eval_*.json` + `val_loss.csv`）→ 打印 Δ、坍塌、扩展规则判定。

因此这些数字是**实测值**，不是推算值；但它们是**转录**而非原始文件字节。原始文件（逐图 loss、val 曲线、权重、图像）待回传后应以云端版覆盖本机转录版。转录版的 `provenance` 字段已标注这一点。

## 5. 回传方式（待实例可访问时执行）

云端已打包 `f1_results.tgz`（50 MB，含 §3 中除 `model_best.pt` 与 `cfgs/` 外的全部）与 `f1_small.tgz`（仅 JSON/CSV/log）。回传需一个**新的 WebSSH 链接**（旧链接 token 已过期，服务端 socket 已关闭）。
