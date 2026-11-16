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

### 5.1 当前阻塞原因（2026-11-16 10:20 实测）

| 事实 | 证据 |
|---|---|
| 实例不是被手动关闭，而是**套餐时长到期** | `GET /user/missions/2121906736830234624` → `close_way: "expired"`、`expired_at: 2026-11-16T01:07:47`、`closed_at: 01:09:27`（该 `wt_time_plan` 的可用窗口为 7 小时，18:07:47 起算） |
| 容器已销毁，旧 WebSSH 入口失效 | `http://wp08.unicorn.org.cn:32542/` → **502 Bad Gateway**（端口仍在，后端已下线） |
| **磁盘仍保留** | 同一响应的 `free_at: 2026-11-19T01:09:27`；控制台卡片显示「2 天 14 小时后释放」 |
| 无法无 GPU 重开 | `PUT /user/missions/operate {mission_id, operate_type:4}`（MACHINE_WITHOUT_GPU）→ `code 30011 当前应用状态不允许此操作` |
| 普通重启也不可用 | `PUT /user/missions/operate {mission_id, operate_type:2}`（MACHINE）→ `code 50000 mission_kind not found`（计划类 mission 不支持该操作） |
| 显卡已被他人占用 | 用户 10:02 的新开机尝试（mission `2122148298784243712`，`wt_time_plan`）3 秒即 `done`，即分不到 GPU |

**结论：在有一台空闲 RTX 4090 之前无法回传**；且即便重开，也需确认平台会把保留磁盘重新挂到该实例上。

### 5.2 恢复步骤（有空闲 4090 后执行）

**重试机制已自动化**：`scripts/f1_try_reboot.py` 会调用控制台自己的重启接口并跟踪异步任务：

```bash
python3 scripts/f1_try_reboot.py --watch 2      # 尝试 + 跟踪；退出码 2=GPU 被占用(未计费) / 0=已启动
python3 scripts/f1_try_reboot.py --status-only   # 只查状态，零费用
```

实际使用的请求体（抓自控制台前端，缺 `mission_type`/`billing_type` 会报 `mission_kind not found`）：

```json
PUT /cephalon/user-center/v1/user/missions/operate
{"mission_id":"2121906736830234624","operate_type":2,"mission_type":"wt_time_plan",
 "billing_type":"time_plan_hour","buy_duration":1,"auto_renewal":false,
 "white_device_ids":[],"black_device_ids":[],"extra_service_list":[]}
```

- GPU 空闲时：该请求返回 `code 20000`（`after_task_status: doing`），随后异步任务拿到 GPU 并起机；**计费从此刻开始**（2060 脑力值/小时 ≈ ¥2.06）。
- GPU 被占用时：异步任务 `state: failed`、`device_id: null`，**不计费**，可放心高频重试（2026-11-16 10:21 / 10:29 两次实测均如此）。

**⚠️ 关键未知项：重启起来的是不是带旧磁盘的同一台机器。** 「重新开机」会新建一个 restart 任务（`old_mission_id` 指向原实例、`mission_batch_id=0`），平台可能把它当成**全新实例**（初始化过的空盘）。因此**开机后第一件事**是：

```bash
ls ~/pi/runs/f1_setgen      # 存在 = 旧磁盘挂回来了（产物可取）；不存在 = 空机，旧数据不可得
```

若为空机 → **立即停机**（别烧钱），并按 docs/52 §5.5.1 记录"云端原始产物永久丢失"。

回传步骤（确认旧磁盘在之后）：

1. 实例内执行 `bash scripts/f1_pack_artifacts.sh`（结论级 ~60 MB）或 `--with-ckpt`（含 4 个 `model_best.pt`，~1.3 GB）。
2. 传输二选一：
   - **Wetty 文件协议**（已验证可用）：实例内 `bash scripts/emit.sh /tmp/f1fetch/f1_results.tgz`，浏览器侧拦截 `URL.createObjectURL` 拿 blob，再 POST 到本机 `scripts/_local_file_server.py`（`PUT /upload/<name>?dir=<sub>`）。
   - **临时 HTTP**：实例内 `bash scripts/f1_serve_artifacts.sh 18080 /tmp/f1fetch`，本机用 `wget http://<host>:18080/f1_results.tgz`（需端口可达）。
3. 拉回后用**云端原文件覆盖本机转录版**（`runs/f1_setgen/{verdict,c1_curve,c2_r}.json`），并在 `docs/52 §5` 补记 md5 与回传时间。

> 提醒：`model_best.pt` 只存在于该实例。**若在 2026-11-19 01:09 前无法重开，四个 C1 checkpoint 将永久丢失**；C1/C2 的数值结论仍由本仓库的 JSON 与 docs/52 §5 固定，但不可复现、不可重跑 C2。
