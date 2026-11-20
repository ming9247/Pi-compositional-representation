# Step 1 `dit_p2_s0` 训练观察（非正式，进程内记录）

- 配置：patch=2（256 token×16）/ w768 / d16 / heads8 / 50k / b32 / text_mask on / 逐样本 text dropout 0.1 / gradient checkpointing（D1）。
- 训练日志：`train.log`、`val_loss.csv`；冻结 manifest：`freeze_manifest.json`。
- 2026-11-19 训练日志 gap 为 step 21000（elapsed 25930s，本地 07:20:24）→ step 22000（elapsed 35727s，本地 10:03:41）；其中 OS 睡眠为 07:39:08–10:01:00（2h21m52s≈2.36h），训练约 10:03 恢复；`powercfg` 记录见 10:10 系统事件。原“03:44–10:02（6.3h）”为记录错误（2026-11-21 更正）。

## 观察时间线（采样均为 CPU 非正式，仅用于过程判断）

| 时间/检查点 | val_loss | 观察 |
|---|---:|---|
| 8k | 1.5145 | 单图 20/40 步仍为抽象色块；CPU 8caps×4seed×40steps R=0.0549（same 1.1427 / cross 0.0628） |
| 10k | 1.4169 | 仍抽象色块 |
| 22k | 1.0394 | 出现人形/场景轮廓；CPU 8caps×4seed×20steps R=0.3183（same 0.9527 / cross 0.3033） |
| 27k | 0.9527 | CPU 8caps×4seed×20steps R=0.4147（same 1.0850 / cross 0.4499）；部分 caption 已能看出森林场景 |
| 32k | 0.9244 | 单图 40 步：caption0 出人形；`Mushrooms in a forest` 明显是林间场景；`Minnie and Donald Duck` 仍偏抽象 |
| 34k | **0.92229（best）** | val 最低点 |
| 38k | 0.92687 | val 开始回升（过拟合迹象） |

> 以上 CPU 采样与 R 不是正式口径（正式口径为 GPU、32 caption×4 seed×40 步、CFG1.0），最终以 `eval_cfg/s0_cfg_r.json` 与 `step1_verdict.json` 为准。
