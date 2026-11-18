# Step 1 偏离日志（docs/55 v1.0）

- 协议：`docs/55_Step1_patch2_DiT_预注册.md` v1.0（冻结于 2026-11-18）
- 执行档位：**D1**（b32 + `--grad_checkpoint`，true batch 32；本机 4060 结果按协议须 4090 复核）
- 偏离：**无**。D0 在 20 步 preflight 中因 `peak_allocated=10.39GB`（WDDM 换页、0.104 it/s）被 §4.2 判为不可用；D1 按 §4.1 预登记档位执行，属于协议内选择，不属于偏离。
- 预检查记录：
  - D0：`runs/genfloor/dit_p2_s0/_preflight/bench_D0.json`
  - D1：`runs/genfloor/dit_p2_s0/_preflight/bench_D1.json`
  - P1 对齐：`runs/genfloor/dit_p2_s0/preflight/eval_step01_align.json`（mean=1.103572 vs best_val=1.1035718619823456，<1e-6）
  - 磁盘：`runs/genfloor/dit_p2_s0/preflight/disk.txt`（177 GB free）
