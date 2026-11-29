# Scale-1 云端 Bundle（docs/82 v1.0：单卡 4090 串行 π→DiT / 80k）

> 用途：上传到 Cephalon RTX4090 单卡，构建 qwen30k、smoke、串行训练 π_v2a 327M → DiT 314M，各 80k 步；沿途快照 + 采样。

## 1. 两臂（同数据 / 同步数 / 同采样，唯一变量=骨干）
| 臂 | 骨干 | 参数 | 数据 | 步数/batch |
|---|---|---:|---|---|
| **π（主，先跑）** | pi_v2a **w768 d24 h12** + bounded/geo_cap | **327.10M** | qwen30k 24k train | 80k / b32 |
| **DiT（对照，后跑）** | dit **w768 d24 h12** | **314.46M** | 同 | 80k / b32 |

- 精度 bf16；显存顾虑统一开 `--grad_checkpoint`；若仍 OOM 降 `BATCH=16`（登记 deviation）。
- 采样：`model_best.pt`（EMA），16cap×4seed×30步 cfg3.0。

## 2. 数据（服务器端构建 qwen30k）
- `scripts/bootstrap_scale.sh`：下载 part_aa(21.5G)+part_ab(21.5G) → 各建 15k → 合并 30k（prompt-disjoint 24k/3k/3k，seed0）。
- 注意：A/B 用**各自独立 images 目录**（images_partA / images_partB），避免 `extract_report.json` 串用导致 B 复读 A。
- 核对：`runs/real/qwen30k/manifest.json`（n=30000）、`dedup_report.json`（split 24000/3000/3000，cross-split 重叠=0）、`latents.npy`(30000,4,32,32)、`text_emb.npz`。

## 3. 训练/采样脚本
- `train_scale.sh`：smoke 200 → π 80k → smoke 200 → DiT 80k（`--ckpt_every 20000`，快照守护存 `snap_{step}.pt`）。
- `sample_eval_scale.sh`：两臂 model_best 采样 + metrics + 盲评拼图。
- `scripts/scale_snapshot_daemon.py`：把 ckpt.pt 按 step 另存 snap_{step}.pt。

## 4. 云端流程（docs/33）
```
create RTX4090(ssh_time) -> watch 拿 SSH -> probe
-> 上传 code_bundle.zip + 小文件 -> unzip 到 /root/pi
-> SKIP_PIP=1 bash scripts/bootstrap_scale.sh   (建 qwen30k, ~1.5h)
-> setsid nohup bash runs/scale/bundle/train_scale.sh > runs/scale/cloud/train.log 2>&1 &
-> tail 日志；两臂完成后 bash sample_eval_scale.sh
-> 回传 ckpt/snap/samples/logs -> close
```

## 5. 预算/时间（4090 ¥1.90/h，上限 ≤¥50）
- 数据构建 ~1.5h + π 80k ~10h + DiT 80k ~9.5h + 采样 ~1h ≈ 22 GPU·h ≈ **¥42**。
- 超 ¥50 STOP。若单 mission 有时长上限，用 `RESUME_PI=/…/ckpt.pt` 在新 mission 断点续训（ckpt 每 20k 存一次）。
- `supplying` 起计费，跑完立刻 `close`。

## 6. 稳定性
- π 24 层必须 `--v2_op_mode bounded --v2_geo_cap`（legacy 在 lr1e-4 会 NaN，M3 已证）。
- DiT 标准 adaLN-Zero，lr1e-4 稳定；`--v2_*` 对 dit 无影响。
- 全程 bf16；NaN 则降 lr 5e-5 重试一次并登记 deviation（两臂 lr 需一致才可比）。
