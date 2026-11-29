# M3b 云端执行 Runbook（23:00 起，D1+D2 / A 档）

> 预注册：[docs/80](../docs/80_M3b_同规模DiT对照_预注册_v1.md)。本文件是**执行步骤清单**（给我自己 23:00 用）。目标：5090 上跑 D1(140M)+D2(148M) 标准 DiT，同 M3 配方；采两臂；回传；关机。

## 前置（已完成，21:xx）
- 预注册冻结 v1.0（D1+D2 / A 档 / 不跑 seed1）。
- Bundle 就绪：`runs/m3b/bundle/{train_m3b.sh,sample_eval_m3b.sh,README_M3b.md,code_bundle.zip(286项),m3_server_bootstrap.sh}`。
- 本地 smoke 过：D1=140.04M、D2=147.88M，loss~2.01 无 NaN。
- 盲评/汇总脚本就绪：`scripts/m3b_make_blind_html.py`、`scripts/m3b_aggregate_blind.py`（自检 Δ=0 通过）。
- Cephalon selftest code=20000（auth OK）。
- 本地数据齐全：text_emb.npz 1.80GB、split_v2.json、caps_v2.json、manifest.json、caps16.npz。

## 23:00 步骤

1. **建机**：`python scripts/cephalon_api.py create --type ssh_time --gpu RTX5090 --num 1`
   - 记 mission id；`watch --id <id> --timeout 1800` 直到 `state=supplying`，拿到 urls/username/password。
   - 若长时间队列，耐心 watch；超 30min 未供机则上报。
2. **落连接**：后续所有 pwsh 命令先设 `$env:M3_HOST/M3_PORT/M3_USER/M3_PASS`。
3. **probe**：`python scripts/m3_remote.py probe`（看 torch/diffusers/nvidia-smi/磁盘）。
4. **上传代码**：`m3_remote.py put runs/m3b/bundle/code_bundle.zip /root/pi/code_bundle.zip` → 远端 `cd /root/pi && unzip -oq code_bundle.zip`。
5. **上传小文件**：split_v2.json、caps_v2.json、manifest.json、caps16.npz、m3_server_bootstrap.sh、train_m3b.sh、sample_eval_m3b.sh（用 m3_remote put）。
6. **上传 text_emb.npz（1.80GB，分块）**：`m3_parallel_upload.py runs\real\qwen15k\text_emb.npz /root/pi/runs/real/qwen15k/text_emb.npz 6`（走 env 连接；3.7–5MB/s，~6–8min）。
7. **数据重建**：远端 `cd /root/pi && SKIP_PIP=1 bash scripts/m3_server_bootstrap.sh`（part_aa 镜像直下 + prep_qwen_dataset → runs/real/qwen15k/latents.npy；~1h）。核对 PSNR≈27.7。
   - 若 base 镜像 torch≠2.7/cu128，去掉 SKIP_PIP 重装（冒烟前先 `python -c import torch`）。
8. **smoke + 训练**：`cd /root/pi && setsid nohup bash runs/m3b/bundle/train_m3b.sh > runs/m3b/cloud/train.log 2>&1 &`
   - 轮询 tail log：先 D1 smoke 200 步（无 NaN/OOM）→ D1 60k → D2 60k。
   - 记录 peak mem / it/s / val 曲线。
9. **采样**：`cd /root/pi && bash runs/m3b/bundle/sample_eval_m3b.sh`（两臂 16×4×30 cfg3）。核对 64 图/臂 + metrics。
10. **回传**：两臂 `model_best.pt`(≈596MB)、`model.pt`、loss.csv、val_loss.csv、train.log、samples、blind 拼图 → 拉回 `runs/m3b/cloud/`。
11. **关机**：`python scripts/cephalon_api.py close --id <id>`。记账 current_consume。

## 训练后（本地）
- 生成 DiT 盲评页：`python scripts/m3b_make_blind_html.py --samples runs/m3b/cloud/samples/dit_D1 --out runs/m3b/cloud/blind/dit_D1/blind_review.html --key m3b_blind_ditD1`（D2 同理）。
- 等用户组织评审（评审人数结果出后定）；收 DiT 导出 JSON → `m3b_aggregate_blind.py --pi runs/m3/cloud/blind/human_review_5raters.json --dit 人名=json ...`。
- 写 `docs/81_M3b_结果.md`（ADVANTAGE/NO-ADVANTAGE/INCONCLUSIVE）；更新 docs/75/06/README + evidence_index。

## 风险与对策
- 队列久：耐心等；必要时只跑 D1（预算/时间优先，D2 另议）。
- 24 层 DiT NaN（预期不会）：降 lr 5e-5 重试一次并登记 deviation（两臂 lr 一致）。
- 数据构建慢：part_aa 21.5GB；若下载卡，检查 ModelScope 连通。
- 超过 06:00 边界：小幅超时按全价，预算仍在上限内（≤¥40）。
