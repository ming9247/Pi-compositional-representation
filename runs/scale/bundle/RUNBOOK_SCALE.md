# Scale-1 云端执行 Runbook（单卡 4090 串行 π→DiT / 80k）

> 预注册 [docs/82](../../../docs/82_放大训练_Scale1_预注册_v1.md) v1.0。目标：单卡 4090 串行跑 π_v2a 327M 与 DiT 314M，各 80k，qwen30k，沿途快照+KID+采样，回传，关机。

## 前置（本机，免费）
- 预注册冻结 v1.0（2026-11-27，单卡串行）。
- Bundle：`runs/scale/bundle/{train_scale.sh,sample_eval_scale.sh,bootstrap_scale.sh,README_SCALE.md,UPLOAD_LIST.txt}` + `code_bundle.zip`。
- 本地参数核对：π 327.10M / DiT 314.46M（`scripts/_scale_param_scan.py`）。
- 本地 smoke：小步验证配置（见 RUNBOOK 末）。
- Cephalon selftest code=20000。

## 上云步骤
1. 建机：`python scripts/cephalon_api.py create --type ssh_time --gpu RTX4090 --num 1` → `watch --id <id> --timeout 2400` 到 `state=supplying`，拿 urls/username/password。
2. 落连接：设 `$env:M3_HOST/$env:M3_PORT/$env:M3_USER/$env:M3_PASS`；`python scripts/m3_remote.py probe`。
3. 上传：`m3_remote put runs\scale\bundle\code_bundle.zip /root/pi/code_bundle.zip` → 远端解压；再 put 三个脚本 + caps16.npz。
4. 数据：远端 `cd /root/pi && SKIP_PIP=1 bash scripts/bootstrap_scale.sh`（part_aa+part_ab 镜像直下 + prep ×2 + merge；~1.5h）。核对 manifest n=30000、split 24000/3000/3000、PSNR≈27.7。
5. 训练：`cd /root/pi && setsid nohup bash runs/scale/bundle/train_scale.sh > runs/scale/cloud/train.log 2>&1 &`
   - 轮询 tail：π smoke 200（无 NaN/OOM）→ π 80k → DiT smoke → DiT 80k；记 peak mem / it/s / val。
6. 采样：`bash runs/scale/bundle/sample_eval_scale.sh`（两臂 16×4×30 cfg3）。
7. 回传：两臂 model_best.pt / snap_{20,40,60,80}k.pt / loss.csv / val_loss.csv / train.log / samples / blind → `runs/scale/cloud/`。
8. 关机：`python scripts/cephalon_api.py close --id <id>`；记账 current_consume。

## 风险与对策
- 327M b32 可能 OOM：已开 `--grad_checkpoint`；仍 OOM → `BATCH=16`（登记 deviation，两臂一致）。
- 单 mission 有时长上限：ckpt 每 20k 存一次；被切则新 mission 用 `RESUME_PI=/root/pi/runs/scale/cloud/pi_327m_s0/ckpt.pt` 续训（DiT 同理）。
- 超 ¥50：STOP，按已完成快照出曲线。
- 数据下载卡：检查 ModelScope 连通；A/B 分目录，勿共用 images。

## 本地 smoke（免费，上云前）
```
python scripts/train_v2_fast.py --arm pi_v2a --synthetic --patch 2 --width 768 --depth 24 --heads 12 \
  --v2_op_mode bounded --v2_geo_cap --v2_pos none --steps 3 --batch 2 --val_every 0 --log_every 1 \
  --grad_checkpoint --out runs/scale/_smoke_local_pi
# dit 同理 --arm dit（去掉 v2_*）
```
