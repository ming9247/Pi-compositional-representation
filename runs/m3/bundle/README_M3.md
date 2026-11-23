# M3 云端放大 · 数据/训练 Bundle 说明

> 配套预注册：[docs/78](../../docs/78_M3_云端放大_预注册_v1.md)。本目录为**上传/运行准备**，实际大数据仍在 `runs/real/qwen15k/`（见下）。
> 更新：2026-11-23　｜　校验：`runs/m3/data_prep_report.json`（aligned_ok=true）　｜　哈希：`runs/m3/bundle/checksums.sha256`

## 1. 数据文件（qwen15k，已本地验证）

| 逻辑名 | 本地路径 | 大小 | 说明 |
|---|---|---|---|
| latents | `runs/real/qwen15k/latents.npy` | 117 MB | (15000,4,32,32) fp16，`raw×sf`，sf=0.18215 |
| text_emb | `runs/real/qwen15k/text_emb.npz` | 1.72 GB | emb(15000,77,768)/pooled/mask/null_emb/null_mask |
| split | `runs/real/qwen15k/split_v2.json` | 92 KB | train/val/test=12000/1500/1500，prompt-disjoint |
| caps | `runs/real/qwen15k/caps_v2.json` | 1.0 MB | 15000 英文短 caption（对齐行序） |
| manifest | `runs/real/qwen15k/manifest.json` | 968 KB | 均值方差/VAE/scaling_factor |
| 采样 prompt 集 | `runs/m2/qb/caps16.npz` | 小 | 16 真实 caption 的 emb/mask/null（离线采样用） |

**行序一致**：latents[i] ↔ text_emb.emb[i] ↔ caps[i]；split 只存索引 0–14999。
**解码口径**：`lat / sf`；train 内部 `(L-cmean)/cstd` 标准化、采样 `*cstd+cmean`——**不要手工二次去标准化**。

## 2. 上传到云端

大数据用分块/rsync 上传（不要进 git）。建议云端目录 `/root/pi/`：

```
/root/pi/runs/real/qwen15k/{latents.npy,text_emb.npz,split_v2.json,caps_v2.json,manifest.json}
/root/pi/runs/m2/qb/caps16.npz
/root/pi/{pi/,scripts/,configs/}         # 代码（见 code_bundle.zip 或 pack 脚本）
```

上传后先校验：`sha256sum` 对比 `checksums.sha256`。

## 3. 环境

- 5090（sm_120）**必须** `torch==2.8.0+cu128`；4090 用 cu121/cu128 均可。
- 仅训练：`train_v2_fast.py` 依赖 torch/numpy（不需要 diffusers）。
- **采样/解码**需要 `diffusers` + VAE 权重（`vae-ft-mse-840000-ema-pruned.safetensors`）——云端采样机装 `diffusers` 并放权重，或用带 VAE 的镜像。

## 4. 训练（Arm-A：π_v2a L 148M，qwen15k 12k）

```bash
cd /root/pi
# 冒烟（200 步，防 OOM/NaN/配置错）
python scripts/train_v2_fast.py --arm pi_v2a --patch 2 \
  --data runs/real/qwen15k/latents.npy --text_npz runs/real/qwen15k/text_emb.npz \
  --split_json runs/real/qwen15k/split_v2.json \
  --width 512 --depth 24 --heads 8 --pred v --text_mask --text_dropout 0.1 \
  --v2_op_mode legacy --v2_pos none \
  --steps 200 --batch 32 --val_every 0 --log_every 50 --out runs/m3/cloud/_smoke

# 正式 60k（5090: b64；4090: b32 --grad_accum 2 或 b32）
python scripts/train_v2_fast.py --arm pi_v2a --patch 2 \
  --data runs/real/qwen15k/latents.npy --text_npz runs/real/qwen15k/text_emb.npz \
  --split_json runs/real/qwen15k/split_v2.json \
  --width 512 --depth 24 --heads 8 --pred v --text_mask --text_dropout 0.1 \
  --v2_op_mode legacy --v2_pos none --ema_decay 0.9995 \
  --steps 60000 --batch 64 --val_every 2000 --val_max 64 --save_best --log_every 500 \
  --max_hours 16 --out runs/m3/cloud/pi_v2a_L_s0
```

> 4090 24GB：改 `--batch 32`（或加 `--grad_accum 2`）；OOM 时开 `--grad_checkpoint`（降速）。
> 采脚本见 `sample_eval_m3.sh`。跑完立刻 `cephalon_api.py close --id <id>`。

## 5. 采样 / 评测

```bash
# 采样 16 cap × 4 seed × 30 步 cfg3.0（需 diffusers+VAE）
python scripts/sample_v3.py --ckpt pi_v2a=runs/m3/cloud/pi_v2a_L_s0/model_best.pt \
  --caps_npz runs/m2/qb/caps16.npz --seeds 0,1,2,3 --steps 30 --cfg 3.0 \
  --save_latents --out runs/m3/cloud/samples
# 指标 + 盲评表
python scripts/m2_qb_metrics.py --dir runs/m3/cloud/samples/pi_v2a
python scripts/m2_qb_blindsheet.py --dir runs/m3/cloud/samples/pi_v2a --out runs/m3/cloud/blind
```

## 6. 预算（docs/78 §7）
5090 ¥2.54/h、4090 ¥1.90/h；Arm-A 估 5090≈5–8h（¥13–20）/4090≈8–13h（¥15–25）；**总上限 ≤18 GPU·h / ≤¥120**。`supplying` 起计费，跑完 `close`。
