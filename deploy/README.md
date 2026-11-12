# 云端训练一键部署包（π-架构 v2）

目标：把本机准备好的 **latent 数据 + 代码 + VAE 权重** 上传到一张 RTX 5090（32G），一键装环境、训练（π 60M × 文本 CLIP × con+gc）、出图、回传。你只需提供 **平台/SSH**。

---

## 0. 需要上传的东西（很少，~340MB，主要是 VAE）

| 文件 | 本机路径 | 云端目标 |
|---|---|---|
| 代码包 | `code_bundle.zip`（含 `pi/ scripts/ configs/ requirements-cloud.txt`） | `/root/pi/` |
| latent 数据 | `runs/real/guofeng2430/{latents.npy, manifest.json, caps.json}` | `/root/pi/data/guofeng2430/` |
| VAE 权重 | `D:\ComfyUI-aki-v1.4\...\models\vae\vae-ft-mse-840000-ema-pruned.safetensors` | `/root/pi/models/vae/` |

> 只传 latent（2430×4×32×32 float16 ≈ 20MB），不传 2430 张原图；云端解码用 VAE 即可。
> 若云端能访问 HF，也可让它自动下载 CLIP：`openai/clip-vit-large-patch14`（transformers 自动）。

---

## 1. 本机打包
```powershell
powershell -ExecutionPolicy Bypass -File D:\Pi\deploy\prepare_local.ps1
```
产物：`D:\Pi\deploy\code_bundle.zip`、`D:\Pi\runs\real\guofeng2430\caps.json`。

## 2. 上传（示例，替换 <HOST>/<PORT>）
```powershell
# 建目录
ssh -p <PORT> root@<HOST> "mkdir -p /root/pi/data/guofeng2430 /root/pi/models/vae"
# 代码
scp -P <PORT> D:\Pi\deploy\code_bundle.zip root@<HOST>:/root/pi/ ; ssh -p <PORT> root@<HOST> "cd /root/pi && unzip -o code_bundle.zip"
# 数据
scp -P <PORT> D:\Pi\runs\real\guofeng2430\latents.npy  root@<HOST>:/root/pi/data/guofeng2430/
scp -P <PORT> D:\Pi\runs\real\guofeng2430\manifest.json root@<HOST>:/root/pi/data/guofeng2430/
scp -P <PORT> D:\Pi\runs\real\guofeng2430\caps.json     root@<HOST>:/root/pi/data/guofeng2430/
# VAE（319MB，耐心）
scp -P <PORT> "D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\models\vae\vae-ft-mse-840000-ema-pruned.safetensors" root@<HOST>:/root/pi/models/vae/
```

## 3. 云端装环境
```bash
ssh -p <PORT> root@<HOST>
bash /root/pi/deploy/remote_setup.sh /root/pi
# 会做：GPU 兼容性检查(torch 2.8+cu128)、建 venv、装依赖、写 activate.sh、自检
```

## 4. 训练 + 出图（一条命令）
```bash
cd /root/pi
ROOT=/root/pi DATA=/root/pi/data/guofeng2430 STEPS=300000 TARGET=60000000 \
  bash deploy/remote_train.sh
```
流程：先 100 步 CLIP 冒烟 → π 60M 主训（参数对齐）→ DiT/MMDiT 同配对照 → CFG 采样 → 汇总到 `/root/pi/runs/`。
**红线**：单次训练若外推 >10h，脚本内置 `--max_hours 10` 会自停并标记 `STOPPED_OVER_TIME`，届时停下汇报。

## 5. 回传
```bash
LOCAL=/root/backup  ROOT=/root/pi bash /root/pi/deploy/remote_fetch.sh
# 或在本地： scp -P <PORT> -r root@<HOST>:/root/pi/runs  D:\Pi\runs\cloud
```

---

## 6. 预计时间 / 成本（单卡 5090）
- 本机 4060 实测 25.5M/64token/batch32 ≈ **29 it/s**；60M 约为其 ~2.4× 慢 ⇒ 4060 ~12 it/s；5090 约 3–4× ⇒ **~40 it/s**。
- 300k 步 / 40 it/s ≈ **2.1 h / 臂**；π+DiT+MMDiT 三臂 ≈ **~6–7 h**，费用数十~百元级。
- 若换 5 种子做统计，建议 **每臂 1 次先看效果**，再决定是否加种子（避免直接 15–20h）。

## 7. 注意事项
- `configs/vae_sd15.json` 若缺失，`vae_io` 会自动生成；`PI_VAE_PATH`/`PI_VAE_CFG` 已在 `activate.sh` 设好。
- 国内网络下载 CLIP 慢：`export HF_ENDPOINT=https://hf-mirror.com` 再跑。
- 本机 ComfyUI 的 python 仅本地用；云端一律用 `remote_setup.sh` 建的干净 venv。
- 首轮用"风格级固定 caption"（同一句描述），故文本只表达画风；逐图 caption/编辑对留到下一轮。
