# M3b 同规模 DiT 对照 · 云端 Bundle（D1 + D2）

> 配套预注册：[docs/80](../../../docs/80_M3b_同规模DiT对照_预注册_v1.md)。用途：上传/运行准备。
> 目标：与 M3 的 π_v2a L(148M) **同数据/同步数/同采样**，只把骨干换成标准 DiT，回答"π 架构有没有相对优势"。

## 1. 臂配置（单变量 = 只换骨干）

| 臂 | 骨干 | 参数 | 说明 |
|---|---|---:|---|
| π（M3 已有，复用采样/盲评票） | pi_v2a w512 d24 h8 | 148.53M | 不重训、不重采 |
| **D1（主）** | dit w512 **d24** h8 | **140.04M** | 同宽深/同算力，纯"去掉 geo+op+g_c"消融 |
| **D2（辅）** | dit w576 **d20** h8 | **147.88M** | 参数对齐到 π，挡"π 赢在参数多" |

训练/采样脚本：`train_m3b.sh`、`sample_eval_m3b.sh`（均 `cd /root/pi` 后运行）。

## 2. 数据（与 M3 完全同源）

- **latents**：服务器端 `m3_server_bootstrap.sh` 由 part_aa（ModelScope 镜像）直下 + `prep_qwen_dataset.py` 重建（diffusers VAE，PSNR≈27.7dB）。**只在第一个 mission 重建一次，D1/D2 共用。**
- **上传（分块 SFTP）**：`runs/real/qwen15k/{text_emb.npz,split_v2.json,caps_v2.json,manifest.json}` + `runs/m2/qb/caps16.npz`。
- 解码口径：`lat / sf`；训练内部 `(L-cmean)/cstd`，采样 `*cstd+cmean`，**勿二次去标准化**。

## 3. 云端流程（docs/33）

```
create RTX5090 -> watch 取 SSH -> probe  -> 上传 code_bundle + text_emb 等
-> unzip 到 /root/pi -> SKIP_PIP=1(如 torch2.7+cu128 已在) bash m3_server_bootstrap.sh
-> bash runs/m3b/bundle/train_m3b.sh   (smoke + D1 + D2, ~5.5h under setsid nohup)
-> bash runs/m3b/bundle/sample_eval_m3b.sh
-> 回传 ckpt/samples/logs -> close
```

## 4. 预算 / 时间（5090 深夜 6 折 ≈¥1.52/h）

数据重建 ~1h + D1 ~2.7h + D2 ~2.7h + 采样 ~0.5h ≈ **≤8 GPU·h ≈ ¥12**；**上限 ≤12 GPU·h / ≤¥40**，超限 STOP。跑完立刻 `close`。

## 5. 稳定性

- DiT 用标准 adaLN-Zero，**lr=1e-4 应稳定**（不像 π 需要 bounded）。`--v2_*` 对 dit 无影响，无需传。
- 若 DiT 也 NaN：降 lr 5e-5 重试一次并登记 deviation（两臂 lr 需一致）。
