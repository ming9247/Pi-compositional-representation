# runs/genfloor — 生成地板前置筛查（docs/53）产物目录

> 对应协议：[docs/53_生成地板前置筛查_预注册.md](../../docs/53_生成地板前置筛查_预注册.md)（v0.1 草案，未冻结）

## 目的

在继续任何"架构 vs 架构"的生成侧比较前，先用**最强基线 DiT 单臂**把"20k 下 caption 条件不起作用"这道地板推倒（R≥0.30 且盲看可辨认）。这是 docs/52 README 下一步④要求的"前置问题"。

## 目录内容

| 路径 | 内容 | 正式性 |
|---|---|---|
| `dit_base_s0/` | 本机 4060 单臂 DiT 20k（w560/d12, b16, text_dropout 0.1, EMA 0.999）；`model_best.pt` 是 EMA best | **非正式**（b16，仅管线验证与近似基线） |
| `dit_base_s0.train.log` | 训练日志（step/val/loss/速度） | 非正式 |
| `s0_cfg/` | Stage 0：对 `dit_base_s0/model_best.pt` 在 CFG∈{1.0,1.5,2.5,3.0} 下采样产物 + `s0_cfg_r.json/.md` | 非正式（本机基线） |
| `_smoke_dit/` | 60 步烟测 ckpt（仅验证训练入口） | 冒烟 |
| `_sweep_smoke/` | 在 60 步 ckpt 上验证 CFG 扫描脚本（R 无意义） | 冒烟 |

## 复现命令

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"
cd D:\Pi

# Stage 1 本机 DiT 20k（非正式）
& $py -u scripts\train_v2_fast.py --arm dit --data runs\real\qwen15k\latents.npy `
  --split_json runs\real\qwen15k\split_f1_monitor.json --text_npz runs\real\qwen15k\text_emb.npz `
  --text_dropout 0.1 --steps 20000 --batch 16 --lr 1e-4 --width 560 --depth 12 --heads 8 `
  --val_every 1000 --val_batch 32 --save_best --ema_decay 0.999 --seed 0 --init_seed 0 --data_seed 20240101 `
  --log_every 1000 --out runs\genfloor\dit_base_s0

# Stage 0 CFG 扫描（封装 sample_v3 + R；需 ComfyUI python 由脚本内部调用）
& $py scripts\eval_b0_cfg_sweep.py --ckpt dit=runs\genfloor\dit_base_s0\model_best.pt `
  --caps_file runs\real\qwen15k\eval_caps_v2.json --seeds 0,1,2,3 --steps 40 `
  --cfgs 1.0,1.5,2.5,3.0 --out runs\genfloor\s0_cfg
```

## 判据（docs/53 Stage 0）

- 过门候选：`R ≥ 0.30` **且** `same-caption seed RMS ≥ 0.90× CFG1.0 基线`（防退化换分）；
- 还需 `make_blind_sheet.py` 盲看 ≥50% 可辨认（人工）；
- 全部为**非正式**；正式对照须 4090 batch32 + 各自冻结 manifest。

## 已出结果（本机非正式，2026-11-16）

- 基线 CFG1.0：R=**0.1483**（与云端 DiT 0.1586 同量级）。
- CFG 扫描：1.5→0.218 / **2.5→0.350** / **3.0→0.411**，seed 守卫 0.98–1.00（不掉）。
- **视觉**：CFG 1.0 与 3.0 均为抽象纹理、不可辨认 → **盲看 FAIL，地板未过门**；R 可被 CFG 刷高但不改善画质（见 docs/53 §9.3）。
- **x-pred（Stage 2a，2026-11-18）**：R CFG1.0=**0.272** / 2.5=**0.620**（≈1.8× v-pred），seed 多样性更高（1.39 vs 1.17）；**图仍抽象** → 未过门。
- **REPA（Stage 2b，λ0.5 block6）**：R CFG1.0=0.171 / 2.5=0.400（仅略高于基线）；**图仍抽象** → 未过门。
- **总判定**：三个便宜杠杆都只抬 R、不抬视觉可辨认度 → 20k/12k/64token 档生成地板推不倒，瓶颈=数据/预算/容量。对比图：`vs_xpred_vs_vpred.png`、`vs_v_x_repa.png`。

## 云端正式 ckpt 复核（待回传，用户决定先等）

云端 4 个 `model_best.pt`（docs/52 §5.5.1：`c1/{dit,setgen}_s{0,1}/model_best.pt`，各 ~324MB）回传后，用**同一脚本**在正式 b32 ckpt 上复核本机结论，零额外训练成本：

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"; cd D:\Pi
# 把 <回传路径> 换成实际 model_best.pt 路径
& $py scripts\eval_b0_cfg_sweep.py --ckpt dit=<回传路径>\dit_s0\model_best.pt `
  --caps_file runs\real\qwen15k\eval_caps_v2.json --seeds 0,1,2,3 --steps 40 `
  --cfgs 1.0,1.5,2.5,3.0 --out runs\genfloor\s0_cfg_formal_dit
# 可选：对 setgen_s0 同跑，看两臂在 CFG 下是否一致
& $py scripts\eval_b0_cfg_sweep.py --ckpt setgen=<回传路径>\setgen_s0\model_best.pt `
  --caps_file runs\real\qwen15k\eval_caps_v2.json --seeds 0,1,2,3 --steps 40 `
  --cfgs 1.0,1.5,2.5,3.0 --out runs\genfloor\s0_cfg_formal_setgen
```

- 复核点：正式 DiT CFG1.0 的 R 是否 ≈0.159（验证本机 0.148 代理成立）；CFG≥2.5 是否同样把 R 抬过 0.30 而视觉仍不可辨认。
- 正式 ckpt 是 b32，本机基线是 b16；数字可能有小差异，**结论以正式 ckpt 为准**。
