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

---

## Step 0 · text-mask A/B（docs/54 §2.5–§2.6，2026-11-18 夜，本机非正式）

| 路径 | 内容 | 结果 |
|---|---|---|
| `dit_mask_s0/` | 与 `dit_base_s0` 同数据/同 split/同 seed/同超参（w560/d12/patch4/b16/20k），唯一差异 `--text_mask` | 20k 完成，2,581 s，7.75 it/s，best val=1.10162 |
| `mask_ab/base_cfg/` | 基线 CFG1.0 R | **R=0.1483**、sameRMS=1.1700 |
| `mask_ab/mask_cfg/` | mask CFG1.0 R | **R=0.1462**（−1.4%）、sameRMS=1.1854 |
| `s0_cfg_mask/` | mask CFG1.0+2.5（外部/既有产物） | R@2.5=0.3554（基线 0.3499，+1.6%） |
| `eval_mask_vs_base_val1500.json` | 全量 val1500 逐图配对 | mask 1.090787 vs base 1.092983（−0.0022，CI [0.0016,0.0028]） |

**判定：mask 假设否证**（远低于 +20% 门槛）→ 直接进 Step 1。

## Step 1 · patch=2 / w768-d16 / 50k DiT 单臂（docs/55 v1.0，D1）

| 路径 | 内容 |
|---|---|
| `dit_p2_s0/freeze_manifest.json` | 冻结 manifest（D1、non_formal=false、15 个文件 SHA256） |
| `dit_p2_s0/_preflight/bench_D0.json` / `bench_D1.json` | D0（10.39GB、0.104 it/s，拒绝）/ D1（6.22GB、0.8 it/s，选中） |
| `dit_p2_s0/preflight/eval_step01_align.json` | P1 对齐（mean 1.103572 vs best_val 1.10357186，<1e-6） |
| `dit_p2_s0/train.log` / `val_loss.csv` / `model*.pt` | 50k 训练完成（日历 15.309h / 日志累计 15.268h / 有效 12.904h（1.076 it/s）；best_step=34k val=0.922285，final 50k val=0.970780） |
| `dit_p2_s0/eval_step01/` | 全量 val1500：Step1 mean=0.922285 vs base 1.092983；配对 Δ=0.170698（CI [0.1650,0.1764]） |
| `dit_p2_s0/eval_cfg/s0_cfg_r.json` | **R@1.0=0.6582**（same 1.0619 / cross 0.6990；基线 0.1483，4.4×）、R@2.5=1.0357 |
| `dit_p2_s0/blind/` | 盲看 sheet + 4 名人工评审：111 11/64、oh 59/64、zzy 57/64、张三 1/64（基线臂 0/8/5/0）→ **FAIL**（至少一名完整评审 <50%；配对辅助 4/4 偏好 target、3 人显著，不过门） |
| `dit_p2_s0/step1_verdict.json` | **STEP1-FAIL**（R/守卫 PASS、盲看 FAIL）；AI 预筛评分与裁决存档于 `blind_scores_AI_prescreen.bak.csv` / `step1_verdict_AI_prescreen.bak.json` |

- 训练命令（逐字）：`dit_p2_s0/train_cmd.txt`；环境：4060 8GB，D1 = b32 + `--grad_checkpoint`，外推 50k ≈17.4h。
- 协议判据：R@CFG1.0 ≥0.30 + 盲看 ≥50%（两名评审均）+ seed 守卫 ≥0.90×1.1700；唯一出口 `step1_verdict.json`。
- 2026-11-21 用户决定按 B 路线收口：维持 `STEP1-FAIL`，不启动 Step 1R/Step 2/新训练；负结果与方法学归档见 [docs/59](../../docs/59_Step1_负结果与方法学收口.md)。
