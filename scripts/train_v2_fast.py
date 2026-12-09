"""v2 统一训练入口（提速版）：与 train_v2.py 逻辑一致，仅做性能优化。

优化点（不改训练语义）：
1) 去掉每步 GPU→CPU 同步：loss 写入预分配的 GPU 缓冲，仅在记录步 `.item()`。
2) EMA 降频（--ema_every，默认 10 步更新一次）。
3) cudnn.benchmark + TF32（float32_matmul high）。
4) 可选 torch.compile（--compile），编译模型用于前向，EMA/保存仍用原模型。
5) 可选 channels_last 不需要（无卷积）。

公平性（M1，见 docs/51 v1.1）：--init_seed 控制模型初始化；--data_seed 用独立
torch.Generator 控制 batch indices/z0/t/text_dropout（不消耗全局 RNG）；
--shared_init_from dit 让 setgen/setgen_nogeo 从同 cfg 的 dit 拷贝共享参数初始化。

其余参数/产物（model.pt / loss.csv / RESULT 行）与 train_v2.py 完全一致，便于对比。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pi.models.arms_v2 import ArmConfig, build_arm, count_params
from pi.models.latent_patch import patchify
from pi.models.param_match import match_width
from pi.train.losses_v2 import total_loss, pcgrad_backward
from pi.utils.common import EMA, set_seed


def make_text_source(args, cfg, n, device, sel=None):
    if getattr(args, "text_npz", ""):
        z = np.load(args.text_npz)
        # 大语料（如 qwen15k：15k×77×768×2B≈1.8GB）不整体驻留显存；
        # 每步只把 batch 切片搬到 GPU，1529 小语料同样适用（PCIe 开销可忽略）。
        emb = torch.from_numpy(z["emb"])
        pooled = torch.from_numpy(z["pooled"])
        mask = torch.from_numpy(z["mask"])
        nel = torch.from_numpy(z["null_emb"]).to(device)
        npo = torch.from_numpy(z["null_pooled"]).to(device)
        nmk = torch.from_numpy(z["null_mask"]).to(device)
        cfg.text_dim = int(emb.shape[-1])
        cfg.text_len = int(emb.shape[1])
        if sel is not None:
            emb, pooled, mask = emb[sel], pooled[sel], mask[sel]

        def get(idx):
            ii = idx.cpu() if torch.is_tensor(idx) else idx
            return (emb[ii].float().to(device), pooled[ii].float().to(device),
                    mask[ii].to(device), (nel.float(), npo.float(), nmk))

        return get, cfg

    if args.text_mode == "clip":
        from pi.models.text_encoder_clip import FrozenCLIPText
        caps = json.load(open(args.captions_file, encoding="utf-8"))
        if sel is not None:
            caps = [caps[int(i)] for i in sel]
        cliper = FrozenCLIPText(model_name=args.clip_model,
                                local_path=args.clip_path or None, device=str(device))
        cfg.text_dim = cliper.width
        cfg.text_len = 77
        emb, pooled, mask = cliper.encode(caps)
        null_emb, null_pooled, null_mask = cliper.encode([""] * 1)
        null_emb = null_emb.expand(1, -1, -1)

        def get(idx):
            return emb[idx], pooled[idx], mask[idx], (null_emb, null_pooled, null_mask)

        return get, cfg

    L = cfg.text_len
    if args.text_mode == "none":
        pool = torch.zeros(n, L, cfg.text_dim, device=device)
    else:
        g = torch.Generator(device="cpu").manual_seed(args.seed + 7)
        pool = torch.randn(n, L, cfg.text_dim, generator=g).to(device) * 0.5
    pooled = pool.mean(1)
    null = (torch.zeros(1, L, cfg.text_dim, device=device),
            torch.zeros(1, cfg.text_dim, device=device),
            torch.ones(1, L, dtype=torch.bool, device=device))

    def get(idx):
        return pool[idx], pooled[idx], None, null

    return get, cfg


def apply_text_dropout(txt, txt_pool, txt_mask, null_tuple, batch):
    """CFG 训练：把整个 batch 的文本条件替换成 get_text 返回的 null 条件。

    null_tuple = (null_emb, null_pooled, null_mask)，其中 null_emb 形状 (1,L,D)、
    null_mask 形状 (1,L)；这里统一 expand 到 batch，保证同 batch 共用同一个无条件条件。
    """
    null_emb, null_pooled, null_mask = null_tuple
    if null_emb.dim() == 2:                 # 兼容 (L,D) 的非标准 npz
        null_emb = null_emb.unsqueeze(0)
    txt = null_emb.float().expand(batch, -1, -1)
    if null_pooled is not None:
        if null_pooled.dim() == 1:
            null_pooled = null_pooled.unsqueeze(0)
        txt_pool = null_pooled.float().expand(batch, -1)
    else:
        txt_pool = None
    if null_mask is not None:
        if null_mask.dim() == 1:
            null_mask = null_mask.unsqueeze(0)
        txt_mask = null_mask.expand(batch, -1)
    else:
        txt_mask = None
    return txt, txt_pool, txt_mask


def apply_text_dropout_sample(txt, txt_pool, txt_mask, null_tuple, p, generator):
    """逐样本 text dropout（CFG 训练的标准做法）：每条样本独立以概率 p 换成 null 条件。

    与 apply_text_dropout 的"整 batch 一起丢"不同，这里每步约 p*B 条样本被无条件化，
    其余样本保持真实 caption；避免 10% 的 batch 全空、90% 的 batch 全有文本的块状噪声。
    """
    null_emb, null_pooled, null_mask = null_tuple
    batch = int(txt.shape[0])
    drop = torch.rand(batch, device=txt.device, generator=generator) < float(p)  # (B,)
    if null_emb.dim() == 2:
        null_emb = null_emb.unsqueeze(0)
    txt = torch.where(drop[:, None, None], null_emb.float().expand(batch, -1, -1), txt)
    if txt_pool is not None and null_pooled is not None:
        if null_pooled.dim() == 1:
            null_pooled = null_pooled.unsqueeze(0)
        txt_pool = torch.where(drop[:, None], null_pooled.float().expand(batch, -1), txt_pool)
    if txt_mask is not None and null_mask is not None:
        if null_mask.dim() == 1:
            null_mask = null_mask.unsqueeze(0)
        txt_mask = torch.where(drop[:, None], null_mask.expand(batch, -1), txt_mask)
    return txt, txt_pool, txt_mask, int(drop.sum().item())


def concept_targets_for(n, c, seed=0, device="cpu"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.rand(n, c, generator=g) > 0.5).float().to(device)


def build_arm_fair(arm: str, cfg: ArmConfig, init_seed: int,
                   shared_init_from: str = "") -> tuple[torch.nn.Module, dict]:
    """按公平性协议（docs/51 v1.1 M1）构建模型。

    - 模型初始化完全由 `init_seed` 控制：build_arm 前 set_seed(init_seed)。
    - `shared_init_from="dit"` 时（仅 setgen/setgen_nogeo）：先 set_seed(init_seed)
      建一个同 cfg 的 dit，再 reset seed 建 setgen；随后把两臂**同名同 shape 的参数**
      从 dit 拷贝到 setgen。dmu/log_sigma/bias_raw/Fourier 等 setgen 独有参数保留
      自身初始化（同一 init_seed 下与非共享构建一致）。
    返回 (model_cpu, info)，info 含 copied/skipped key 列表，便于 fairness 检查。
    """
    if shared_init_from and arm not in ("setgen", "setgen_nogeo"):
        raise ValueError(
            f"--shared_init_from 仅支持 arm=setgen/setgen_nogeo（收到 arm={arm!r}）"
        )
    info = {
        "init_seed": int(init_seed),
        "shared_init_from": shared_init_from or None,
        "copied_keys": [],
        "skipped_keys": [],
        "ref_params": 0,
    }
    ref_sd = None
    if shared_init_from:
        set_seed(int(init_seed))
        ref = build_arm(shared_init_from, cfg)
        ref_sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
        info["ref_params"] = count_params(ref)
        del ref
    set_seed(int(init_seed))
    model = build_arm(arm, cfg)
    if ref_sd is not None:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in ref_sd and tuple(ref_sd[name].shape) == tuple(p.shape):
                    p.copy_(ref_sd[name])
                    info["copied_keys"].append(name)
                else:
                    info["skipped_keys"].append(name)
    return model, info


def main():
    ap = argparse.ArgumentParser(
        epilog=(
            "公平性（M1）：--init_seed 控制模型初始化；--data_seed 用独立 torch.Generator "
            "控制 batch indices/z0/t/text_dropout，不消耗全局 RNG。默认 --init_seed=-1 时"
            "初始化沿用 --seed（既有 arm 初始化行为不变）；但训练循环改用独立 Generator，"
            "因此即使 --seed 相同，训练数据/噪声序列也与旧版不同（旧版用全局 RNG）。"
        )
    )
    ap.add_argument("--arm", default="pi",
                    choices=["dit", "mmdit", "pi", "pi_v2a", "pi_v2b", "setgen", "setgen_nogeo", "setgen_dyn"])
    ap.add_argument("--v2_pos", choices=["none", "fourier"], default="none",
                    help="π_v2 位置编码模式（透传 ArmConfig.v2_pos）")
    ap.add_argument("--v2_op_mode", choices=["legacy", "bounded"], default="legacy",
                    help="π_v2 文本算子模式（透传 ArmConfig.v2_op_mode）")
    ap.add_argument("--v2_geo_cap", action="store_true",
                    help="π_v2 几何偏置封顶（透传 ArmConfig.v2_geo_cap）")
    ap.add_argument("--data", default="")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split_json", default="", help="train/val 划分 json（含 train/val 全局索引）；提供则用 train 子集训练、val 子集测泛化")
    ap.add_argument("--val_every", type=int, default=2000, help="每 N 步在 val 上算一次 val-flow-loss（0=不算）")
    ap.add_argument("--val_batch", type=int, default=64)
    ap.add_argument("--val_max", type=int, default=0,
                    help="val 最多用多少张（0=用 split 的全部 val；docs/54 Step0.3 要求新协议用满 1500）")
    ap.add_argument("--save_best", action="store_true",
                    help="val-flow-loss 创新低时另存 model_best.pt（EMA 权重；需 val 集）")
    ap.add_argument("--text_mode", default="none", choices=["none", "rand", "clip"])
    ap.add_argument("--text_dropout", type=float, default=0.0,
                    help="训练时以该概率把文本条件替换为 null 条件（CFG 训练；0=旧行为）")
    ap.add_argument("--text_dropout_mode", choices=["batch", "sample"], default="batch",
                    help="batch=整个 batch 一起丢（旧行为，默认）；sample=每条样本独立丢（标准 CFG 训练，docs/54 Step0.2）")
    ap.add_argument("--pred", default="v", choices=["v", "x"],
                    help="预测目标：v=速度 z1-z0（默认，旧行为）；x=直接预测干净 latent z1（JiT 思路，docs/43 E3）")
    ap.add_argument("--text_mask", action="store_true",
                    help="在文本 cross-attention / 集合生成器里屏蔽 padding token（key padding mask）。"
                         "默认关=旧行为（旧 ckpt 可复现）；新协议建议开（qwen15k 80%% 文本 token 是 padding）")
    ap.add_argument("--patch", type=int, default=4, choices=[2, 4],
                    help="VAE latent 的 patch 边长：4=64 token×64 维（旧默认）；2=256 token×16 维（标准 DiT 配置）")
    ap.add_argument("--captions_file", default="")
    ap.add_argument("--clip_model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--clip_path", default="")
    ap.add_argument("--text_npz", default="", help="预计算文本嵌入 npz（提供则跳过 CLIP 编码）")
    ap.add_argument("--aux", default="")
    ap.add_argument("--w_con", type=float, default=0.1)
    ap.add_argument("--w_gc", type=float, default=0.2)
    ap.add_argument("--pcgrad", action="store_true")
    ap.add_argument("--out", default="runs/v2/pi")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--n_concepts", type=int, default=8)
    ap.add_argument("--match_params_to", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init_seed", type=int, default=-1,
                    help="模型初始化 seed；-1=沿用 --seed（默认 -1，既有 arm 初始化行为不变）")
    ap.add_argument("--data_seed", type=int, default=0,
                    help="训练数据/噪声/text_dropout 的独立 Generator seed（默认 0；不再消耗全局 RNG）")
    ap.add_argument("--shared_init_from", default="", choices=["", "dit"],
                    help="仅 setgen/setgen_nogeo：从同 cfg 的 dit 拷贝同名同 shape 共享参数（公平初始化）")
    ap.add_argument("--max_hours", type=float, default=10.0)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--ema_every", type=int, default=10, help="每 N 步更新一次 EMA")
    ap.add_argument("--repa", type=float, default=0.0,
                    help="REPA 对齐损失权重（0=关闭）。把某中间 block 的池化特征对齐到冻结 DINOv2 CLS（余弦）")
    ap.add_argument("--repa_block", type=int, default=-1,
                    help="用第几个 block 输出做 REPA（-1 = depth//2）")
    ap.add_argument("--dino_feat", default="",
                    help="预计算 DINOv2 特征 npy (N,768)，行序=全局索引；--repa>0 时必填")
    ap.add_argument("--compile", action="store_true", help="torch.compile 模型前向")
    ap.add_argument("--grad_checkpoint", action="store_true",
                    help="对 DiT/π 的 block 使用 activation checkpointing（省显存，约慢 20-30%%；默认关）")
    ap.add_argument("--grad_accum", type=int, default=1,
                    help="梯度累积的 micro-batch 数：args.batch 是每个 micro-batch 的实际 batch，"
                         "有效 batch=batch×grad_accum；1=旧行为（每步一次 optimizer.step）")
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--ckpt_every", type=int, default=0, help="每 N 步存一次可续训 checkpoint（0=不存）")
    ap.add_argument("--snap_every", type=int, default=0, help="每 N 步另存 model 格式快照 snap_{step}.pt（EMA 权重，可直接被 sample_v3 采样）；0=不存")
    ap.add_argument("--resume", default="", help="从 ckpt.pt 续训")
    args = ap.parse_args()
    if not 0.0 <= args.text_dropout <= 1.0:
        ap.error("--text_dropout 必须在 [0,1] 内")
    if args.grad_accum < 1:
        ap.error("--grad_accum 必须 >= 1")
    if args.grad_accum > 1 and args.pcgrad:
        ap.error("--grad_accum>1 暂不支持与 --pcgrad 同用")
    if args.shared_init_from and args.arm not in ("setgen", "setgen_nogeo"):
        ap.error("--shared_init_from 目前只支持 arm=setgen/setgen_nogeo")
    init_seed = args.seed if args.init_seed < 0 else int(args.init_seed)

    # π_v2 新字段由 model-eng 在 arms_v2.py 添加；未合入时用 setattr 兜底，
    # 保证本脚本在对方改完前也能构造/训练（多余字段只在保存 ckpt 时进入 cfg）。
    _V2_CFG = {"v2_pos": args.v2_pos, "v2_op_mode": args.v2_op_mode, "v2_geo_cap": args.v2_geo_cap}
    _ARMCFG_FIELDS = {f.name for f in dataclasses.fields(ArmConfig)}
    _MISSING_V2 = [k for k in _V2_CFG if k not in _ARMCFG_FIELDS]
    if _MISSING_V2:
        print(f"WARNING: ArmConfig 尚无字段 {_MISSING_V2}；已用 setattr 兜底（等待 model-eng 合入 arms_v2.py）", flush=True)

    def make_cfg(**overrides):
        kw = dict(n_tokens=_NTOK, token_dim=_TDIM, text_dim=768, text_len=16,
                  width=args.width, depth=args.depth, heads=args.heads,
                  n_concepts=args.n_concepts)
        kw.update({k: v for k, v in _V2_CFG.items() if k not in _MISSING_V2})
        kw.update(overrides)
        c = ArmConfig(**kw)
        for k in _MISSING_V2:
            setattr(c, k, _V2_CFG[k])
        return c

    set_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    if args.synthetic:
        N = args.limit or 256
        # 合成路径按 --patch 推断 token 形状（默认 patch=4 → 64×64，与旧冒烟一致）
        _g = int(round((32 // args.patch) ** 2))
        _d = 4 * args.patch * args.patch
        Tok = torch.randn(N, _g, _d)
        man = {"synthetic": True, "n": N}
        train_idx = val_idx = None
        Tok_val = None
        if args.save_best:
            # --synthetic 没有真实留出集：造一个固定的小 val 集，供 --save_best 冒烟验证
            gv = torch.Generator().manual_seed(args.seed + 20240101)
            Tok_val = torch.randn(min(64, N), _g, _d, generator=gv).to(dev)
    else:
        man = json.load(open(os.path.join(os.path.dirname(args.data), "manifest.json"), encoding="utf-8"))
        Ld = torch.from_numpy(np.load(args.data)).float()
        cmean = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1)
        cstd = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1)
        Tok_full = patchify((Ld - cmean) / cstd, patch=args.patch)
        train_idx = val_idx = None
        Tok_val = None
        if args.split_json and os.path.exists(args.split_json):
            sp = json.load(open(args.split_json, encoding="utf-8"))
            train_idx = torch.tensor(sp["train"], dtype=torch.long)
            vlist = sp.get("val", [])
            val_idx = torch.tensor(vlist, dtype=torch.long) if len(vlist) else None
            Tok = Tok_full[train_idx]
            if val_idx is not None:
                if args.val_max > 0:
                    val_idx = val_idx[:args.val_max]
                Tok_val = Tok_full[val_idx].to(dev)
            print(f"[split] train={int(train_idx.numel())} val={0 if val_idx is None else int(val_idx.numel())} "
                  f"(from {Tok_full.shape[0]})", flush=True)
        else:
            Tok = Tok_full
        if args.limit > 0:
            Tok = Tok[:args.limit]
    Tok = Tok.to(dev)
    N = Tok.shape[0]

    _C, _H, _W = (list(man.get("latent_shape") or [4, 32, 32]) + [4, 32, 32])[:3]
    _NTOK = int(_H // args.patch) * int(_W // args.patch)
    _TDIM = int(_C) * args.patch * args.patch
    print(f"[patch] patch={args.patch} -> n_tokens={_NTOK} token_dim={_TDIM}", flush=True)

    cfg = make_cfg()
    if args.grad_checkpoint:
        cfg.grad_checkpoint = True
    if args.match_params_to > 0:
        best_w, best_n = match_width(
            lambda w: build_arm(args.arm, make_cfg(width=w)),
            args.match_params_to, step=8)
        cfg.width = best_w
        if cfg.width % cfg.heads != 0:
            for h in range(cfg.heads, 0, -1):
                if cfg.width % h == 0:
                    cfg.heads = h
                    break
        print(f"[param-match] {args.arm} width→{best_w} params≈{best_n/1e6:.2f}M (target {args.match_params_to/1e6:.2f}M)")

    get_text, cfg = make_text_source(args, cfg, N, dev, sel=train_idx)
    get_text_val = None
    if Tok_val is not None:
        get_text_val, _ = make_text_source(args, cfg, Tok_val.shape[0], dev, sel=val_idx)
    elif args.save_best:
        print("WARNING: --save_best 需要 val 集：真实数据请配 --split_json；本次不会生成 model_best.pt", flush=True)

    model, init_info = build_arm_fair(args.arm, cfg, init_seed, args.shared_init_from)
    model = model.to(dev)
    print(f"arm={args.arm} params={count_params(model)/1e6:.2f}M w{cfg.width} L{cfg.depth} "
          f"text={'npz' if args.text_npz else args.text_mode}(dim{cfg.text_dim},len{cfg.text_len}) aux={args.aux or '-'} "
          f"pcgrad={args.pcgrad} compile={args.compile} ema_every={args.ema_every} td={args.text_dropout}"
          f"({args.text_dropout_mode}) accum={args.grad_accum} "
          f"v2_pos={args.v2_pos} v2_op_mode={args.v2_op_mode} v2_geo_cap={args.v2_geo_cap} "
          f"init_seed={init_seed}(arg={args.init_seed}) data_seed={args.data_seed} "
          f"shared_init_from={args.shared_init_from or '-'}")
    if init_info["copied_keys"]:
        print(f"[fair-init] copied {len(init_info['copied_keys'])} shared params from "
              f"{args.shared_init_from} (ref {init_info['ref_params']/1e6:.2f}M); "
              f"kept {len(init_info['skipped_keys'])} setgen-specific params from own init", flush=True)

    fwd = model
    if args.compile:
        fwd = torch.compile(model)

    # ---- REPA（可选）：中间 block 池化特征对齐冻结 DINOv2 CLS ----
    repa_proj = None
    dino_t = None
    _repa_cap = {}
    if args.repa > 0:
        if not args.dino_feat:
            raise SystemExit("--repa>0 需要 --dino_feat")
        _da = np.load(args.dino_feat)
        dino_t = torch.from_numpy(np.asarray(_da))
        _rb = args.repa_block if args.repa_block >= 0 else max(1, cfg.depth // 2)
        _rb = min(_rb, len(model.blocks) - 1)
        repa_proj = torch.nn.Linear(cfg.width, int(dino_t.shape[1])).to(dev)
        model.blocks[_rb].register_forward_hook(lambda m, i, o: _repa_cap.__setitem__("h", o))
        print(f"[repa] on: block={_rb} proj {cfg.width}->{dino_t.shape[1]} w={args.repa} "
              f"feat={args.dino_feat}", flush=True)

    aux_on = set(x.strip() for x in args.aux.split(",") if x.strip())
    if aux_on and args.arm not in ("pi", "pi_v2a", "pi_v2b"):
        print("WARNING: aux 损失只对 π 系生效，忽略。"); aux_on = set()
    concept_tgt = concept_targets_for(N, cfg.n_concepts, seed=args.seed, device=dev)

    _opt_params = list(model.parameters()) + (list(repa_proj.parameters()) if repa_proj is not None else [])
    opt = torch.optim.AdamW(_opt_params, lr=args.lr, weight_decay=0.01, fused=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    ema = EMA(model, decay=args.ema_decay)

    start_step = 0
    resume_loss = None
    if args.resume and os.path.exists(args.resume):
        _p = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(_p["model"])
        if "opt" in _p:
            try: opt.load_state_dict(_p["opt"])
            except Exception as e: print("[resume] opt load skipped:", e, flush=True)
        if "sched" in _p:
            try: sched.load_state_dict(_p["sched"])
            except Exception as e: print("[resume] sched load skipped:", e, flush=True)
        for k, v in _p.get("ema_shadow", {}).items():
            if k in ema.shadow:
                ema.shadow[k].copy_(v.float())
        start_step = int(_p.get("step", _p.get("steps_done", 0)))
        resume_loss = _p.get("loss", None)
        # model.pt（非 ckpt.pt）没有 loss 缓冲：从同目录 loss.csv 回填，保证曲线连续
        if resume_loss is None and start_step > 0:
            _lc = os.path.join(os.path.dirname(args.resume), "loss.csv")
            if os.path.exists(_lc):
                try:
                    import numpy as _np
                    _arr = _np.loadtxt(_lc, delimiter=",", skiprows=1)
                    if _arr.ndim == 2 and len(_arr) >= start_step:
                        resume_loss = torch.from_numpy(_arr[:start_step, 1].astype("float32"))
                except Exception as e:
                    print("[resume] loss.csv backfill skipped:", e, flush=True)
        print(f"[resume] from {args.resume} start_step={start_step}", flush=True)

    def save_ckpt_now(step, loss_cpu=None):
        payload = {"model": model.state_dict(), "opt": opt.state_dict(),
                   "sched": sched.state_dict(),
                   "ema_shadow": {k: v for k, v in ema.shadow.items()}, "step": step}
        if loss_cpu is not None:
            payload["loss"] = loss_cpu
        tmp = os.path.join(args.out, "ckpt.pt.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, os.path.join(args.out, "ckpt.pt"))

    from pi.train.losses_v2 import flow_loss, siglip_pairwise, concept_bce

    # ---- 留出集 val-flow-loss（主指标；固定噪声/时间步，跨臂可比）----
    val_rows = []
    best_val = None
    best_step = None

    def model_payload(step, extra=None):
        """与最终 model.pt 完全同构的 payload（调用方保证 model 当前是 EMA 权重）。"""
        payload = {"model": model.state_dict(), "cfg": cfg.__dict__, "data_manifest": man,
                   "steps_done": int(step), "args": dict(vars(args))}
        if extra:
            payload.update(extra)
        return payload

    def save_model_pt(path, step, extra=None):
        tmp = path + ".tmp"
        torch.save(model_payload(step, extra), tmp)
        os.replace(tmp, path)

    @torch.no_grad()
    def eval_val_raw():
        if Tok_val is None or get_text_val is None:
            return None
        was_training = model.training
        model.eval()
        g = torch.Generator(device=dev).manual_seed(20240101)
        tot, cnt = 0.0, 0
        Nv = Tok_val.shape[0]
        for s in range(0, Nv, args.val_batch):
            zb1 = Tok_val[s:s + args.val_batch]
            m = zb1.shape[0]
            z0 = torch.randn(zb1.shape, device=dev, generator=g)
            t = torch.rand(m, device=dev, generator=g).clamp(1e-3, 1 - 1e-3)
            tt = t[:, None, None]
            zt = (1 - tt) * z0 + tt * zb1
            target = zb1 if args.pred == "x" else (zb1 - z0)
            txt, _tp, txt_mask, _n = get_text_val(list(range(s, s + m)))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                v = model(zt, t, txt, text_mask=(txt_mask if args.text_mask else None))
            tot += float(flow_loss(v, target).detach()) * m
            cnt += m
        if was_training:
            model.train()
        return tot / max(cnt, 1)

    def log_val(step):
        nonlocal best_val, best_step
        if Tok_val is None:
            return
        if val_rows and val_rows[-1][0] == step:   # 同一 step 不重复记（ckpt 与收尾可能撞点）
            return
        ema.store(model); ema.copy_to(model)
        try:
            vl = eval_val_raw()
            # best 必须在 EMA 权重已 copy_to(model) 之后、ema.restore 之前保存，
            # 这样 model_best.pt 与最终 model.pt 一样是 EMA 权重，且不会污染训练权重。
            if vl is not None and args.save_best and (best_val is None or vl < best_val):
                best_val, best_step = float(vl), int(step)
                save_model_pt(os.path.join(args.out, "model_best.pt"), step,
                              {"best_val": best_val, "best_step": best_step})
                print(f"BEST step {step} val_loss {vl:.5f} -> model_best.pt", flush=True)
        finally:
            ema.restore(model)
        if vl is None:
            return
        val_rows.append((step, vl))
        print(f"VAL step {step} val_loss {vl:.5f}", flush=True)
        with open(os.path.join(args.out, "val_loss.csv"), "w", encoding="utf-8") as f:
            f.write("step,val_loss\n")
            for st, vv in val_rows:
                f.write(f"{st},{vv:.6f}\n")

    # 关键①：loss 曲线写 GPU 缓冲，避免每步 .item() 同步
    loss_buf = torch.zeros(args.steps, device=dev)
    if resume_loss is not None and start_step > 0:
        _k = min(start_step, int(resume_loss.numel()))
        loss_buf[:_k] = resume_loss[:_k].to(dev)
    # 公平性（M1）：训练数据/噪声/文本 dropout 全部用独立 Generator，不消耗全局 RNG。
    # 两臂给同一 --data_seed 时，前 100 个 batch 的 indices/z0/t/dropout 逐位一致。
    data_gen = torch.Generator(device=dev).manual_seed(args.data_seed)
    t0 = time.time()
    stopped = False
    step = start_step
    last_parts = {}          # 仅在记录步转 float
    td_batches = 0           # 被整 batch 丢文本的 micro-batch 数（仅日志）
    td_samples = 0           # 逐样本模式下被丢文本的样本数（仅日志）
    accum = max(1, int(args.grad_accum))

    def micro_forward_loss():
        """一次 micro-batch 的前向+损失（不含 backward；梯度累积在调用方做）。"""
        nonlocal td_batches, td_samples
        idx = torch.randint(0, N, (args.batch,), device=dev, generator=data_gen)
        z1 = Tok[idx]
        z0 = torch.randn(z1.shape, device=dev, generator=data_gen)
        t = torch.sigmoid(torch.randn(args.batch, device=dev, generator=data_gen)).clamp(1e-3, 1 - 1e-3)
        tt = t[:, None, None]
        zt = (1 - tt) * z0 + tt * z1
        target = z1 if args.pred == "x" else (z1 - z0)
        txt, txt_pool, txt_mask, _null = get_text(idx)
        # CFG 训练：batch=整 batch 一起丢（旧行为）；sample=每条样本独立丢（docs/54 Step0.2）
        if args.text_dropout > 0:
            if args.text_dropout_mode == "sample":
                txt, txt_pool, txt_mask, _nd = apply_text_dropout_sample(
                    txt, txt_pool, txt_mask, _null, args.text_dropout, data_gen)
                td_samples += _nd
            else:
                if torch.rand(1, device=dev, generator=data_gen).item() < args.text_dropout:
                    txt, txt_pool, txt_mask = apply_text_dropout(txt, txt_pool, txt_mask, _null, args.batch)
                    td_batches += 1

        want_aux = bool(aux_on) and args.arm in ("pi", "pi_v2a", "pi_v2b")
        _tm = txt_mask if args.text_mask else None
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            if want_aux:
                v, info = fwd(zt, t, txt, text_mask=_tm, return_aux=True)
            else:
                v = fwd(zt, t, txt, text_mask=_tm)

        l_con = l_gc = None
        if want_aux:
            l_flow = flow_loss(v, target)
            loss = l_flow
            if "con" in aux_on:
                txt_pool_w = model.text_proj(txt_pool.float())
                l_con = siglip_pairwise(info["tokens"].mean(1), txt_pool_w)
                loss = loss + args.w_con * l_con
            if "gc" in aux_on:
                l_gc = concept_bce(info["g"], concept_tgt[idx])
                loss = loss + args.w_gc * l_gc
        else:
            loss, _parts = total_loss(v, target)
            l_flow = loss

        # REPA：把中间 block 池化特征对齐到 DINOv2 CLS（全局索引取特征）
        l_repa = None
        if args.repa > 0:
            _h = _repa_cap.get("h")
            _pf = torch.nn.functional.normalize(repa_proj(_h.float().mean(dim=1)), dim=-1)
            _gi = (train_idx[idx.cpu()] if train_idx is not None else idx.cpu())
            _gt = torch.nn.functional.normalize(dino_t[_gi.cpu()].to(dev).float(), dim=-1)
            l_repa = (1.0 - (_pf * _gt).sum(-1)).mean()
            loss = loss + args.repa * l_repa

        if args.pcgrad and want_aux:
            ls = [flow_loss(v, target)]
            if "con" in aux_on:
                ls.append(args.w_con * siglip_pairwise(info["tokens"].mean(1), model.text_proj(txt_pool.float())))
            if "gc" in aux_on:
                ls.append(args.w_gc * concept_bce(info["g"], concept_tgt[idx]))
            pcgrad_backward(ls, [p for p in model.parameters() if p.requires_grad])
        return {"loss": loss, "flow": l_flow, "repa": l_repa, "con": l_con, "gc": l_gc}

    while step < args.steps:
        opt.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=dev)
        part_sums = {}
        for _micro in range(accum):
            r = micro_forward_loss()
            if args.pcgrad:
                pass  # pcgrad_backward 已在 micro_forward_loss 内完成
            else:
                (r["loss"] / accum).backward()
            loss_sum = loss_sum + r["loss"].detach()
            for _k in ("flow", "repa", "con", "gc"):
                _v = r.get(_k)
                if _v is not None:
                    part_sums[_k] = part_sums.get(_k, torch.zeros((), device=dev)) + _v.detach()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.ema_every == 0:      # 关键②：EMA 降频
            ema.update(model)

        # 关键①：无同步写入（记录的是 micro-batch 平均 loss）
        loss_buf[step] = loss_sum / accum
        step += 1

        if args.ckpt_every and step % args.ckpt_every == 0:
            save_ckpt_now(step, loss_buf[:step].detach().cpu())
        if args.snap_every and step % args.snap_every == 0:
            # 存一份 EMA 的 model 格式快照（含 cfg/args），供 sample_v3 采样做 KID-vs-step 标定
            ema.store(model); ema.copy_to(model)
            try:
                save_model_pt(os.path.join(args.out, f"snap_{step}.pt"), step, {"snap": True})
                print(f"SNAP step {step} -> snap_{step}.pt", flush=True)
            finally:
                ema.restore(model)
        if args.val_every and step % args.val_every == 0:   # val 与 ckpt 解耦
            log_val(step)

        if step % args.log_every == 0 or step == 1:
            el = time.time() - t0
            its = step / el
            win = loss_buf[max(0, step - args.log_every):step].mean().item()   # 仅此处同步
            # 组件 loss 仅在此处转 float
            parts = {k: float(v / accum) for k, v in part_sums.items()}
            print(f"step {step:7d}/{args.steps} loss {win:.4f} "
                  f"parts={ {k:round(v,3) for k,v in parts.items()} } {el:.0f}s {its:.1f}it/s "
                  f"ETA_total≈{args.steps/max(its,1e-9)/3600:.2f}h", flush=True)
            if step >= 3 * args.log_every and its and args.steps / its / 3600.0 > args.max_hours:
                print(f"!! WARNING: 外推 > {args.max_hours}h，按约定停止上报。")
                stopped = True
                break

    log_val(step)
    ema.store(model); ema.copy_to(model)
    save_model_pt(os.path.join(args.out, "model.pt"), step)
    losses = loss_buf[:step].cpu().numpy()
    with open(os.path.join(args.out, "loss.csv"), "w", encoding="utf-8") as f:
        f.write("step,loss\n")
        for i, l in enumerate(losses, 1):
            f.write(f"{i},{l:.6f}\n")
    dt = time.time() - t0
    if args.text_dropout > 0:
        if args.text_dropout_mode == "sample":
            print(f"text_dropout: {td_samples} samples dropped over {step} steps "
                  f"(p={args.text_dropout}, mode=sample, avg={td_samples/max(step,1):.2f}/{args.batch})", flush=True)
        else:
            print(f"text_dropout: {td_batches}/{step} batches dropped (p={args.text_dropout}, mode=batch)", flush=True)
    print(f"\nsaved {args.out}/model.pt ({step} steps, {dt:.0f}s, {step/max(dt,1e-9):.2f} it/s)")
    if dev.type == "cuda":
        print(f"[cuda] peak_allocated={torch.cuda.max_memory_allocated()/1e9:.2f}GB "
              f"peak_reserved={torch.cuda.max_memory_reserved()/1e9:.2f}GB", flush=True)
    print("RESULT:", "STOPPED_OVER_TIME" if stopped else "OK")


if __name__ == "__main__":
    main()
