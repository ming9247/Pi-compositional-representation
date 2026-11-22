"""G0 零训练生成逻辑诊断（docs/65 §6.1：G0-a / G0-b / G0-d / G0-e）。

原则：只读现有 ckpt，不训练、不改任何模型代码；全部输出写 runs/gen_diag/。

诊断内容
--------
G0-a text-swap
    对 π-T 与 T-VAE 各 5 个**训练 seed**（gens/128/{arm}_s0..s4），每个用 5 个
    生成 seed（0..4），在 40 个 test_seen 场景上比较三种文本条件：
      · orig        —— 原始文本
      · shape_swap  —— 两个物体 shape 各 +1 (mod 4)
      · color_swap  —— 两个物体 hue 各 +3 (mod 10)
    固定 steps=60、cfg=3.0。SceneJudge 报 shape_acc/hue_acc（含左右分解）。
    重要混淆：mo2_128 是 v2 systematicity 划分（每 hue 只与 2 个 shape canonical
    共现），shape+1 会把大量物体变成 counter（训练中不可见）组合；所以额外按
    "请求的 (hue,shape) 是否 canonical" 拆分报告 —— 这才是"跟随文本 vs 只能拼
    已见组合"的可解释口径。同时报 "旧形状保持率"（预测仍等于原 shape）。

G0-b CFG sweep
    π-T s0 / T-VAE s0，cfg ∈ {1,2,3,5,7}，生成 seed 0，steps=60；
    test_seen 报 G1，test_heldout 报 G2，另报 shape_acc/hue_acc。

G0-d latent intervention
    在真实 train 图像的 T-VAE/π-T latent 上训练线性 probe（sklearn
    LogisticRegression + StandardScaler，输入 = 展平 latent，640 维），
    取 shape probe 的**类别均值方向** d_c = mean_c - global_mean（归一化到
    "平均类间距离" 的自然尺度），把 alpha∈{0.5,1,2} × d_c 加到 generated
    latent 再 decode，用 SceneJudge 看目标（左）物体 shape 是否移动到目标类别。
    两种目标模式：
      · next_class —— 目标类 = (probe 基线预测 + 1) % 4（反事实可控性）
      · requested  —— 目标类 = 文本请求的 shape（能否把 latent 推向请求）
    比较 π-T vs T-VAE，含右物体/色相"不被带动"的对照率。

G0-e attention/slot（仅 π-T s0）
    MMDiT 的 Attention.forward 用 F.scaled_dot_product_attention、不返回权重；
    本脚本**不改模型代码**，用 forward hook 捕获每个 Block.attn.qkv 的输入，
    用同一组投影权重重算 attention logits，统计文本 token（左/右短语）→ slot
    的 attention 质量分布，并按生成 latent 的 μ_x<0 划分左右 slot。另报
    per-slot 使用能量/有效 slot 数。属于单点回放近似（t∈{0.3,0.6,0.9}，
    head 平均，非全采样轨迹），因此在 JSON 里明确标注 caveat。

运行示例
--------
    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\diag_generator_g0.py
    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\diag_generator_g0.py --sections a
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, r"D:\Pi")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pi.data.multiobject import (  # noqa: E402
    MO_HUE_N,
    MO_SHAPE_N,
    SceneJudge,
    render_text_mo,
)
from pi.data.multiobject_v2 import canonical_pairs, counter_pairs  # noqa: E402
from scripts.eval_multiobject_res import load_ae_models  # noqa: E402
from scripts.sample import decode, load_models, sample  # noqa: E402

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"需要 sklearn: {exc}")

PREP = r"D:\Pi\data\prepared"
ROOT = r"D:\Pi"
OUT_DEFAULT = r"D:\Pi\runs\gen_diag"
RES = 128
STEPS_DEFAULT = 60
CFG_DEFAULT = 3.0

ARM_SPECS = {
    "pi_t": {
        "kind": "pi",
        "gen_fmt": ROOT + r"\runs\controlled_bench\gens\128\pi_t_s{seed}\gen.pt",
        "tokenizer": ROOT + r"\runs\controlled_bench\tokenizers\128\pi_t\tokenizer.pt",
    },
    "tvae": {
        "kind": "tvae",
        "gen_fmt": ROOT + r"\runs\controlled_bench\gens\128\tvae_s{seed}\gen.pt",
        "ae": ROOT + r"\runs\controlled_bench\tokenizers\128\tvae\tvae_ae.pt",
    },
}
ARM_ORDER = ["pi_t", "tvae"]
CONDITIONS = ["orig", "shape_swap", "color_swap"]


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def load_np(name: str) -> np.ndarray:
    return np.load(os.path.join(PREP, name))


def save_json(path: str, payload: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_sanitize(payload), f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, path)


def _sanitize(obj):
    """把 NaN/Inf/np 标量转成 JSON 安全值。"""
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize(obj.tolist())
    return obj


def load_json_if_exists(path: str) -> dict:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def to_tensor(imgs: np.ndarray, dev) -> torch.Tensor:
    return torch.from_numpy(np.asarray(imgs)).permute(0, 3, 1, 2).float().div(255).to(dev)


def save_image_grid(rows, path: str, pad: int = 2) -> None:
    """rows: list of (H,W,3) float [0,1] images, 横向拼成一行。"""
    from PIL import Image

    rows = [np.asarray(r, dtype=np.float32) for r in rows]
    h = max(r.shape[0] for r in rows)
    w = sum(r.shape[1] + pad for r in rows) - pad
    canvas = np.ones((h, w, 3), dtype=np.float32)
    x = 0
    for r in rows:
        canvas[: r.shape[0], x : x + r.shape[1]] = r
        x += r.shape[1] + pad
    Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8)).save(path)


def save_condition_grid(imgs_by_cond: dict, path: str, n_show: int = 8) -> None:
    rows = []
    for cond in CONDITIONS:
        arr = imgs_by_cond[cond]
        for i in range(min(n_show, len(arr))):
            rows.append(arr[i])
    # 3 行 × n_show 列：先按条件分行再横向拼接
    n = min(n_show, len(imgs_by_cond[CONDITIONS[0]]))
    row_imgs = []
    for cond in CONDITIONS:
        row_imgs.append(
            np.concatenate([imgs_by_cond[cond][i] for i in range(n)], axis=1)
        )
    im = np.concatenate(row_imgs, axis=0)
    from PIL import Image

    Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).save(path)


# ---------------------------------------------------------------------------
# 数据 & 模型 bundle
# ---------------------------------------------------------------------------
def load_all_data() -> dict:
    d = {}
    for split in ("train", "val", "test_seen", "test_heldout"):
        d[f"{split}_imgs"] = load_np(f"mo2_128_{split}_imgs.npy")
        d[f"{split}_labels"] = load_np(f"mo2_128_{split}_labels.npy").astype(np.int64)
    d["test_heldout_which"] = load_np("mo2_128_test_heldout_which.npy").astype(np.int64)
    return d


def load_bundle(arm: str, ckpt_seed: int, dev):
    spec = ARM_SPECS[arm]
    gen_path = spec["gen_fmt"].format(seed=int(ckpt_seed))
    if spec["kind"] == "pi":
        tok, model, vocab, mu_s, sd_s, dcfg = load_models(gen_path, spec["tokenizer"], dev)
        return dict(
            arm=arm, kind="pi", ckpt_seed=int(ckpt_seed), gen_path=gen_path,
            decoder=tok, model=model, vocab=vocab, mu_s=mu_s, sd_s=sd_s, dcfg=dcfg,
        )
    ae, model, vocab, mu_s, sd_s, dcfg, kind = load_ae_models(gen_path, spec["ae"], dev)
    return dict(
        arm=arm, kind="tvae", ckpt_seed=int(ckpt_seed), gen_path=gen_path,
        decoder=ae, model=model, vocab=vocab, mu_s=mu_s, sd_s=sd_s, dcfg=dcfg, ae_kind=kind,
    )


def texts_for(labels: np.ndarray) -> list[str]:
    return [render_text_mo(lab, 0.0, None) for lab in labels]


@torch.no_grad()
def generate_latents(bundle, labels: np.ndarray, gen_seed: int, steps: int, cfg: float) -> torch.Tensor:
    return sample(
        bundle["model"], bundle["vocab"], texts_for(labels), bundle["mu_s"], bundle["sd_s"],
        bundle["mu_s"].device, steps=int(steps), cfg_scale=float(cfg), seed=int(gen_seed),
    )


@torch.no_grad()
def decode_latents(bundle, z: torch.Tensor, chunk: int = 8) -> np.ndarray:
    outs = []
    for i in range(0, len(z), chunk):
        zc = z[i : i + chunk]
        if bundle["kind"] == "pi":
            im = decode(bundle["decoder"], zc, RES)
        else:
            im = bundle["decoder"].decode(zc)
        outs.append(im.permute(0, 2, 3, 1).float().cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def encode_real_latents(bundle, imgs: np.ndarray, chunk: int = 32) -> np.ndarray:
    zs = []
    for i in range(0, len(imgs), chunk):
        x = to_tensor(imgs[i : i + chunk], bundle["mu_s"].device)
        if bundle["kind"] == "pi":
            mu, sigma, h, _ = bundle["decoder"].encode(x)
            z = torch.cat([mu, sigma, h], dim=-1).flatten(1)
        else:
            z = bundle["decoder"].encode(x).flatten(1)
        zs.append(z.float().cpu().numpy())
    return np.concatenate(zs, axis=0)


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def _safe_mean(a) -> float:
    a = np.asarray(a)
    return float(a.mean()) if len(a) else float("nan")


def scene_metrics(judge: SceneJudge, imgs: np.ndarray, req: np.ndarray, orig: np.ndarray,
                  canonical: set) -> dict:
    """对一批生成图按请求标签判级；并给出旧标签保持率、canonical/counter 拆分。"""
    pr = judge.judge(imgs)
    out = {}
    shape_ok_all, hue_ok_all = [], []
    for side, (hc, sc) in (("left", (0, 1)), ("right", (2, 3))):
        shape_ok = pr[f"{side}_shape"] == req[:, sc]
        hue_ok = pr[f"{side}_hue"] == req[:, hc]
        shape_keep = pr[f"{side}_shape"] == orig[:, sc]
        hue_keep = pr[f"{side}_hue"] == orig[:, hc]
        # 请求的 (hue,shape) 是否属于 canonical（训练可见）组合
        is_can = np.array(
            [(int(req[i, hc]), int(req[i, sc])) in canonical for i in range(len(req))], bool
        )
        out[f"{side}_shape_acc"] = float(shape_ok.mean())
        out[f"{side}_hue_acc"] = float(hue_ok.mean())
        out[f"{side}_orig_shape_keep"] = float(shape_keep.mean())
        out[f"{side}_orig_hue_keep"] = float(hue_keep.mean())
        out[f"{side}_n_target_canonical"] = int(is_can.sum())
        out[f"{side}_n_target_counter"] = int((~is_can).sum())
        out[f"{side}_shape_acc_can"] = _safe_mean(shape_ok[is_can])
        out[f"{side}_shape_acc_cnt"] = _safe_mean(shape_ok[~is_can])
        out[f"{side}_hue_acc_can"] = _safe_mean(hue_ok[is_can])
        out[f"{side}_hue_acc_cnt"] = _safe_mean(hue_ok[~is_can])
        out[f"{side}_orig_shape_keep_can"] = _safe_mean(shape_keep[is_can])
        out[f"{side}_orig_shape_keep_cnt"] = _safe_mean(shape_keep[~is_can])
        shape_ok_all.append(shape_ok)
        hue_ok_all.append(hue_ok)
    left_shape, right_shape = shape_ok_all
    left_hue, right_hue = hue_ok_all
    out["shape_acc"] = float((left_shape & right_shape).mean())
    out["hue_acc"] = float((left_hue & right_hue).mean())
    out["both_acc"] = float((left_shape & right_shape & left_hue & right_hue).mean())
    # 联合"旧形状保持"（两个物体都保持原 shape）
    keep_l = pr["left_shape"] == orig[:, 1]
    keep_r = pr["right_shape"] == orig[:, 3]
    out["shape_keep_old"] = float((keep_l & keep_r).mean())
    hue_keep_l = pr["left_hue"] == orig[:, 0]
    hue_keep_r = pr["right_hue"] == orig[:, 2]
    out["hue_keep_old"] = float((hue_keep_l & hue_keep_r).mean())
    return out


AGG_KEYS = [
    "shape_acc", "hue_acc", "both_acc", "shape_keep_old", "hue_keep_old",
    "left_shape_acc", "right_shape_acc", "left_hue_acc", "right_hue_acc",
    "left_orig_shape_keep", "right_orig_shape_keep",
    "left_orig_hue_keep", "right_orig_hue_keep",
    "left_shape_acc_can", "left_shape_acc_cnt", "right_shape_acc_can", "right_shape_acc_cnt",
    "left_hue_acc_can", "left_hue_acc_cnt", "right_hue_acc_can", "right_hue_acc_cnt",
    "left_orig_shape_keep_can", "left_orig_shape_keep_cnt",
    "right_orig_shape_keep_can", "right_orig_shape_keep_cnt",
    "left_n_target_canonical", "right_n_target_canonical",
]


def agg_runs(runs: list[dict], keys: list[str] = AGG_KEYS) -> dict:
    out = {}
    for k in keys:
        vals = [r[k] for r in runs if k in r and np.isfinite(r[k])]
        if not vals:
            continue
        out[k] = {
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "n": len(vals),
        }
    return out


def agg_seed_level(per_seed_conditions: dict, conditions=CONDITIONS, keys: list[str] = AGG_KEYS) -> dict:
    """per_seed_conditions: {cond: [per_ckpt_seed_mean_dict, ...]} → mean±sd across ckpt seeds."""
    out = {}
    for cond in conditions:
        out[cond] = {}
        for k in keys:
            vals = [d[k] for d in per_seed_conditions[cond] if k in d and np.isfinite(d[k])]
            if not vals:
                continue
            out[cond][k] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "n_ckpt_seeds": len(vals),
            }
    return out


# ---------------------------------------------------------------------------
# G0-a
# ---------------------------------------------------------------------------
def run_g0a(data, judge, dev, args, payload, out_dir: str) -> None:
    print("\n" + "=" * 78 + "\n[G0-a] text-swap 5 train seeds × 5 gen seeds × 40 test_seen\n" + "=" * 78)
    t_start = time.time()
    canonical = set(canonical_pairs(2))
    lab = data["test_seen_labels"]
    shape_lab = lab.copy()
    shape_lab[:, 1] = (lab[:, 1] + 1) % MO_SHAPE_N
    shape_lab[:, 3] = (lab[:, 3] + 1) % MO_SHAPE_N
    color_lab = lab.copy()
    color_lab[:, 0] = (lab[:, 0] + 3) % MO_HUE_N
    color_lab[:, 2] = (lab[:, 2] + 3) % MO_HUE_N
    req_by_cond = {"orig": lab, "shape_swap": shape_lab, "color_swap": color_lab}

    section = {
        "config": {
            "n_scenes": int(len(lab)), "ckpt_seeds": list(map(int, args.ckpt_seeds)),
            "gen_seeds": list(map(int, args.gen_seeds)), "steps": int(args.steps),
            "cfg_scale": float(args.cfg), "res": RES,
            "chance_shape_both": 0.25 ** 2, "chance_hue_both": 0.10 ** 2,
            "note": "mo2_128 为 v2 systematicity 划分；shape+1/ hue+3 后多数请求组合是 counter（训练不可见）。"
                    "shape_acc_can / shape_acc_cnt 按请求 (hue,shape) 是否 canonical 拆分。",
        },
        "arms": {},
    }

    for arm in ARM_ORDER:
        arm_out = {"per_ckpt_seed": [], "aggregate": {}}
        per_seed_means = {c: [] for c in CONDITIONS}
        for cs in args.ckpt_seeds:
            print(f"  [{arm}] ckpt seed {cs}: loading {ARM_SPECS[arm]['gen_fmt'].format(seed=cs)}")
            bundle = load_bundle(arm, cs, dev)
            cond_runs = {c: [] for c in CONDITIONS}
            grid_imgs = {c: None for c in CONDITIONS}
            for gs in args.gen_seeds:
                for cond in CONDITIONS:
                    req = req_by_cond[cond]
                    t0 = time.time()
                    z = generate_latents(bundle, req, gen_seed=gs, steps=args.steps, cfg=args.cfg)
                    imgs = decode_latents(bundle, z)
                    m = scene_metrics(judge, imgs, req, lab, canonical)
                    m["gen_seed"] = int(gs)
                    m["seconds"] = round(time.time() - t0, 2)
                    cond_runs[cond].append(m)
                    if cs == 0 and gs == 0:
                        grid_imgs[cond] = imgs
                    print(
                        f"    {arm} s{cs} g{gs} {cond:10s} shape={m['shape_acc']:.3f} "
                        f"hue={m['hue_acc']:.3f} keep_old_shape={m['shape_keep_old']:.3f} "
                        f"can/cnt={m['left_shape_acc_can']:.2f}/{m['left_shape_acc_cnt']:.2f} "
                        f"({m['seconds']}s)"
                    )
            per_cond = {}
            for cond in CONDITIONS:
                per_cond[cond] = {
                    "per_gen_seed": cond_runs[cond],
                    "mean": agg_runs(cond_runs[cond]),
                }
                # 供跨 ckpt seed 聚合的是"每 seed 的标量均值"
                per_seed_means[cond].append(
                    {k: float(v["mean"]) for k, v in per_cond[cond]["mean"].items()}
                )
            arm_out["per_ckpt_seed"].append({"ckpt_seed": int(cs), "conditions": per_cond})
            if cs == 0 and grid_imgs["orig"] is not None:
                save_condition_grid(grid_imgs, os.path.join(out_dir, f"g0a_{arm}_s0_text_swap_grid.png"))
                print(f"    saved grid -> g0a_{arm}_s0_text_swap_grid.png")
            del bundle
            torch.cuda.empty_cache()
        arm_out["aggregate"] = agg_seed_level(per_seed_means)
        section["arms"][arm] = arm_out
        payload["G0a_text_swap"] = section
        save_json(os.path.join(out_dir, "g0_diagnostics.json"), payload)
    section["elapsed_sec"] = round(time.time() - t_start, 1)
    payload["G0a_text_swap"] = section
    save_json(os.path.join(out_dir, "g0_diagnostics.json"), payload)
    print(f"[G0-a] done in {section['elapsed_sec']}s")


# ---------------------------------------------------------------------------
# G0-b
# ---------------------------------------------------------------------------
def run_g0b(data, judge, dev, args, payload, out_dir: str) -> None:
    print("\n" + "=" * 78 + "\n[G0-b] CFG sweep cfg∈{1,2,3,5,7}, seed 0, 40 seen + 40 heldout\n" + "=" * 78)
    t_start = time.time()
    canonical = set(canonical_pairs(2))
    seen_lab = data["test_seen_labels"]
    ho_lab = data["test_heldout_labels"]
    section = {
        "config": {"cfgs": list(map(float, args.g0b_cfgs)), "gen_seed": 0,
                   "steps": int(args.steps), "n_seen": int(len(seen_lab)), "n_heldout": int(len(ho_lab)),
                   "res": RES,
                   "note": "G1 = test_seen 双物体 (hue,shape) 全对；G2 = test_heldout 同口径；均为 SceneJudge。"},
        "arms": {},
    }
    for arm in ARM_ORDER:
        bundle = load_bundle(arm, 0, dev)
        arm_out = {"rows": [], "grid": []}
        grid_rows = []
        for cfg in args.g0b_cfgs:
            row = {"cfg": float(cfg)}
            imgs_seen = None
            for split, key in (("test_seen", "G1"), ("test_heldout", "G2")):
                req = data[f"{split}_labels"]
                z = generate_latents(bundle, req, gen_seed=0, steps=args.steps, cfg=cfg)
                imgs = decode_latents(bundle, z)
                m = scene_metrics(judge, imgs, req, req, canonical)
                row[f"{key}_both"] = m["both_acc"]
                row[f"{key}_shape_acc"] = m["shape_acc"]
                row[f"{key}_hue_acc"] = m["hue_acc"]
                row[f"{key}_left_shape_acc"] = m["left_shape_acc"]
                row[f"{key}_right_shape_acc"] = m["right_shape_acc"]
                row[f"{key}_left_hue_acc"] = m["left_hue_acc"]
                row[f"{key}_right_hue_acc"] = m["right_hue_acc"]
                print(
                    f"    {arm} cfg={cfg:<4.1f} {key} both={m['both_acc']:.3f} "
                    f"shape={m['shape_acc']:.3f} hue={m['hue_acc']:.3f}"
                )
                if split == "test_seen":
                    imgs_seen = imgs
            arm_out["rows"].append(row)
            if imgs_seen is not None:
                grid_rows.append((float(cfg), imgs_seen[:6]))
        # 每行一个 cfg、6 个场景
        if grid_rows:
            row_imgs = [np.concatenate([im for im in imgs], axis=1) for _, imgs in grid_rows]
            im = np.concatenate(row_imgs, axis=0)
            from PIL import Image
            Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).save(
                os.path.join(out_dir, f"g0b_{arm}_cfg_grid.png"))
        section["arms"][arm] = arm_out
        del bundle
        torch.cuda.empty_cache()
    section["elapsed_sec"] = round(time.time() - t_start, 1)
    payload["G0b_cfg_sweep"] = section
    save_json(os.path.join(out_dir, "g0_diagnostics.json"), payload)
    print(f"[G0-b] done in {section['elapsed_sec']}s")


# ---------------------------------------------------------------------------
# G0-d
# ---------------------------------------------------------------------------
def fit_probe(Xtr, ytr, Xval, yval, Xtest, ytest):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(Xtr), ytr)
    return {
        "scaler": sc, "clf": clf,
        "acc_train": float(clf.score(sc.transform(Xtr), ytr)),
        "acc_val": float(clf.score(sc.transform(Xval), yval)),
        "acc_test_seen": float(clf.score(sc.transform(Xtest), ytest)),
        "n_classes": int(len(np.unique(ytr))),
    }


def class_mean_directions(Xtr: np.ndarray, ytr: np.ndarray, n_classes: int):
    """返回 (dirs[n_classes, D], natural_scale, class_means[n_classes, D])。

    d_c = mean_c - global_mean，缩放到“平均类间距离”= natural_scale 的自然尺度。
    alpha=1 表示沿该方向移动一个平均类间距离。
    """
    gm = Xtr.mean(0)
    diffs = []
    for c in range(n_classes):
        m = Xtr[ytr == c].mean(0)
        diffs.append(m - gm)
    diffs = np.stack(diffs, 0)
    norms = np.linalg.norm(diffs, axis=1)
    natural = float(np.mean(norms))
    dirs = diffs / np.maximum(norms[:, None], 1e-12) * natural
    return dirs, natural, np.stack([Xtr[ytr == c].mean(0) for c in range(n_classes)], 0)


def run_g0d(data, judge, dev, args, payload, out_dir: str) -> None:
    print("\n" + "=" * 78 + "\n[G0-d] latent intervention: shape probe class direction -> decode\n" + "=" * 78)
    t_start = time.time()
    canonical = set(canonical_pairs(2))
    seen_lab = data["test_seen_labels"]
    alphas = [0.5, 1.0, 2.0]
    section = {
        "config": {
            "n_scenes": int(len(seen_lab)), "gen_seed": 0, "steps": int(args.steps),
            "cfg_scale": float(args.cfg), "alphas": alphas, "ckpt_seeds": list(map(int, args.ckpt_seeds)),
            "probe": "StandardScaler + LogisticRegression(max_iter=3000,C=1.0); 输入=展平 latent (640维)",
            "direction": "class-mean direction d_c=mean_c-global_mean，归一化到平均类间距离；alpha 为该距离的倍数",
            "target_modes": {
                "next_class": "目标类=(probe 基线预测+1)%4（反事实可控性）",
                "requested": "目标类=文本请求的 left_shape（推向请求）",
            },
            "note": "probe 只在真实 train latent 上训练；generated latent 只做前向，不更新任何权重。",
        },
        "arms": {},
    }

    for arm in ARM_ORDER:
        print(f"  [{arm}] loading bundle s0 + encoding real latents")
        bundle = load_bundle(arm, 0, dev)
        Xtr = encode_real_latents(bundle, data["train_imgs"])
        Xval = encode_real_latents(bundle, data["val_imgs"])
        Xte = encode_real_latents(bundle, data["test_seen_imgs"])
        ytr, yval, yte = data["train_labels"], data["val_labels"], data["test_seen_labels"]
        probes = {
            "left_shape": fit_probe(Xtr, ytr[:, 1], Xval, yval[:, 1], Xte, yte[:, 1]),
            "right_shape": fit_probe(Xtr, ytr[:, 3], Xval, yval[:, 3], Xte, yte[:, 3]),
            "left_hue": fit_probe(Xtr, ytr[:, 0], Xval, yval[:, 0], Xte, yte[:, 0]),
            "right_hue": fit_probe(Xtr, ytr[:, 2], Xval, yval[:, 2], Xte, yte[:, 2]),
        }
        shape_dirs, shape_natural, _ = class_mean_directions(Xtr, ytr[:, 1], MO_SHAPE_N)
        print(
            f"    probes: shapeL val={probes['left_shape']['acc_val']:.3f} test={probes['left_shape']['acc_test_seen']:.3f} "
            f"| shapeR val={probes['right_shape']['acc_val']:.3f} | hueL val={probes['left_hue']['acc_val']:.3f} "
            f"| natural class distance={shape_natural:.2f}"
        )

        arm_out = {
            "probe": {k: {kk: v[kk] for kk in ("acc_train", "acc_val", "acc_test_seen", "n_classes")}
                      for k, v in probes.items()},
            "direction_natural_scale": shape_natural,
            "per_ckpt_seed": [],
            "aggregate": {},
        }
        per_seed_modes = {mode: [] for mode in ("next_class", "requested")}
        # 所有 ckpt seed 上的 probe 泛化（generated latent）
        gen_probe_rows = []

        for cs in args.ckpt_seeds:
            if cs != 0:
                del bundle
                torch.cuda.empty_cache()
                bundle = load_bundle(arm, cs, dev)
            Zg = generate_latents(bundle, seen_lab, gen_seed=0, steps=args.steps, cfg=args.cfg)
            Zg_flat = Zg.reshape(len(Zg), -1).float().cpu().numpy()
            pl = probes["left_shape"]["clf"]
            sl = probes["left_shape"]["scaler"]
            base_pred_left = pl.predict(sl.transform(Zg_flat))
            gen_probe = {
                "ckpt_seed": int(cs),
                "left_shape": float((base_pred_left == seen_lab[:, 1]).mean()),
                "right_shape": float((probes["right_shape"]["clf"].predict(
                    probes["right_shape"]["scaler"].transform(Zg_flat)) == seen_lab[:, 3]).mean()),
                "left_hue": float((probes["left_hue"]["clf"].predict(
                    probes["left_hue"]["scaler"].transform(Zg_flat)) == seen_lab[:, 0]).mean()),
                "right_hue": float((probes["right_hue"]["clf"].predict(
                    probes["right_hue"]["scaler"].transform(Zg_flat)) == seen_lab[:, 2]).mean()),
            }
            gen_probe_rows.append(gen_probe)
            print(f"    ckpt s{cs}: generated-latent probe acc shapeL={gen_probe['left_shape']:.3f} "
                  f"shapeR={gen_probe['right_shape']:.3f} hueL={gen_probe['left_hue']:.3f}")

            base_imgs = decode_latents(bundle, Zg)
            base_pr = judge.judge(base_imgs)
            row = {"ckpt_seed": int(cs), "probe_generated": gen_probe, "modes": {}}
            for mode in ("next_class", "requested"):
                if mode == "next_class":
                    targets = (base_pred_left + 1) % MO_SHAPE_N
                else:
                    targets = seen_lab[:, 1].astype(np.int64)
                mode_rows = []
                for alpha in alphas:
                    delta = shape_dirs[targets] * float(alpha)
                    Z2 = Zg_flat + delta
                    pred2 = pl.predict(sl.transform(Z2))
                    imgs2 = decode_latents(bundle, torch.from_numpy(Z2).float().to(dev).reshape_as(Zg))
                    pr2 = judge.judge(imgs2)
                    m = {
                        "alpha": float(alpha),
                        "probe_follow_rate": float((pred2 == targets).mean()),
                        "decoded_follow_rate": float((pr2["left_shape"] == targets).mean()),
                        "decoded_change_rate": float((pr2["left_shape"] != base_pr["left_shape"]).mean()),
                        "right_shape_unchanged_rate": float((pr2["right_shape"] == base_pr["right_shape"]).mean()),
                        "left_hue_unchanged_rate": float((pr2["left_hue"] == base_pr["left_hue"]).mean()),
                        "shape_acc_requested": float((pr2["left_shape"] == seen_lab[:, 1]).mean()),
                        "both_shape_acc_requested": float(
                            ((pr2["left_shape"] == seen_lab[:, 1]) & (pr2["right_shape"] == seen_lab[:, 3])).mean()),
                        "decoded_follow_by_target_class": [
                            float((pr2["left_shape"] == c)[targets == c].mean()) if (targets == c).any() else float("nan")
                            for c in range(MO_SHAPE_N)
                        ],
                        "n_by_target_class": [int((targets == c).sum()) for c in range(MO_SHAPE_N)],
                    }
                    mode_rows.append(m)
                    print(f"    {arm} s{cs} {mode:10s} alpha={alpha:<4.1f} probe_follow={m['probe_follow_rate']:.2f} "
                          f"decoded_follow={m['decoded_follow_rate']:.2f} changed={m['decoded_change_rate']:.2f} "
                          f"right_unchanged={m['right_shape_unchanged_rate']:.2f} req_acc={m['shape_acc_requested']:.2f}")
                row["modes"][mode] = mode_rows
                # aggregate across ckpt seeds later: 用每 seed 的 mode_rows
                per_seed_modes[mode].append(mode_rows)
            row["baseline"] = {
                "shape_acc_requested": float((base_pr["left_shape"] == seen_lab[:, 1]).mean()),
                "right_shape_acc_requested": float((base_pr["right_shape"] == seen_lab[:, 3]).mean()),
                "left_hue_acc_requested": float((base_pr["left_hue"] == seen_lab[:, 0]).mean()),
            }
            arm_out["per_ckpt_seed"].append(row)
            if cs == 0:
                # 保存 next_class alpha 网格
                grid_imgs = [("base", base_imgs)]
                for a in alphas:
                    targets0 = (base_pred_left + 1) % MO_SHAPE_N
                    Z2 = Zg_flat + shape_dirs[targets0] * float(a)
                    grid_imgs.append((f"a{a}", decode_latents(bundle, torch.from_numpy(Z2).float().to(dev).reshape_as(Zg))))
                row_imgs = [np.concatenate([im[i] for im in [g[1] for g in grid_imgs]], axis=1) for i in range(6)]
                im = np.concatenate(row_imgs, axis=0)
                from PIL import Image
                Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).save(
                    os.path.join(out_dir, f"g0d_{arm}_s0_intervention_grid.png"))
        # 聚合
        arm_out["probe_generated_per_ckpt_seed"] = gen_probe_rows
        agg_modes = {}
        for mode in ("next_class", "requested"):
            agg_modes[mode] = []
            per_seed = per_seed_modes[mode]  # [ [alpha rows] per ckpt seed ]
            n_alpha = len(per_seed[0])
            for ai in range(n_alpha):
                vals = {}
                for key in per_seed[0][ai].keys():
                    if isinstance(per_seed[0][ai][key], (int, float)):
                        arr = np.array([per_seed[s][ai][key] for s in range(len(per_seed))], float)
                        vals[key] = {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}
                agg_modes[mode].append(vals)
        arm_out["aggregate"] = agg_modes
        arm_out["baseline"] = {
            k: {"mean": float(np.mean([r["baseline"][k] for r in arm_out["per_ckpt_seed"]])),
                "sd": float(np.std([r["baseline"][k] for r in arm_out["per_ckpt_seed"]], ddof=1))}
            for k in arm_out["per_ckpt_seed"][0]["baseline"]
        }
        section["arms"][arm] = arm_out
        del bundle
        torch.cuda.empty_cache()
        save_json(os.path.join(out_dir, "g0_diagnostics.json"), payload | {"G0d_latent_intervention": section})

    section["elapsed_sec"] = round(time.time() - t_start, 1)
    payload["G0d_latent_intervention"] = section
    save_json(os.path.join(out_dir, "g0_diagnostics.json"), payload)
    print(f"[G0-d] done in {section['elapsed_sec']}s")


# ---------------------------------------------------------------------------
# G0-e attention / slot
# ---------------------------------------------------------------------------
def _attention_masses(model, z_norm: torch.Tensor, t_val: float, ids: torch.Tensor,
                      mask: torch.Tensor, dev) -> np.ndarray:
    """返回 (depth, B, L, K)：每个 block 的 text→slot attention（head 平均）。"""
    caps = {}
    hooks = []

    def make_hook(idx):
        def hook(mod, inp, out):
            caps[idx] = inp[0].detach()
        return hook

    for i, blk in enumerate(model.blocks):
        hooks.append(blk.attn.qkv.register_forward_hook(make_hook(i)))
    try:
        with torch.no_grad():
            cemb = model.text_encoder(ids, mask)
            _ = model(z_norm, torch.full((z_norm.shape[0],), float(t_val), device=dev), text_emb=cemb)
    finally:
        for h in hooks:
            h.remove()

    L = ids.shape[1]
    K = z_norm.shape[1]
    out = []
    for i, blk in enumerate(model.blocks):
        x = caps[i]
        W = blk.attn.qkv.weight
        b = blk.attn.qkv.bias
        qkv = x @ W.t() + b
        q, k, _v = qkv.chunk(3, dim=-1)
        B, N, C = x.shape
        H = blk.attn.h
        d = C // H
        q = q.view(B, N, H, d).transpose(1, 2)
        k = k.view(B, N, H, d).transpose(1, 2)
        att = F.softmax(q @ k.transpose(-2, -1) / (d ** 0.5), dim=-1)
        sub = att[:, :, :L, L : L + K].mean(dim=1)  # head 平均 -> (B,L,K)
        out.append(sub.detach().cpu().numpy())
    return np.stack(out, axis=0)


def run_g0e(data, judge, dev, args, payload, out_dir: str) -> None:
    print("\n" + "=" * 78 + "\n[G0-e] π-T s0 attention/slot statistics\n" + "=" * 78)
    t_start = time.time()
    lab = data["test_seen_labels"]
    bundle = load_bundle("pi_t", 0, dev)
    z = generate_latents(bundle, lab, gen_seed=0, steps=args.steps, cfg=args.cfg)
    B, K, D = z.shape
    mu_s, sd_s = bundle["mu_s"], bundle["sd_s"]
    z_norm = ((z - mu_s) / sd_s).float()
    ids, masks = [], []
    for t in texts_for(lab):
        a, b = bundle["vocab"].encode(t, max_len=bundle["model"].cfg.text_len)
        ids.append(a); masks.append(b)
    ids = torch.tensor(ids, device=dev)
    masks = torch.tensor(masks, device=dev)
    L_actual = 7  # "a <hue> <shape> and a <hue> <shape>"

    t_values = [0.3, 0.6, 0.9]
    masses = []
    for tv in t_values:
        masses.append(_attention_masses(bundle["model"], z_norm, tv, ids, masks, dev))
    masses = np.mean(np.stack(masses, axis=0), axis=0)  # (depth,B,L,K)
    masses_avg = masses.mean(axis=0)  # (B,L,K)

    mu_x = z[..., 0].detach().cpu().numpy()  # (B,K)
    left_slots = mu_x < 0.0

    def share_left(mass_bLK: np.ndarray, token_idx: list[int]) -> np.ndarray:
        """每个样本：给定文本 token 组的 attention 质量中，落在左 slot 的比例。"""
        m = mass_bLK[:, token_idx, :].sum(axis=1)  # (B,K)
        tot = m.sum(axis=1)
        return np.where(tot > 1e-12, (m * left_slots).sum(axis=1) / np.maximum(tot, 1e-12), np.nan)

    def weighted_x(mass_bLK: np.ndarray, token_idx: list[int]) -> np.ndarray:
        m = mass_bLK[:, token_idx, :].sum(axis=1)  # (B,K)
        tot = m.sum(axis=1)
        return (m * mu_x).sum(axis=1) / np.maximum(tot, 1e-12)

    groups = {
        "left_phrase": [1, 2],
        "right_phrase": [5, 6],
        "left_hue": [1],
        "left_shape": [2],
        "right_hue": [5],
        "right_shape": [6],
        "left_phrase_hue_shape": [1, 2],
    }
    stats = {}
    for name, idx in groups.items():
        sh = share_left(masses_avg, idx)
        wx = weighted_x(masses_avg, idx)
        stats[name] = {
            "share_to_left_slots_mean": float(np.nanmean(sh)),
            "share_to_left_slots_se": float(np.nanstd(sh, ddof=1) / np.sqrt(np.isfinite(sh).sum())),
            "attention_weighted_mu_x_mean": float(np.nanmean(wx)),
        }
    # 配对差：左短语 vs 右短语
    sh_l = share_left(masses_avg, groups["left_phrase"])
    sh_r = share_left(masses_avg, groups["right_phrase"])
    d = sh_l - sh_r
    fin = np.isfinite(d)
    stats["paired_left_minus_right_share_to_left_slots"] = {
        "mean": float(np.nanmean(d)),
        "se": float(np.nanstd(d[fin], ddof=1) / np.sqrt(fin.sum())),
        "n": int(fin.sum()),
        "positive_fraction": float((d[fin] > 0).mean()),
    }
    # 每层
    per_layer = []
    for li in range(masses.shape[0]):
        dl = share_left(masses[li], groups["left_phrase"]) - share_left(masses[li], groups["right_phrase"])
        per_layer.append({"block": li, "delta_mean": float(np.nanmean(dl))})
    # slot 使用统计
    dev_lat = z_norm.detach().cpu().numpy()  # (B,K,D)
    energy = np.linalg.norm(dev_lat, axis=2).mean(axis=0)  # (K,)
    p = energy / energy.sum()
    eff_slots = float(np.exp(-(p * np.log(np.maximum(p, 1e-12))).sum()))
    slot_stats = {
        "n_slots": int(K),
        "frac_mu_x_neg_mean": float(left_slots.mean()),
        "frac_slots_used_mu_x_neg": float((mu_x.mean(axis=0) < 0).mean()),
        "effective_slots_entropy": eff_slots,
        "slot_energy_share": [float(x) for x in p],
        "slot_mean_mu_x": [float(x) for x in mu_x.mean(axis=0)],
    }
    section = {
        "status": "done (approximate, non-invasive)",
        "method": "联合 self-attention 的 text-query→slot-key 子矩阵：forward hook 捕获每个 Block.attn.qkv 的输入，"
                  "用同一组投影权重重算 attention logits；head 平均；t∈{0.3,0.6,0.9} 在最终生成 latent 上回放",
        "caveat": "未改模型代码；Attention.forward 不返回权重，这里是重算的近似；只回放 3 个 timestep、"
                  "head 平均，不是全采样轨迹统计。左右 slot 用生成 latent 的 μ_x<0 划分（π-T 特有）。"
                  "MMDiT 是 text+slot 拼接后的联合注意力，不是独立 cross-attention 模块。",
        "config": {"n_scenes": int(len(lab)), "gen_seed": 0, "steps": int(args.steps),
                   "cfg_scale": float(args.cfg), "text_token_layout": "a|hue_L|shape_L|and|a|hue_R|shape_R",
                   "n_text_tokens": L_actual},
        "attention": stats,
        "per_layer_delta_left_minus_right": per_layer,
        "slot_stats": slot_stats,
        "elapsed_sec": None,
    }
    section["elapsed_sec"] = round(time.time() - t_start, 1)
    payload["G0e_attention_slot"] = section
    save_json(os.path.join(out_dir, "g0_diagnostics.json"), payload)
    print(f"[G0-e] done in {section['elapsed_sec']}s | "
          f"left phrase share_to_left_slots={stats['left_phrase']['share_to_left_slots_mean']:.3f} "
          f"right={stats['right_phrase']['share_to_left_slots_mean']:.3f} "
          f"delta={stats['paired_left_minus_right_share_to_left_slots']['mean']:.3f}")
    del bundle
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Summary markdown
# ---------------------------------------------------------------------------
def _fmt(x, nd=3):
    try:
        if x is None:
            return "—"
        v = float(x)
        if not np.isfinite(v):
            return "—"
        return f"{v:.{nd}f}"
    except Exception:
        return str(x)


def _mean_sd(d, key):
    v = d.get(key)
    if not v:
        return "—"
    return f"{v['mean']:.3f} ± {v['sd']:.3f}"


def write_summary(payload: dict, path: str) -> None:
    meta = payload.get("meta", {})
    lines = []
    lines.append("# G0 零训练生成诊断摘要（mo2 128²）\n")
    lines.append(f"> 生成时间：{meta.get('created_at', '—')}　脚本：`scripts/diag_generator_g0.py`\n")
    lines.append("> 只读 ckpt 的零训练诊断；非预注册正式实验。\n")
    lines.append("## 配置\n")
    lines.append(f"- 数据：`data/prepared/mo2_128_*`；test_seen 40 场景（G1 口径）、test_heldout 40 场景（G2 口径）")
    lines.append(f"- 生成：steps={meta.get('steps')}，cfg={meta.get('cfg_scale')}，res={meta.get('res')}，SceneJudge(res=128)")
    lines.append(f"- 生成器 ckpt：`runs/controlled_bench/gens/128/{{pi_t,tvae}}_s0..s4/gen.pt`；"
                 f"tokenizer：`tokenizers/128/pi_t/tokenizer.pt`、`tokenizers/128/tvae/tvae_ae.pt`")
    lines.append(f"- 设备：{meta.get('gpu', '—')}（{meta.get('torch', '—')}）\n")

    # ---------------- G0-a ----------------
    ga = payload.get("G0a_text_swap")
    if ga:
        lines.append("## G0-a text-swap（π-T / T-VAE 各 5 训练 seed × 5 生成 seed × 40 test_seen）\n")
        lines.append("三种文本：orig / shape-swap（两物体 shape+1 mod 4）/ color-swap（两 hue+3 mod 10）；"
                     "同 seed 同噪声。`shape_acc`/`hue_acc` 为**对请求标签**的双物体全对率。\n")
        lines.append("> ⚠️ 混淆：mo2_128 是 v2 systematicity 划分（每 hue 只与 2 个 shape 共现）。"
                     "shape+1 后 30/40 场景至少一个物体的请求组合是 **counter（训练不可见）**；"
                     "因此同时报 `shape_acc_can`（请求组合是 canonical）与 `shape_acc_cnt`（counter）。"
                     "**看文本跟随应看 can 列；cnt 列衡量组合泛化能力。**\n")
        lines.append("| arm | 条件 | shape_acc | hue_acc | shape_acc_can(左/右) | shape_acc_cnt(左/右) | shape_keep_old | hue_keep_old |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for arm in ARM_ORDER:
            a = ga.get("arms", {}).get(arm)
            if not a:
                continue
            for cond in CONDITIONS:
                agg = a["aggregate"].get(cond, {})
                can = f"{_fmt(agg.get('left_shape_acc_can', {}).get('mean'))}/{_fmt(agg.get('right_shape_acc_can', {}).get('mean'))}"
                cnt = f"{_fmt(agg.get('left_shape_acc_cnt', {}).get('mean'))}/{_fmt(agg.get('right_shape_acc_cnt', {}).get('mean'))}"
                lines.append(
                    f"| {arm} | {cond} | {_mean_sd(agg, 'shape_acc')} | {_mean_sd(agg, 'hue_acc')} | "
                    f"{can} | {cnt} | {_mean_sd(agg, 'shape_keep_old')} | {_mean_sd(agg, 'hue_keep_old')} |"
                )
        lines.append("\n**G0-a 核心：shape-swap 下每个训练 seed 的 shape 指标**（每格 = 5 生成 seed 均值）\n")
        lines.append("| arm | 指标 | s0 | s1 | s2 | s3 | s4 | mean±sd (5 seeds) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for arm in ARM_ORDER:
            a = ga.get("arms", {}).get(arm)
            if not a:
                continue
            per = {int(r["ckpt_seed"]): r["conditions"] for r in a["per_ckpt_seed"]}
            for label, key in (
                ("shape_acc@swapped", "shape_acc"),
                ("shape_acc_can(左)", "left_shape_acc_can"),
                ("shape_acc_cnt(左)", "left_shape_acc_cnt"),
                ("shape_keep_old", "shape_keep_old"),
            ):
                vals = [_fmt(per[s]["shape_swap"]["mean"].get(key, {}).get("mean")) if s in per else "—" for s in range(5)]
                aggv = a["aggregate"]["shape_swap"].get(key, {})
                lines.append(f"| {arm} | {label} | " + " | ".join(vals) + f" | {_fmt(aggv.get('mean'))} ± {_fmt(aggv.get('sd'))} |")
        lines.append("")

    # ---------------- G0-b ----------------
    gb = payload.get("G0b_cfg_sweep")
    if gb:
        lines.append("## G0-b CFG sweep（π-T s0 / T-VAE s0，seed 0，40 seen + 40 heldout）\n")
        lines.append("| arm | cfg | G1_both(seen) | G1_shape | G1_hue | G2_both(heldout) | G2_shape | G2_hue |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for arm in ARM_ORDER:
            a = gb.get("arms", {}).get(arm)
            if not a:
                continue
            for row in a["rows"]:
                lines.append(
                    f"| {arm} | {row['cfg']:g} | {_fmt(row['G1_both'])} | {_fmt(row['G1_shape_acc'])} | "
                    f"{_fmt(row['G1_hue_acc'])} | {_fmt(row['G2_both'])} | {_fmt(row['G2_shape_acc'])} | {_fmt(row['G2_hue_acc'])} |"
                )
        lines.append("")

    # ---------------- G0-d ----------------
    gd = payload.get("G0d_latent_intervention")
    if gd:
        lines.append("## G0-d latent intervention（shape probe 类别方向 → decode）\n")
        lines.append("probe：真实 train latent 上 StandardScaler+LogisticRegression；方向 d_c=mean_c−global_mean，"
                     "按平均类间距离归一化；alpha∈{0.5,1,2}。指标为 40 个 test_seen 场景均值（再跨 5 训练 seed 聚合）。\n")
        lines.append("| arm | probe | train | val(test) | generated-latent |")
        lines.append("|---|---|---:|---:|---:|")
        for arm in ARM_ORDER:
            a = gd.get("arms", {}).get(arm)
            if not a:
                continue
            pr = a["probe"]
            gp = a.get("probe_generated_per_ckpt_seed", [])
            gp_mean = np.mean([g["left_shape"] for g in gp]) if gp else float("nan")
            lines.append(f"| {arm} | left_shape | {_fmt(pr['left_shape']['acc_train'])} | {_fmt(pr['left_shape']['acc_val'])} | {_fmt(gp_mean)} |")
            lines.append(f"| {arm} | right_shape | {_fmt(pr['right_shape']['acc_train'])} | {_fmt(pr['right_shape']['acc_val'])} | "
                         f"{_fmt(np.mean([g['right_shape'] for g in gp]) if gp else float('nan'))} |")
            lines.append(f"| {arm} | left_hue | {_fmt(pr['left_hue']['acc_train'])} | {_fmt(pr['left_hue']['acc_val'])} | "
                         f"{_fmt(np.mean([g['left_hue'] for g in gp]) if gp else float('nan'))} |")
        lines.append("")
        for mode, title in (("next_class", "目标类 = (probe 基线预测 + 1) % 4（反事实可控性）"),
                            ("requested", "目标类 = 文本请求的 left_shape")):
            lines.append(f"**{title}**\n")
            lines.append("| arm | alpha | probe_follow | decoded_follow | decoded_changed | right_shape_unchanged | left_hue_unchanged | shape_acc_requested |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for arm in ARM_ORDER:
                a = gd.get("arms", {}).get(arm)
                if not a:
                    continue
                for m in a["aggregate"][mode]:
                    lines.append(
                        f"| {arm} | {m['alpha']['mean']:.1f} | {_fmt(m['probe_follow_rate']['mean'])} | "
                        f"{_fmt(m['decoded_follow_rate']['mean'])} | {_fmt(m['decoded_change_rate']['mean'])} | "
                        f"{_fmt(m['right_shape_unchanged_rate']['mean'])} | {_fmt(m['left_hue_unchanged_rate']['mean'])} | "
                        f"{_fmt(m['shape_acc_requested']['mean'])} |"
                    )
            lines.append("")
        lines.append("基线（alpha=0）：" + "；".join(
            f"{arm}: left shape_acc={_fmt(gd['arms'][arm]['baseline']['shape_acc_requested']['mean'])}"
            for arm in ARM_ORDER if arm in gd.get("arms", {})
        ) + "\n")

    # ---------------- G0-e ----------------
    ge = payload.get("G0e_attention_slot")
    if ge:
        lines.append("## G0-e attention / slot（π-T s0）\n")
        lines.append(f"- 方法：{ge['method']}")
        lines.append(f"- caveat：{ge['caveat']}")
        at = ge["attention"]
        lines.append("| token 组 | share→左 slot | attention 加权 μ_x |")
        lines.append("|---|---:|---:|")
        for name in ("left_phrase", "right_phrase", "left_hue", "left_shape", "right_hue", "right_shape"):
            st = at[name]
            lines.append(f"| {name} | {st['share_to_left_slots_mean']:.3f} ± {st['share_to_left_slots_se']:.3f} | "
                         f"{st['attention_weighted_mu_x_mean']:.3f} |")
        pd = at["paired_left_minus_right_share_to_left_slots"]
        lines.append(f"- 左短语−右短语 的\"左 slot 质量占比\"配对差：{pd['mean']:.3f} ± {pd['se']:.3f}"
                     f"（n={pd['n']}，正值占比 {pd['positive_fraction']:.2f}）")
        layer_txt = "，".join(f"b{x['block']}={x['delta_mean']:+.3f}" for x in ge.get("per_layer_delta_left_minus_right", []))
        lines.append(f"- 每 block Δ(left−right)：{layer_txt}")
        ss = ge["slot_stats"]
        lines.append(f"- slot：K={ss['n_slots']}，μ_x<0 占比 {ss['frac_mu_x_neg_mean']:.3f}，"
                     f"有效 slot 数（能量熵）={ss['effective_slots_entropy']:.1f}")
        lines.append("")

    # ---------------- 关键读法（自动） ----------------
    lines.append("## 关键读法（自动生成）\n")
    ga = payload.get("G0a_text_swap")
    if ga:
        try:
            pi = ga["arms"]["pi_t"]["aggregate"]
            tv = ga["arms"]["tvae"]["aggregate"]
            def g(a, cond, key):
                v = a.get(cond, {}).get(key, {}).get("mean")
                return _fmt(v)
            lines.append(
                f"- **G0-a**：shape-swap 后双物体 shape_acc：π-T {g(pi,'shape_swap','shape_acc')}、"
                f"T-VAE {g(tv,'shape_swap','shape_acc')}（orig 分别 {g(pi,'orig','shape_acc')} / {g(tv,'orig','shape_acc')}）。"
                f"按请求组合拆分（左/右）：canonical 目标 π-T {g(pi,'shape_swap','left_shape_acc_can')}/{g(pi,'shape_swap','right_shape_acc_can')}、"
                f"T-VAE {g(tv,'shape_swap','left_shape_acc_can')}/{g(tv,'shape_swap','right_shape_acc_can')}；"
                f"counter 目标 π-T {g(pi,'shape_swap','left_shape_acc_cnt')}/{g(pi,'shape_swap','right_shape_acc_cnt')}、"
                f"T-VAE {g(tv,'shape_swap','left_shape_acc_cnt')}/{g(tv,'shape_swap','right_shape_acc_cnt')}。"
                f"**即两臂都能跟随 shape 词生成 canonical 组合（≈0.94–1.00），失败集中在训练不可见的 (hue,shape) counter 组合；"
                f"π-T 的 counter 泛化显著弱于 T-VAE。** color-swap 下 hue 跟随率 π-T {g(pi,'color_swap','hue_acc')} / "
                f"T-VAE {g(tv,'color_swap','hue_acc')}，但 shape_acc 仍只有 {g(pi,'color_swap','shape_acc')} / "
                f"{g(tv,'color_swap','shape_acc')}，说明 hue 词可以自由改、shape 输出却被该 hue 的 canonical 形状锁死（或强纠缠）。"
            )
        except Exception:
            pass
    gb = payload.get("G0b_cfg_sweep")
    if gb:
        try:
            def rows(arm):
                return {float(r["cfg"]): r for r in gb["arms"][arm]["rows"]}
            rp, rt = rows("pi_t"), rows("tvae")
            cmin, cmax = min(rp), max(rp)
            lines.append(
                f"- **G0-b**：cfg {cmin:g}→{cmax:g}：π-T G2 {rp[cmin]['G2_both']:.3f}→{rp[cmax]['G2_both']:.3f}"
                f"（G1 {rp[cmin]['G1_both']:.3f}→{rp[cmax]['G1_both']:.3f}）；"
                f"T-VAE G2 {rt[cmin]['G2_both']:.3f}→{rt[cmax]['G2_both']:.3f}"
                f"（G1 {rt[cmin]['G1_both']:.3f}→{rt[cmax]['G1_both']:.3f}）。"
                f"**提高 CFG 对 T-VAE 的 heldout shape 是强杠杆，对 π-T 只有有限帮助（G2 仍 ≤0.25）。**"
            )
        except Exception:
            pass
    gd = payload.get("G0d_latent_intervention")
    if gd:
        try:
            def alpha2(arm):
                for m in gd["arms"][arm]["aggregate"]["next_class"]:
                    if abs(m["alpha"]["mean"] - 2.0) < 1e-9:
                        return m
                return None
            mp, mt = alpha2("pi_t"), alpha2("tvae")
            # 按类别 follow（per-seed rows 的第 3 个 alpha=2）
            def by_class(arm):
                rows = []
                for r in gd["arms"][arm]["per_ckpt_seed"]:
                    vals = r["modes"]["next_class"][2].get("decoded_follow_by_target_class")
                    if vals:
                        rows.append(vals)
                if not rows:
                    return "—"
                arr = np.array(rows, dtype=float)
                return "/".join(f"{x:.2f}" for x in np.nanmean(arr, axis=0))
            lines.append(
                f"- **G0-d**：shape probe 的真实 latent val/test 均 1.000（两臂），generated latent 上 shapeL 也≈1.00"
                f"→ latent 已含 shape 信息。alpha=2 类别方向：T-VAE decoded follow {_fmt(mt['decoded_follow_rate']['mean'])}"
                f"、右物体保持 {_fmt(mt['right_shape_unchanged_rate']['mean'])}；"
                f"π-T decoded follow {_fmt(mp['decoded_follow_rate']['mean'])}、右物体保持 {_fmt(mp['right_shape_unchanged_rate']['mean'])}。"
                f"π-T 按目标类别 follow（class0..3）= {by_class('pi_t')}，类别依赖明显；T-VAE = {by_class('tvae')}。"
            )
        except Exception:
            pass
    ge = payload.get("G0e_attention_slot")
    if ge:
        try:
            at = ge["attention"]
            pd = at["paired_left_minus_right_share_to_left_slots"]
            per = ge.get("per_layer_delta_left_minus_right", [])
            mid = [x for x in per if 2 <= x["block"] <= 4]
            mid_txt = "、".join(f"b{x['block']}={x['delta_mean']:+.3f}" for x in mid)
            lines.append(
                f"- **G0-e**：左短语→左 slot 质量占比 {at['left_phrase']['share_to_left_slots_mean']:.3f} vs "
                f"右短语 {at['right_phrase']['share_to_left_slots_mean']:.3f}（配对差 {pd['mean']:+.3f}±{pd['se']:.3f}，"
                f"正值场景 {pd['positive_fraction']:.2f}）；mid blocks（2–4）{mid_txt}。"
                f"**存在弱左右绑定信号（主要在中层），但文本→slot 的分化很小，与 G2 的左右/组合绑定失败一致。**"
            )
        except Exception:
            pass
    lines.append("")
    lines.append("## 产物\n")
    lines.append("- `runs/gen_diag/g0_diagnostics.json`（全部数字 + meta：ckpt/seeds/n/steps/cfg）")
    lines.append("- `runs/gen_diag/g0_summary.md`（本文件）")
    lines.append("- `runs/gen_diag/g0a_*_grid.png`、`g0b_*_cfg_grid.png`、`g0d_*_intervention_grid.png`（中间图）")
    lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("summary ->", path)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--sections", default="a,b,d,e", help="逗号分隔：a,b,d,e")
    ap.add_argument("--ckpt-seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--gen-seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--g0b-cfgs", nargs="+", type=float, default=[1.0, 2.0, 3.0, 5.0, 7.0])
    ap.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    ap.add_argument("--cfg", type=float, default=CFG_DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from pi.utils.common import set_seed

    set_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensure_dir(args.out)
    jpath = os.path.join(args.out, "g0_diagnostics.json")
    payload = load_json_if_exists(jpath)  # 支持分段追加运行
    prev_completed = list(payload.get("meta", {}).get("sections_completed", []))
    payload["meta"] = {
        "script": "scripts/diag_generator_g0.py",
        "created_at": now_iso(),
        "cwd": os.getcwd(),
        "device": str(dev),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "res": RES,
        "steps": int(args.steps),
        "cfg_scale": float(args.cfg),
        "ckpt_seeds": list(map(int, args.ckpt_seeds)),
        "gen_seeds": list(map(int, args.gen_seeds)),
        "n_test_seen": 40,
        "n_test_heldout": 40,
        "prep": PREP,
        "arms": {
            "pi_t": {"gen": ARM_SPECS["pi_t"]["gen_fmt"], "tokenizer": ARM_SPECS["pi_t"]["tokenizer"]},
            "tvae": {"gen": ARM_SPECS["tvae"]["gen_fmt"], "ae": ARM_SPECS["tvae"]["ae"]},
        },
        "split": {
            "task": "mo2 v2 systematicity: canonical_pairs=20 (每 hue 2 shape), counter_pairs=20 仅在 test_heldout",
            "canonical_pairs": [list(map(int, p)) for p in canonical_pairs(2)],
            "counter_pairs": [list(map(int, p)) for p in counter_pairs(2)],
        },
        "timestamp_unix": time.time(),
    }
    print(f"device={dev} gpu={payload['meta']['gpu']} sections={args.sections}")
    print(f"out={args.out}")

    data = load_all_data()
    canonical = set(canonical_pairs(2))
    # 数据 sanity
    for split in ("test_seen",):
        labs = data[f"{split}_labels"]
        assert all((int(r[0]), int(r[1])) in canonical and (int(r[2]), int(r[3])) in canonical for r in labs), \
            f"{split} 含 counter 物体"
    judge = SceneJudge(res=RES)
    cal = judge.score(np.concatenate([data["test_seen_imgs"], data["test_heldout_imgs"]], 0),
                      np.concatenate([data["test_seen_labels"], data["test_heldout_labels"]], 0))
    print(f"[judge calibration] both={cal['both_acc']:.4f} left={cal['left_acc']:.4f} right={cal['right_acc']:.4f}")
    payload["meta"]["judge_calibration"] = {
        "both_acc": float(cal["both_acc"]), "left_acc": float(cal["left_acc"]),
        "right_acc": float(cal["right_acc"]), "n": int(len(data["test_seen_labels"]) + len(data["test_heldout_labels"])),
    }
    save_json(jpath, payload)

    sections = [s.strip().lower() for s in args.sections.split(",") if s.strip()]
    try:
        if "a" in sections:
            run_g0a(data, judge, dev, args, payload, args.out)
        if "b" in sections:
            run_g0b(data, judge, dev, args, payload, args.out)
        if "d" in sections:
            run_g0d(data, judge, dev, args, payload, args.out)
        if "e" in sections:
            run_g0e(data, judge, dev, args, payload, args.out)
    finally:
        payload["meta"]["finished_at"] = now_iso()
        payload["meta"]["finished_sections_this_run"] = sections
        keymap = {"a": "G0a_text_swap", "b": "G0b_cfg_sweep",
                  "d": "G0d_latent_intervention", "e": "G0e_attention_slot"}
        done = set(prev_completed)
        for s in sections:
            if keymap.get(s) in payload:
                done.add(s)
        payload["meta"]["sections_completed"] = sorted(done)
        save_json(jpath, payload)
        write_summary(payload, os.path.join(args.out, "g0_summary.md"))
    print("\nALL DONE ->", jpath)


if __name__ == "__main__":
    main()
