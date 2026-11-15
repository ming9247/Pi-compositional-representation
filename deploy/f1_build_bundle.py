"""组装 F1 Phase C 云端包（代码 + 小数据 + VAE + caps 嵌入）。

不包含 1.8 GB 的 qwen15k/text_emb.npz（由 deploy/f1_upload.py 单独 SFTP 上传）。
用法：
    D:\\Pi\\.venv\\Scripts\\python.exe deploy\\f1_build_bundle.py
"""
from __future__ import annotations

import os
import shutil
import tarfile

ROOT = r"D:\Pi"
STAGE = os.path.join(ROOT, "runs", "upload", "f1_staging")
TGZ = os.path.join(ROOT, "runs", "upload", "f1_bundle.tgz")
VAE = r"D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\models\vae\vae-ft-mse-840000-ema-pruned.safetensors"


def copy(src: str, dst: str):
    if not os.path.exists(src):
        raise FileNotFoundError(src)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def main():
    if os.path.isdir(STAGE):
        shutil.rmtree(STAGE)
    os.makedirs(STAGE, exist_ok=True)

    # pi 代码
    for dp, dns, files in os.walk(os.path.join(ROOT, "pi")):
        dns[:] = [d for d in dns if d != "__pycache__"]
        for f in files:
            if f.endswith(".py"):
                src = os.path.join(dp, f)
                rel = os.path.relpath(src, os.path.join(ROOT, "pi"))
                copy(src, os.path.join(STAGE, "pi", rel))

    # scripts
    scripts = [
        "train_v2_fast.py", "sample_v3.py", "eval_val_flow.py", "eval_f1_generator.py",
        "make_blind_sheet.py", "_b0_quality_floor.py", "audit_vae_fallback.py",
    ]
    for name in scripts:
        copy(os.path.join(ROOT, "scripts", name), os.path.join(STAGE, "scripts", name))

    # deploy 脚本
    for name in ("runenv.sh", "f1_run_arm.sh", "f1_c1_queue.sh", "f1_sample_c2.sh", "f1_sample_g.sh"):
        copy(os.path.join(ROOT, "deploy", name), os.path.join(STAGE, "deploy", name))

    # 配置
    copy(os.path.join(ROOT, "configs", "vae_sd15.json"), os.path.join(STAGE, "configs", "vae_sd15.json"))

    # qwen15k 小数据（latents 122 MB；text_emb 单独上传）
    data_files = [
        ("runs/real/qwen15k/latents.npy", "runs/real/qwen15k/latents.npy"),
        ("runs/real/qwen15k/manifest.json", "runs/real/qwen15k/manifest.json"),
        ("runs/real/qwen15k/split_v2.json", "runs/real/qwen15k/split_v2.json"),
        ("runs/real/qwen15k/split_f1_monitor.json", "runs/real/qwen15k/split_f1_monitor.json"),
        ("runs/real/qwen15k/caps_v2.json", "runs/real/qwen15k/caps_v2.json"),
        ("runs/real/qwen15k/eval_caps_v2.json", "runs/real/qwen15k/eval_caps_v2.json"),
        ("runs/f1_setgen/caps_c3_512.json", "runs/f1_setgen/caps_c3_512.json"),
        ("runs/upload/eval_caps_v2_emb.npz", "runs/upload/eval_caps_v2_emb.npz"),
        ("runs/upload/caps_c3_512_emb.npz", "runs/upload/caps_c3_512_emb.npz"),
        ("runs/upload/test_caps_32.json", "runs/upload/test_caps_32.json"),
        ("runs/upload/test_caps_32_emb.npz", "runs/upload/test_caps_32_emb.npz"),
    ]
    for src_rel, dst_rel in data_files:
        copy(os.path.join(ROOT, src_rel), os.path.join(STAGE, dst_rel))

    # VAE 权重
    copy(VAE, os.path.join(STAGE, "models", "vae", os.path.basename(VAE)))

    if os.path.exists(TGZ):
        os.remove(TGZ)
    print("creating", TGZ, flush=True)
    with tarfile.open(TGZ, "w:gz", compresslevel=1) as t:
        t.add(STAGE, arcname=".")
    print(f"bundle {TGZ} {os.path.getsize(TGZ)/1e6:.1f} MB")
    with tarfile.open(TGZ) as t:
        names = t.getnames()
    print("files", len(names))
    for key in ("pi/models/set_gen.py", "scripts/train_v2_fast.py", "scripts/eval_val_flow.py",
                "deploy/f1_c1_queue.sh", "runs/real/qwen15k/latents.npy",
                "models/vae/vae-ft-mse-840000-ema-pruned.safetensors"):
        print("  has", key, any(n.endswith(key) for n in names))


if __name__ == "__main__":
    main()
