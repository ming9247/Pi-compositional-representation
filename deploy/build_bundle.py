"""组装云端上传包 pi_bundle.tgz（代码 pi/ + 关键 scripts/ + deploy/ + 数据）。
用 .venv python 运行：python deploy/build_bundle.py
"""
import os, shutil, tarfile

ROOT = r"D:\Pi"
STAGE = os.path.join(ROOT, "runs", "upload", "staging")
TGZ = os.path.join(ROOT, "runs", "upload", "pi_bundle.tgz")

def add_tree(dst_sub, src_dir, exts=None):
    for dp, dns, fs in os.walk(src_dir):
        if "__pycache__" in dp:
            continue
        for f in fs:
            if exts and not f.endswith(exts):
                continue
            src = os.path.join(dp, f)
            rel = os.path.relpath(src, src_dir)
            dst = os.path.join(STAGE, dst_sub, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)

def main():
    if os.path.isdir(STAGE):
        shutil.rmtree(STAGE)
    os.makedirs(STAGE, exist_ok=True)

    add_tree("pi", os.path.join(ROOT, "pi"), exts=(".py",))
    os.makedirs(os.path.join(STAGE, "scripts"), exist_ok=True)
    for f in ("train_v2_fast.py", "prepare_split.py", "sample_v3.py"):
        p = os.path.join(ROOT, "scripts", f)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(STAGE, "scripts", f))
    os.makedirs(os.path.join(STAGE, "deploy"), exist_ok=True)
    for f in ("runenv.sh", "cloud_run_arm.sh"):
        p = os.path.join(ROOT, "deploy", f)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(STAGE, "deploy", f))
    # VAE 配置（云端生成时 load_sd_vae 需要）
    cfg = os.path.join(STAGE, "configs")
    os.makedirs(cfg, exist_ok=True)
    vcfg = os.path.join(ROOT, "configs", "vae_sd15.json")
    if os.path.exists(vcfg):
        shutil.copy2(vcfg, os.path.join(cfg, "vae_sd15.json"))
    d = os.path.join(STAGE, "runs", "real", "guofeng2430")
    os.makedirs(d, exist_ok=True)
    for f in ("latents.npy", "manifest.json", "caps_v2.json", "split.json"):
        p = os.path.join(ROOT, "runs", "real", "guofeng2430", f)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(d, f))

    if os.path.exists(TGZ):
        os.remove(TGZ)
    with tarfile.open(TGZ, "w:gz") as t:
        t.add(STAGE, arcname=".")
    mb = os.path.getsize(TGZ) / 1e6
    print(f"bundle {TGZ} {mb:.2f} MB")
    # 列表
    with tarfile.open(TGZ) as t:
        names = [n for n in t.getnames() if n.endswith((".py", ".sh", ".json", ".npy"))]
    print("files:", len(names))
    for key in ("arms_v2.py", "train_v2_fast.py", "prepare_split.py", "cloud_run_arm.sh", "split.json"):
        print("  has", key, any(n.endswith(key) for n in names))

if __name__ == "__main__":
    main()
