import os, zipfile
root = r"D:\Pi"
out = os.path.join(root, "deploy", "code_bundle.zip")
dirs = ["pi", "scripts", "configs", "deploy"]
files = ["requirements-cloud.txt"]
if os.path.exists(out):
    os.remove(out)
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for d in dirs:
        base = os.path.join(root, d)
        if not os.path.isdir(base):
            continue
        for dp, _, fs in os.walk(base):
            if "__pycache__" in dp:
                continue
            for f in fs:
                p = os.path.join(dp, f)
                if os.path.abspath(p) == os.path.abspath(out):
                    continue
                arc = os.path.relpath(p, root).replace("\\", "/")
                z.write(p, arc)
                n += 1
    for f in files:
        p = os.path.join(root, f)
        if os.path.exists(p):
            z.write(p, f)
            n += 1
print("zipped", n, "files ->", out, os.path.getsize(out), "bytes")
with zipfile.ZipFile(out) as z:
    names = z.namelist()
    print("sample:", [x for x in names if "arms_v2" in x or "train_v2" in x or "vae_io" in x][:6])
