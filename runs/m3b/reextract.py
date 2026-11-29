"""在远端修正从 Windows zip 解压出的反斜杠文件名：按 '\\'->'/' 重新落盘，并清理反斜杠垃圾文件。"""
import zipfile, os, shutil

base = "/home/6rEPEJ/pi"
# 1) 清理之前错误生成的、名字里含反斜杠的文件（顶层）
for f in list(os.listdir(base)):
    p = os.path.join(base, f)
    if "\\" in f and os.path.isfile(p):
        os.remove(p)

# 2) 规范化再解压
z = zipfile.ZipFile(os.path.join(base, "code_bundle.zip"))
n = 0
for info in z.infolist():
    name = info.filename.replace("\\", "/")
    if name.startswith("/"):
        name = name.lstrip("/")
    dest = os.path.join(base, name)
    if name.endswith("/"):
        os.makedirs(dest, exist_ok=True)
        continue
    os.makedirs(os.path.dirname(dest) or base, exist_ok=True)
    with z.open(info) as src, open(dest, "wb") as out:
        shutil.copyfileobj(src, out)
    n += 1
print("reextract files:", n)
print("has pi/models/arms_v2.py:", os.path.exists(os.path.join(base, "pi/models/arms_v2.py")))
print("has scripts/train_v2_fast.py:", os.path.exists(os.path.join(base, "scripts/train_v2_fast.py")))
print("has configs/vae_sd15.json:", os.path.exists(os.path.join(base, "configs/vae_sd15.json")))
