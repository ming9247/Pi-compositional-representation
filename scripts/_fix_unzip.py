import os
import sys
import zipfile

zp = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "."
os.makedirs(out, exist_ok=True)
n = 0
with zipfile.ZipFile(zp) as z:
    for name in z.namelist():
        t = name.replace("\\", "/")
        if t.endswith("/"):
            continue
        dst = os.path.join(out, t)
        os.makedirs(os.path.dirname(dst) or out, exist_ok=True)
        with z.open(name) as f, open(dst, "wb") as g:
            g.write(f.read())
        n += 1
print("extracted_files", n)
