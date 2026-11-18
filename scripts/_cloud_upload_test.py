import os, sys, time, base64, hashlib
sys.path.insert(0, r"D:\Pi")
from deploy.jupyter_client import Jupyter

j = Jupyter("http://wp08.unicorn.org.cn:30264", password="cephalon")
p = r"D:\Pi\runs\upload\test20.bin"
if not os.path.exists(p):
    open(p, "wb").write(os.urandom(20 * 1024 * 1024))
t0 = time.time()
b64 = base64.b64encode(open(p, "rb").read()).decode()
print("b64 MB", round(len(b64) / 1e6, 1), "encode sec", round(time.time() - t0, 1))
j.mkdir("pi")
t0 = time.time()
j.api("PUT", "/api/contents/pi/test20.bin", {"type": "file", "format": "base64", "content": b64})
dt = time.time() - t0
print("upload sec", round(dt, 1), "speed MB/s", round(20 / dt, 1))
code = 'import os,hashlib; p="/pi/test20.bin"; print(os.path.getsize(p), hashlib.md5(open(p,"rb").read()).hexdigest())'
out, _ = j.kernel_exec(code, timeout=120)
print(out)
print("local md5", hashlib.md5(open(p, "rb").read()).hexdigest())
