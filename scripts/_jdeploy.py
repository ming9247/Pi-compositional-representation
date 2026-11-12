import os, sys, time
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter

BASE = "http://wp08.unicorn.org.cn:17376"
J = Jupyter(BASE, "cephalon")
term = J.terminal()
print("terminal:", term)

print("== mkdir / start pip install (bg) ==")
print(J.exec("mkdir -p /root/pi/data/guofeng2430 && cd /root/pi && "
             "nohup python3 -m pip install -q diffusers safetensors accelerate huggingface_hub "
             "> /root/pip.log 2>&1 & echo PIP_STARTED", timeout=30, term=term))

print("== upload code_bundle.zip ==")
t=time.time()
J.put_file("root/pi/code_bundle.zip", r"D:\Pi\deploy\code_bundle.zip")
print("  code_bundle done", round(time.time()-t,1),"s")

base = r"D:\Pi\runs\real\guofeng2430"
for f in ["manifest.json","caps.json","latents.npy"]:
    t=time.time()
    print("== upload", f, "==")
    J.put_file("root/pi/data/guofeng2430/"+f, os.path.join(base,f))
    print("  ", f, "done", round(time.time()-t,1),"s")

print("== unzip ==")
print(J.exec("cd /root/pi && unzip -o code_bundle.zip >/dev/null 2>&1 && ls | head; echo UNZIP_OK", timeout=120, term=term))
print("== pip log tail ==")
print(J.exec("sleep 5; tail -5 /root/pip.log 2>/dev/null; python3 -c 'import diffusers;print(\"DIFFUSERS_OK\",diffusers.__version__)' 2>&1 | tail -2", timeout=120, term=term))
