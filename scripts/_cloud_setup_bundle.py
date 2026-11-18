import sys, os, json
sys.path.insert(0, r"D:\Pi")
from deploy.jupyter_client import Jupyter

j = Jupyter("http://wp08.unicorn.org.cn:30264", password="cephalon")
j.mkdir("pi")
for local, remote in [
    (r"D:\Pi\runs\upload\c2_bundle.zip", "pi/c2_bundle.zip"),
    (r"D:\Pi\runs\upload\split_remote.json", "pi/split_remote.json"),
]:
    j.put_file(remote, local)
    print("uploaded", remote)
code = """
import zipfile, os
os.makedirs('/pi', exist_ok=True)
with zipfile.ZipFile('/pi/c2_bundle.zip') as z:
    z.extractall('/pi')
print('extracted', sorted(os.listdir('/pi')))
"""
print(j.kernel_exec(code, timeout=120)[0])
code = "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
print(j.kernel_exec(code, timeout=120)[0])
