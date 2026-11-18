import sys, base64, os, json, urllib.parse
sys.path.insert(0, r"D:\Pi")
from deploy.jupyter_client import Jupyter

j = Jupyter("http://wp08.unicorn.org.cn:30264", password="cephalon")

def get_file(remote, local):
    jj = j.api("GET", "/api/contents/" + urllib.parse.quote(remote.lstrip("/")) + "?type=file&format=base64&content=1")
    b = base64.b64decode(jj["content"])
    os.makedirs(os.path.dirname(local), exist_ok=True)
    open(local, "wb").write(b)
    print("downloaded", remote, "->", local, len(b))

get_file("/pi/runs/c2_go_no_go/eval_large_partial.json", r"D:\Pi\runs\c2_go_no_go\eval_c2_large_k256_d16.json")
