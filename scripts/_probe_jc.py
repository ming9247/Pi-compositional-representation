import sys
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter

J = Jupyter("http://wp08.unicorn.org.cn:17376", "cephalon")
try:
    listing = J.api("GET", "/api/contents").get("content") or []
    print("root contents:", [x.get("name") for x in listing][:20])
except Exception as e:
    print("root listing err:", repr(e)[:120])
cmd = ("pwd; whoami; python3 -V; nvidia-smi -L 2>&1 | head -2; "
       "python3 -c 'import torch;print(\"TORCH\",torch.__version__,torch.cuda.is_available())' 2>&1 | tail -2; "
       "python3 -c 'import diffusers;print(\"DIFF\",diffusers.__version__)' 2>&1 | tail -2; "
       "python3 -c 'import transformers;print(\"TF\",transformers.__version__)' 2>&1 | tail -2; "
       "df -h . | tail -1; free -g | head -2")
out = J.exec(cmd, timeout=240)
print("===== TERMINAL =====")
print(out)
