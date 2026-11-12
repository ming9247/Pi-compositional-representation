import sys
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter
J = Jupyter("http://wp08.unicorn.org.cn:17376", "cephalon")
term = J.terminal()
cmd = ("echo '=== full pi_full.log ==='; cat /root/pi/runs/pi_full.log 2>/dev/null | tail -60; "
       "echo '=== kernels ==='; curl -s -H 'Cookie: COOKIE' http://127.0.0.1:8888/api/kernels 2>/dev/null | head -c 400; "
       "echo; echo '=== ps ==='; ps aux | grep -E 'train_v2|ipykernel' | grep -v grep | head; "
       "echo '=== dmesg ==='; dmesg 2>/dev/null | tail -6")
print(J.exec(cmd, timeout=60, term=term))
