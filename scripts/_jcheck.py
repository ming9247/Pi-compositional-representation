import sys
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter
J = Jupyter("http://wp08.unicorn.org.cn:17376", "cephalon")
term = J.terminal()
print(J.exec("echo '--- log ---'; tail -30 /root/pi/runs/pi_full.log 2>/dev/null; "
             "echo '--- proc ---'; pgrep -af train_v2; "
             "echo '--- gpu ---'; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; "
             "echo '--- vae ---'; tail -3 /root/vae.log 2>/dev/null", timeout=90, term=term))
