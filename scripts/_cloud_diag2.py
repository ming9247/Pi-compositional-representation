import sys
sys.path.insert(0, r"D:\Pi")
from deploy.jupyter_client import Jupyter

j = Jupyter("http://wp08.unicorn.org.cn:30264", password="cephalon")
t = j.terminal()
cmd = "date; nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm --format=csv,noheader; ps aux | grep -E 'train_(c2|patch)' | grep -v grep; echo ---; tail -n 5 /pi/runs/c2_go_no_go/train_large_patchae.log"
print(j.exec(cmd, timeout=60, term=t))
