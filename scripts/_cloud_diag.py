import sys
sys.path.insert(0, r"D:\Pi")
from deploy.jupyter_client import Jupyter

j = Jupyter("http://wp08.unicorn.org.cn:30264", password="cephalon")
term = j.terminal()
cmd = "date; stat -c '%y %s %n' /pi/runs/c2_go_no_go/train_large_c2.log; tail -n 2 /pi/runs/c2_go_no_go/train_large_c2.log; nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader; ps -o pid,etime,pcpu,pmem,cmd -C python3 | head"
print(j.exec(cmd, timeout=60, term=term))
