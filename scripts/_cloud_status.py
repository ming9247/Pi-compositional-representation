import sys
sys.path.insert(0, r"D:\Pi")
from deploy.jupyter_client import Jupyter

j = Jupyter("http://wp08.unicorn.org.cn:30264", password="cephalon")
term = j.terminal()
cmd = "tail -n 15 /pi/runs/c2_go_no_go/train_large_c2.log 2>/dev/null; echo ---; ps aux | grep train_c2 | grep -v grep | head -3"
print(j.exec(cmd, timeout=60, term=term))
