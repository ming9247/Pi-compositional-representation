import sys
sys.path.insert(0, r"D:\Pi")
from deploy.jupyter_client import Jupyter

j = Jupyter("http://wp08.unicorn.org.cn:30264", password="cephalon")
term = j.terminal()
cmd = "grep 'eval' /pi/runs/c2_go_no_go/train_large_patchae.log | tail -4; echo ---; tail -n 2 /pi/runs/c2_go_no_go/train_large_patchae.log"
print(j.exec(cmd, timeout=60, term=term))
