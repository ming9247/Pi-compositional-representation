import sys
sys.path.insert(0, r"D:\Pi")
from deploy.jupyter_client import Jupyter

j = Jupyter("http://wp08.unicorn.org.cn:30264", password="cephalon")
j.put_file("pi/run_c2_remote.sh", r"D:\Pi\runs\upload\run_c2_remote.sh")
term = j.terminal()
cmd = ("chmod +x /pi/run_c2_remote.sh && mkdir -p /pi/runs/c2_go_no_go && "
       "cd /pi && nohup bash /pi/run_c2_remote.sh > /pi/runs/c2_go_no_go/queue_console.log 2>&1 & echo STARTED $!")
print(j.exec(cmd, timeout=60, term=term))
