import sys, time
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter
J = Jupyter("http://wp08.unicorn.org.cn:17376", "cephalon")
code = ("import subprocess\n"
        "subprocess.run(['python3','-u','-c',\"import time\\nfor i in range(120):\\n print('TICK',i,flush=True); time.sleep(0.5)\"],"
        " stdout=open('/root/fire.log','w'), stderr=subprocess.STDOUT)\n")
kid = J.kernel_fire(code, settle=1.0)
print("fired kernel", kid)
time.sleep(15)
term = J.terminal()
print(J.exec("echo '--- fire.log ---'; tail -5 /root/fire.log; echo '--- proc ---'; pgrep -af 'sleep(0.5)' ; pgrep -af 'for i in range' ; echo DONE", timeout=30, term=term))
