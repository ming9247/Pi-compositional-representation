import sys, time
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter
J = Jupyter("http://wp08.unicorn.org.cn:17376", "cephalon")
code = "import subprocess\np=subprocess.Popen(['sleep','300'],start_new_session=True)\nprint('SLEEP_PID',p.pid)"
text, kid = J.kernel_exec(code, timeout=60)
print("kernel out:", text, "kernel id:", kid)
time.sleep(8)
term = J.terminal()
print(J.exec("pgrep -af 'sleep 300' || echo NO_SLEEP", timeout=30, term=term))
