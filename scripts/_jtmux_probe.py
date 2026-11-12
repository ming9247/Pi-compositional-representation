import sys
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter
J = Jupyter("http://wp08.unicorn.org.cn:17376", "cephalon")
term = J.terminal()
print(J.exec("which tmux; which screen; which nohup; which setsid; echo ---; ls /usr/bin | grep -E '^(tmux|screen)$' || echo NO_TMUX", timeout=30, term=term))
