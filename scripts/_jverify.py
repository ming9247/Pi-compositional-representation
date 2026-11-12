import os, sys
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter
J = Jupyter("http://wp08.unicorn.org.cn:17376", "cephalon")
term = J.terminal()
cmd = ("echo '--- pip.log ---'; tail -20 /root/pip.log 2>/dev/null; "
       "echo '--- import ---'; python3 -c 'import diffusers,safetensors;print(\"DIFFUSERS\",diffusers.__version__)' 2>&1 | tail -3; "
       "echo '--- files ---'; ls -la /root/pi | head -20; ls -la /root/pi/data/guofeng2430; "
       "echo '--- ckpt sizes ---'; du -sh /root/pi/* 2>/dev/null | head")
print(J.exec(cmd, timeout=180, term=term))
