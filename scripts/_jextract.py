import sys
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter
J = Jupyter("http://wp08.unicorn.org.cn:17376", "cephalon")
term = J.terminal()
cmd = ("python3 -c \"import zipfile;zipfile.ZipFile('/root/pi/code_bundle.zip').extractall('/root/pi');print('EXTRACT_OK')\" && "
       "ls -la /root/pi && echo '--- scripts ---' && ls /root/pi/scripts | head && echo '--- pi ---' && ls /root/pi/pi")
print(J.exec(cmd, timeout=120, term=term))
