import sys, time
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter
J = Jupyter("http://wp08.unicorn.org.cn:17376", "cephalon")
term = J.terminal()
print("upload new bundle...")
J.put_file("root/pi/code_bundle.zip", r"D:\Pi\deploy\code_bundle.zip")
print("uploaded. clean + extract...")
cmd = ("cd /root/pi && "
       "find . -maxdepth 1 ! -name data ! -name code_bundle.zip ! -name . -exec rm -rf {} + ; "
       "python3 -c \"import zipfile;zipfile.ZipFile('/root/pi/code_bundle.zip').extractall('/root/pi');print('EXTRACT_OK')\" && "
       "echo '--- top ---'; ls -la /root/pi; echo '--- models ---'; ls /root/pi/pi/models | head; echo '--- n_scripts ---'; ls /root/pi/scripts | wc -l")
print(J.exec(cmd, timeout=180, term=term))
