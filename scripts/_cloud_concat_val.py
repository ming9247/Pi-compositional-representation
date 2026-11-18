import sys
sys.path.insert(0, r"D:\Pi")
from deploy.jupyter_client import Jupyter

j = Jupyter("http://wp08.unicorn.org.cn:30264", password="cephalon")
term = j.terminal()
cmd = "cd /pi/chunks && rm -f /pi/val768_256.npy && for f in $(ls chunk_*.bin | sort); do cat $f >> /pi/val768_256.npy; done && md5sum /pi/val768_256.npy && ls -l /pi/val768_256.npy"
print(j.exec(cmd, timeout=120, term=term))
