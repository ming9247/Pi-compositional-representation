import sys, time
sys.path.insert(0, r"D:\Pi")
from deploy.jupyter_client import Jupyter

j = Jupyter("http://wp08.unicorn.org.cn:30264", password="cephalon")
term = j.terminal()
cmd = "cd /pi/chunks && rm -f /pi/images_remote_12256.npy && for f in $(ls chunk_*.bin | sort); do cat $f >> /pi/images_remote_12256.npy; done && md5sum /pi/images_remote_12256.npy && ls -l /pi/images_remote_12256.npy"
out = j.exec(cmd, timeout=300, term=term)
print(out)
