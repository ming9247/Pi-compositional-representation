import sys
sys.path.insert(0, r"D:\Pi")
from deploy.jupyter_client import Jupyter

j = Jupyter("http://wp08.unicorn.org.cn:30264", password="cephalon")
j.put_file("pi/c2_bundle.tar.gz", r"D:\Pi\runs\upload\c2_bundle.tar.gz")
code = (
    "import tarfile, os, shutil\n"
    "tarfile.open('/pi/c2_bundle.tar.gz').extractall('/pi')\n"
    "print('models', sorted(os.listdir('/pi/pi/models')))\n"
    "print('scripts', sorted(os.listdir('/pi/scripts')))\n"
)
print(j.kernel_exec(code, timeout=120)[0])
j.put_file("pi/split_remote.json", r"D:\Pi\runs\upload\split_remote.json")
print("ok")
