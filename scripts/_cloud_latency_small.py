import sys, subprocess
sys.path.insert(0, r"D:\Pi")
from deploy.jupyter_client import Jupyter

j = Jupyter("http://wp08.unicorn.org.cn:30264", password="cephalon")
code = """
import subprocess
r = subprocess.run(['python3', 'scripts/_c2_latency_bench.py', '--ckpt', '/pi/ckpt_small_c2.pt', '--type', 'c2'],
                   capture_output=True, text=True, cwd='/pi')
print(r.stdout[-2000:])
print(r.stderr[-1000:])
"""
print(j.kernel_exec(code, timeout=600)[0])
