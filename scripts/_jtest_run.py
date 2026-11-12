import sys
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter
J = Jupyter("http://wp08.unicorn.org.cn:17376", "cephalon")
term = J.terminal()
cmd = ("cd /root/pi && rm -f runs/test.log && timeout 150 python3 -u scripts/train_v2.py --arm pi "
       "--data data/guofeng2430/latents.npy --text_mode none --steps 40 --batch 32 --depth 10 "
       "--match_params_to 60000000 --log_every 20 --out runs/test > runs/test.log 2>&1; echo EXIT=$?; "
       "echo '=== log ==='; tail -40 runs/test.log")
print(J.exec(cmd, timeout=220, term=term))
