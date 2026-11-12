import sys, time
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter
J = Jupyter("http://wp08.unicorn.org.cn:17376", "cephalon")
term = J.terminal()
cmd = ("cd /root/pi && mkdir -p runs && export HF_ENDPOINT=https://hf-mirror.com && "
       "nohup python3 scripts/train_v2.py --arm pi --data data/guofeng2430/latents.npy --text_mode none "
       "--steps 150000 --batch 32 --depth 10 --match_params_to 60000000 --log_every 2000 --max_hours 10 "
       "--out runs/pi_full > runs/pi_full.log 2>&1 & "
       "sleep 40; echo '--- head ---'; head -25 runs/pi_full.log; echo '--- ps ---'; pgrep -af train_v2 | head; echo LAUNCHED")
print(J.exec(cmd, timeout=180, term=term))
