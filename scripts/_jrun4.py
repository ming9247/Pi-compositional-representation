import sys
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter
J = Jupyter("http://wp08.unicorn.org.cn:17376", "cephalon")
term = J.terminal()
cmd = ("cd /root/pi && mkdir -p runs && export HF_ENDPOINT=https://hf-mirror.com && "
       "setsid python3 -c \"from diffusers import AutoencoderKL;AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-mse');print('VAE_OK')\" "
       "> /root/vae.log 2>&1 < /dev/null & echo VAE_PID=$! ; "
       "setsid python3 -u scripts/train_v2.py --arm pi --data data/guofeng2430/latents.npy --text_mode none "
       "--steps 150000 --batch 32 --depth 10 --match_params_to 60000000 --log_every 2000 --max_hours 10 "
       "--out runs/pi_full > runs/pi_full.log 2>&1 < /dev/null & echo TRAIN_PID=$! ; echo OK")
print(J.exec(cmd, timeout=60, term=term))
