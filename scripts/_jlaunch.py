import sys, time
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter
J = Jupyter("http://wp08.unicorn.org.cn:17376", "cephalon")
term = J.terminal()

print("===== cloud smoke (pi, synthetic, 20 steps) =====")
smoke = J.exec("cd /root/pi && python3 scripts/train_v2.py --arm pi --synthetic --text_mode none "
               "--steps 20 --batch 8 --width 256 --depth 4 --log_every 10 --out /root/pi/runs/smoke 2>&1 | tail -15",
               timeout=420, term=term)
print(smoke)

if "RESULT: OK" not in smoke:
    print("SMOKE FAILED -> abort")
    sys.exit(1)

print("===== launch 150k training (bg) + VAE predownload (bg) =====")
launch = J.exec(
    "cd /root/pi && mkdir -p runs && "
    "export HF_ENDPOINT=https://hf-mirror.com && "
    "nohup python3 -c \"from diffusers import AutoencoderKL;AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-mse');print('VAE_OK')\" > /root/vae.log 2>&1 & "
    "nohup python3 scripts/train_v2.py --arm pi --data data/guofeng2430/latents.npy --text_mode none "
    "--steps 150000 --batch 32 --depth 10 --match_params_to 60000000 --log_every 2000 --max_hours 10 "
    "--out runs/pi_full > runs/pi_full.log 2>&1 & "
    "sleep 20; echo '--- log head ---'; head -30 runs/pi_full.log 2>/dev/null; echo LAUNCHED",
    timeout=180, term=term)
print(launch)
