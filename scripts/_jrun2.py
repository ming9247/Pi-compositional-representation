import sys
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter
J = Jupyter("http://wp08.unicorn.org.cn:17376", "cephalon")
term = J.terminal()
print("re-upload bundle...")
J.put_file("root/pi/code_bundle.zip", r"D:\Pi\deploy\code_bundle.zip")
print("clean+extract...")
print(J.exec("cd /root/pi && find . -maxdepth 1 ! -name data ! -name code_bundle.zip ! -name . -exec rm -rf {} + ; "
             "python3 -c \"import zipfile;zipfile.ZipFile('/root/pi/code_bundle.zip').extractall('/root/pi');print('EXTRACT_OK')\" && "
             "echo '--- vae.log ---'; tail -6 /root/vae.log 2>/dev/null; echo '--- launch ---'; "
             "export HF_ENDPOINT=https://hf-mirror.com && "
             "nohup python3 scripts/train_v2.py --arm pi --data data/guofeng2430/latents.npy --text_mode none "
             "--steps 150000 --batch 32 --depth 10 --match_params_to 60000000 --log_every 2000 --max_hours 10 "
             "--out runs/pi_full > runs/pi_full.log 2>&1 & sleep 25; head -20 runs/pi_full.log; echo LAUNCHED",
             timeout=240, term=term))
