import sys
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter
J = Jupyter("http://wp08.unicorn.org.cn:17376", "cephalon")
term = J.terminal()
print(J.exec("mkdir -p /root/pi/runs; echo MKDIR_OK", timeout=20, term=term))

code = r'''
import subprocess, os
os.chdir('/root/pi')
vae = subprocess.Popen(
    ['python3','-c',"from diffusers import AutoencoderKL;AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-mse');print('VAE_OK')"],
    cwd='/root/pi', stdout=open('/root/vae.log','w'), stderr=subprocess.STDOUT, start_new_session=True)
cmd = ['python3','-u','scripts/train_v2.py','--arm','pi','--data','data/guofeng2430/latents.npy',
       '--text_mode','none','--steps','150000','--batch','32','--depth','10',
       '--match_params_to','60000000','--log_every','2000','--max_hours','10','--out','runs/pi_full']
p = subprocess.Popen(cmd, cwd='/root/pi', stdout=open('/root/pi/runs/pi_full.log','w'),
                     stderr=subprocess.STDOUT, start_new_session=True)
print('VAE_PID', vae.pid, 'TRAIN_PID', p.pid)
'''
text, kid = J.kernel_exec(code, timeout=60)
print("kernel:", text, "kid:", kid)
