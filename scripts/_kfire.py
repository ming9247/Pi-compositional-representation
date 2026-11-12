import sys
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter
J = Jupyter("http://wp08.unicorn.org.cn:17376", "cephalon")

code_vae = ("import subprocess\n"
            "subprocess.run(['python3','-c',\"from diffusers import AutoencoderKL;AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-mse');print('VAE_OK')\"],"
            " stdout=open('/root/vae.log','w'), stderr=subprocess.STDOUT)\n")

code_train = ("import subprocess, os\n"
              "os.chdir('/root/pi')\n"
              "cmd=['python3','-u','scripts/train_v2.py','--arm','pi','--data','data/guofeng2430/latents.npy',"
              "'--text_mode','none','--steps','150000','--batch','32','--depth','10',"
              "'--match_params_to','60000000','--log_every','2000','--max_hours','10','--out','runs/pi_full']\n"
              "subprocess.run(cmd, stdout=open('/root/pi/runs/pi_full.log','w'), stderr=subprocess.STDOUT)\n")

kv = J.kernel_fire(code_vae, settle=1.0)
kt = J.kernel_fire(code_train, settle=1.5)
print("kernel_fire VAE:", kv, " TRAIN:", kt)
