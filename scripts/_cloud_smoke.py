import sys, time
sys.path.insert(0, r"D:\Pi")
from deploy.jupyter_client import Jupyter

j = Jupyter("http://wp08.unicorn.org.cn:30264", password="cephalon")
term = j.terminal()
cmd = ("cd /pi && rm -rf runs/c2_go_no_go/smoke && "
       "python3 scripts/train_c2_tokenizer.py --data /pi/images_remote_12256.npy "
       "--split-json /pi/split_remote.json --out /pi/runs/c2_go_no_go/smoke "
       "--k 256 --feat-dim 11 --splat-grid 16 --enc-grid 16 --enc-width 64 --dec-width 128 "
       "--steps 20 --batch 8 --eval-every 10 --save-every 999 --val-limit 16 --seed 0")
out = j.exec(cmd, timeout=600, term=term)
print(out[-4000:])
