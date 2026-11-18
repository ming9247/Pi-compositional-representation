import sys
sys.path.insert(0, r"D:\Pi")
from deploy.jupyter_client import Jupyter

j = Jupyter("http://wp08.unicorn.org.cn:30264", password="cephalon")
term = j.terminal()
cmd = ("cd /pi && python3 scripts/eval_c2_go_no_go.py --ckpt /pi/runs/c2_go_no_go/ckpt_patchae_large_w96/patchae_best.pt "
       "--type patchae --data /pi/val768_256.npy --split /pi/split_eval.json --limit 512 --val-offset 0 "
       "--batch-size 16 --warmup 20 --iters 50 --json /pi/runs/c2_go_no_go/eval_patchae_large_w96.json "
       "--grid /pi/runs/c2_go_no_go/recon_grid_patchae_large_w96.png 2>&1 | tail -15")
print(j.exec(cmd, timeout=900, term=term))
