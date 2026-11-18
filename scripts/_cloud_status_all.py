import sys
sys.path.insert(0, r"D:\Pi")
from deploy.jupyter_client import Jupyter

j = Jupyter("http://wp08.unicorn.org.cn:30264", password="cephalon")
term = j.terminal()
cmd = ("for f in /pi/runs/c2_go_no_go/train_large_c2.log /pi/runs/c2_go_no_go/train_large_patchae.log "
       "/pi/runs/c2_go_no_go/train_c2_k128.log /pi/runs/c2_go_no_go/train_c2_k64.log "
       "/pi/runs/c2_go_no_go/train_patchae_c32.log /pi/runs/c2_go_no_go/train_patchae_c16.log; do "
       "echo \"=== $f ===\"; grep -E 'eval|params=' $f 2>/dev/null | tail -4; tail -n 2 $f 2>/dev/null; done; "
       "echo '--- queue ---'; cat /pi/runs/c2_go_no_go/queue_console.log 2>/dev/null | tail -10; "
       "nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
print(j.exec(cmd, timeout=60, term=term))
