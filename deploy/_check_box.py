import sys
sys.path.insert(0, r'D:\Pi\deploy')
import cloud_ctrl as CC

s = CC._load_sessions()[0]
c = CC._client(s)
cmd = (
    "cd ~/pi && "
    "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && "
    "python3 -c \"import torch; print('TORCH', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOCUDA')\" 2>&1 | tail -3 && "
    "echo '--- data ---' && "
    "ls -la runs/real/guofeng2430/ && "
    "echo '--- nproc/mem ---' && nproc && free -g | head -2"
)
rc, out = CC._run(c, cmd, timeout=120)
print(out)
c.close()
