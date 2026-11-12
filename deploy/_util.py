import sys
sys.path.insert(0, r'D:\Pi\deploy')
import cloud_ctrl as CC

s = CC._load_sessions()[0]
c = CC._client(s)
cmd = (
    "for i in $(seq 1 12); do "
    "nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,temperature.gpu --format=csv,noheader; "
    "sleep 1.5; done; "
    "echo '--- compute apps ---'; "
    "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; "
    "echo '--- cpu load ---'; uptime; "
    "echo '--- train procs ---'; ps -eo pid,pcpu,pmem,cmd | grep train_v2 | grep -v grep"
)
rc, out = CC._run(c, cmd, timeout=90)
print(out)
c.close()
