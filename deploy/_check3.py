import sys, time
sys.path.insert(0, r'D:\Pi\deploy')
import cloud_ctrl as CC

s = CC._load_sessions()[0]
c = CC._client(s)


def run(cmd, t=90):
    return CC._run(c, cmd, timeout=t)


for arm in ("pi", "dit", "mmdit"):
    rc, o = run(
        "tail -n 3 ~/pi/runs/cloud/%s/train.log 2>/dev/null; echo '(nohup:)'; "
        "tail -n 2 ~/pi/runs/cloud/%s/nohup.log 2>/dev/null" % (arm, arm)
    )
    print("=== %s ===" % arm)
    print(o.strip())

print("=== util samples (gpu%, mem, power) ===")
rc, o = run("for i in 1 2 3 4 5 6; do nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader; sleep 1.5; done")
print(o)

print("=== procs ===")
rc, o = run("ps -eo pid,pcpu,etime,cmd | grep train_v2 | grep -v grep")
print(o)
c.close()
