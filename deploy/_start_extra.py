import sys, time
sys.path.insert(0, r'D:\Pi\deploy')
import cloud_ctrl as CC

s = CC._load_sessions()[0]
c = CC._client(s)
trans = c.get_transport()


def launch(arm):
    cmd = (
        "cd ~/pi && mkdir -p runs/cloud/%s && "
        "setsid bash deploy/cloud_run_arm.sh %s 80000 runs/cloud/%s 90000000 "
        "> runs/cloud/%s/nohup.log 2>&1 < /dev/null & "
        "echo LAUNCHED_%s $!" % (arm, arm, arm, arm, arm)
    )
    ch = trans.open_session()
    ch.exec_command(cmd)
    time.sleep(3)
    out = ""
    try:
        if ch.recv_ready():
            out = ch.recv(4096).decode(errors="replace")
    except Exception as e:
        out = repr(e)
    print(arm, "->", out.strip()[:120], flush=True)
    try:
        ch.close()
    except Exception:
        pass


for arm in ("dit", "mmdit"):
    launch(arm)

c.close()
print("DONE launching dit + mmdit")
