"""后台监控远端训练：轮询 train_full.log，增量打印进度；训练进程结束后退出并打印尾部。

作为本机后台任务运行（.venv python，paramiko）。连接参数读 deploy/ssh_session.json。
用法： python monitor_train.py [--log train_full.log]
"""
from __future__ import annotations
import json, os, sys, time, logging
import paramiko

logging.getLogger("paramiko").setLevel(logging.CRITICAL)
logging.getLogger("paramiko.transport").setLevel(logging.CRITICAL)

HERE = os.path.dirname(os.path.abspath(__file__))
SESS = os.path.join(HERE, "ssh_session.json")


def conn():
    d = json.load(open(SESS, encoding="utf-8"))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(hostname=d["host"], port=int(d["port"]), username=d["user"],
              password=d.get("password"), timeout=20, banner_timeout=20, auth_timeout=20)
    return c


def run(c, cmd, timeout=30):
    ch = c.get_transport().open_session()
    ch.exec_command(cmd)
    ch.settimeout(timeout)
    out = ch.makefile("rb")
    data = out.read().decode(errors="replace")
    rc = ch.recv_exit_status()
    return rc, data


def main():
    log = "train_full.log"
    if "--log" in sys.argv:
        log = sys.argv[sys.argv.index("--log") + 1]
    last = 0
    first = True
    done = False
    t0 = time.time()
    while not done:
        try:
            c = conn()
            # 进程是否还在
            rc, ps = run(c, "pgrep -f train_v2_fast.py | head")
            alive = ps.strip() != ""
            # 增量行
            rc, total = run(c, f"wc -l < /home/RakSol/pi/{log} 2>/dev/null || echo 0")
            n = int(total.strip() or 0)
            if first:
                last = n          # 首次只从当前行开始，不回放历史
                first = False
            if n > last:
                rc, chunk = run(c, f"tail -n +{last+1} /home/RakSol/pi/{log}")
                sys.stdout.write(chunk); sys.stdout.flush()
                last = n
            c.close()
            if not alive:
                # 再读一次确保拿到尾部
                c = conn()
                rc, chunk = run(c, f"tail -n 8 /home/RakSol/pi/{log}")
                sys.stdout.write(chunk); sys.stdout.flush()
                c.close()
                print(f"\n[MONITOR] training process ended after {time.time()-t0:.0f}s")
                done = True
                break
        except Exception as e:
            print(f"[MONITOR] poll error: {e!r}", flush=True)
        time.sleep(60)
    print("[MONITOR] DONE")


if __name__ == "__main__":
    main()
