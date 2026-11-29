"""本机后台：轮询服务器 finalize.log，等 RESULTS_READY 后回传 results/ckpt，再 close 机器。
持久连接（复用，错误才重连）+ 5 分钟轮询，减少 SSH 握手。结束会通知。
"""
import os
import sys
import time

import paramiko

sys.path.insert(0, r"D:\Pi\scripts")
import cephalon_api as cap  # noqa: E402

HOST = os.environ["M3_HOST"]
PORT = int(os.environ["M3_PORT"])
USER = os.environ["M3_USER"]
PASS = os.environ["M3_PASS"]
MID = "2126262152618827776"
REMOTE = "/home/JU4Emd/pi/runs/scale/cloud"
LOCAL = r"D:\Pi\runs\scale\cloud"
os.makedirs(LOCAL, exist_ok=True)

_CLIENT = None


def connect():
    last = None
    for k in range(8):
        try:
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect(HOST, port=PORT, username=USER, password=PASS, timeout=45,
                      banner_timeout=60, auth_timeout=45)
            return c
        except Exception as e:
            last = e
            print(time.strftime("%H:%M:%S"), "connect retry", k, type(e).__name__, flush=True)
            time.sleep(8 + 6 * k)
    raise last


def get_client():
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = connect()
    return _CLIENT


def drop_client():
    global _CLIENT
    try:
        _CLIENT.close()
    except Exception:
        pass
    _CLIENT = None


def runout(cmd, t=60):
    c = get_client()
    _, o, _ = c.exec_command(cmd, timeout=t)
    return o.read().decode("utf-8", "replace")


def main():
    deadline = time.time() + 30 * 3600
    ready = False
    while time.time() < deadline:
        try:
            out = runout(
                "grep -q RESULTS_READY %s/finalize.log && echo ZZ_READY; "
                "grep -q TRAIN_NOT_DONE_TIMEOUT %s/finalize.log && echo ZZ_TIMEOUT; "
                "grep -q 'loss nan' %s/train.log && echo ZZ_NAN; "
                "tail -n 1 %s/finalize.log; tail -n 1 %s/train.log"
                % (REMOTE, REMOTE, REMOTE, REMOTE, REMOTE),
            )
        except Exception as e:
            print(time.strftime("%H:%M:%S"), "poll err", type(e).__name__, flush=True)
            drop_client()
            time.sleep(30)
            continue
        print(time.strftime("%H:%M:%S"), out.replace("\n", " | "), flush=True)
        if "ZZ_READY" in out:
            ready = True
            break
        if "ZZ_NAN" in out:
            print("TRAIN_NAN_ALERT", flush=True)
            drop_client()
            return
        if "ZZ_TIMEOUT" in out:
            print("FINALIZE_TIMEOUT", flush=True)
            drop_client()
            return
        time.sleep(300)
    if not ready:
        print("POLL_DEADLINE", flush=True)
        return

    print("RESULTS_READY -> fetching", flush=True)
    try:
        c = get_client()
        sftp = c.open_sftp()

        def get(rem, loc):
            try:
                os.makedirs(os.path.dirname(loc), exist_ok=True)
                sftp.get(rem, loc)
                print("got", rem.split("/")[-1], os.path.getsize(loc), flush=True)
            except Exception as e:
                print("skip", rem, type(e).__name__, flush=True)

        for f in ["results_scale.tar.gz", "kid_clip_by_step.json", "train.log",
                  "loss.csv", "val_loss.csv"]:
            get(REMOTE + "/" + f, os.path.join(LOCAL, f))
        for a in ["pi_327m_s0", "dit_314m_s0"]:
            for f in ["model_best.pt", "loss.csv", "val_loss.csv"]:
                get(REMOTE + "/" + a + "/" + f, os.path.join(LOCAL, a, f))
        sftp.close()
        drop_client()
        print("FETCH_DONE", flush=True)
    except Exception as e:
        print("FETCH_ERR", type(e).__name__, e, flush=True)

    try:
        cfg = cap.load_cfg(r"D:\Pi\secrets\cephalon.json")
        r = cap.close_missions(cfg, [MID])
        print("CLOSE_RESULT", str(r)[:300], flush=True)
    except Exception as e:
        print("CLOSE_ERR", type(e).__name__, e, flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
