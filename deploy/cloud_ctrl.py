"""云端 3 臂编排控制：create / wait / deploy / start / status / logs / fetch / close。
用 .venv python 运行。凭证读 secrets/cephalon.json；会话写 runs/cloud/cloud_sessions.json。

用法：
  python cloud_ctrl.py create 3
  python cloud_ctrl.py wait            # 轮询直到 supplying，打印 host/port/user
  python cloud_ctrl.py deploy          # 上传 bundle 到每台并解包
  python cloud_ctrl.py start pi 80000  # 每台按名字启动一臂（可多次指定不同 arm/out）
  python cloud_ctrl.py status          # 看每台 train.log 尾部
  python cloud_ctrl.py close           # 关闭全部
"""
from __future__ import annotations
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
import cephalon_api as C  # noqa
import paramiko  # noqa

CFG = C.load_cfg(r"D:\Pi\secrets\cephalon.json")
WORK = r"D:\Pi\runs\cloud"
MISS_FILE = os.path.join(WORK, "cloud_missions.json")
SESS_FILE = os.path.join(WORK, "cloud_sessions.json")
BUNDLE = r"D:\Pi\runs\upload\pi_bundle.tgz"


def _parse_hostport(urls):
    """urls 可能是 str / list / 带 scheme / 字符串化的列表。返回 (host, port)。"""
    if isinstance(urls, list):
        urls = urls[0] if urls else ""
    s = str(urls).strip()
    # 兼容 '["host:port"]' / "['host:port']" 这种字符串化列表
    s = s.strip("[]").strip().strip('"').strip("'")
    if not s:
        return "", 0
    s = s.split("//")[-1]           # 去 scheme
    s = s.split("/")[0]
    if ":" in s:
        h, p = s.rsplit(":", 1)
        try:
            return h.strip('"').strip("'"), int(p.strip('"').strip("'"))
        except ValueError:
            return h, 22
    return s, 22


def cmd_create(n):
    r = C.create_missions(CFG, type_="ssh_time", gpu="RTX5090", gpu_num=1, batch_size=n)
    print(json.dumps(r, ensure_ascii=False)[:1200])
    if r.get("code") == 20000:
        ids = r.get("data")
        if isinstance(ids, dict):
            ids = ids.get("ids") or ids.get("list") or ids
        ids = [str(x) for x in (ids if isinstance(ids, list) else [ids])]
        os.makedirs(WORK, exist_ok=True)
        json.dump({"ids": ids, "created": time.time()}, open(MISS_FILE, "w"), ensure_ascii=False)
        print("SAVED ids:", ids)
    else:
        print("!! create failed")


def _load_ids():
    return json.load(open(MISS_FILE))["ids"]


def cmd_wait(timeout=1500, interval=8):
    ids = _load_ids()
    sessions, pend = [], set(ids)
    t0 = time.time()
    while pend and time.time() - t0 < timeout:
        for mid in list(pend):
            r = C.get_mission(CFG, mid)
            d = r.get("data", {}) if isinstance(r, dict) else {}
            st = d.get("state") or d.get("status")
            if st in ("supplying", "succeed"):
                host, port = _parse_hostport(d.get("urls"))
                sess = {"mid": mid, "host": host, "port": port,
                        "user": d.get("username"), "pw": d.get("password"),
                        "gpu": d.get("gpu_version"), "urls_raw": d.get("urls")}
                sessions.append(sess)
                print(f"READY {mid} {host}:{port} user={sess['user']} urls={d.get('urls')}")
                pend.discard(mid)
            elif st in ("failed", "canceled"):
                print(f"FAIL {mid} state={st}")
                pend.discard(mid)
        if pend:
            print(f"  ...waiting {len(pend)}/{len(ids)}  {int(time.time()-t0)}s")
            time.sleep(interval)
    json.dump(sessions, open(SESS_FILE, "w"), ensure_ascii=False, indent=2)
    print(f"SAVED sessions -> {SESS_FILE} ({len(sessions)} ready)")
    for s in sessions:
        print("  ", s["mid"], s["host"], s["port"], s["user"])


def _load_sessions():
    return json.load(open(SESS_FILE))


def _client(s):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(hostname=s["host"], port=int(s["port"]), username=s["user"],
              password=s["pw"] or None, timeout=60, banner_timeout=90, auth_timeout=90)
    return c


def _run(c, cmd, timeout=180):
    ch = c.get_transport().open_session()
    ch.exec_command(cmd)
    out = ch.makefile("rb").read().decode(errors="replace")
    rc = ch.recv_exit_status()
    return rc, out


def cmd_deploy():
    sess = _load_sessions()
    for s in sess:
        try:
            c = _client(s)
            sftp = c.open_sftp()
            sftp.put(BUNDLE, "pi_bundle.tgz")
            sftp.close()
            rc, out = _run(c, "mkdir -p ~/pi && tar xzf ~/pi_bundle.tgz -C ~/pi && "
                              "echo OK && ls ~/pi | head", timeout=300)
            print(f"[{s['mid']}] deploy rc={rc}: {out.strip()[:200]}")
            c.close()
        except Exception as e:
            print(f"[{s['mid']}] deploy ERROR {e!r}")


def cmd_start(arm, steps, out, params=90000000):
    sess = _load_sessions()
    for s in sess:
        try:
            c = _client(s)
            cmd = (f"cd ~/pi && mkdir -p {out} && nohup bash deploy/cloud_run_arm.sh "
                   f"{arm} {steps} {out} {params} > {out}/nohup.log 2>&1 & echo PID $!")
            rc, o = _run(c, cmd, timeout=60)
            print(f"[{s['mid']}] start {arm} rc={rc}: {o.strip()}")
            c.close()
        except Exception as e:
            print(f"[{s['mid']}] start ERROR {e!r}")


def cmd_status(out, tail=8):
    sess = _load_sessions()
    for s in sess:
        try:
            c = _client(s)
            rc, o = _run(c, f"tail -n {tail} ~/pi/{out}/train.log 2>/dev/null; "
                            f"echo '--- gpu ---'; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader")
            print(f"===== {s['mid']} {s['host']} =====\n{o.strip()}\n")
            c.close()
        except Exception as e:
            print(f"[{s['mid']}] status ERROR {e!r}")


def cmd_fetch(out, local_root=r"D:\Pi\runs\cloud"):
    sess = _load_sessions()
    for s in sess:
        try:
            c = _client(s)
            sftp = c.open_sftp()
            dst = os.path.join(local_root, f"box_{s['mid']}")
            os.makedirs(dst, exist_ok=True)
            for fn in ("train.log", "loss.csv", "model.pt", "ckpt.pt"):
                try:
                    sftp.get(f"~/pi/{out}/{fn}", os.path.join(dst, fn))
                    print(f"[{s['mid']}] got {fn}")
                except Exception:
                    pass
            sftp.close(); c.close()
        except Exception as e:
            print(f"[{s['mid']}] fetch ERROR {e!r}")


def cmd_close():
    ids = _load_ids()
    print(json.dumps(C.close_missions(CFG, ids), ensure_ascii=False)[:800])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("create"); p.add_argument("n", type=int, default=3, nargs="?")
    sub.add_parser("wait")
    sub.add_parser("deploy")
    p = sub.add_parser("start"); p.add_argument("arm"); p.add_argument("steps"); p.add_argument("out"); p.add_argument("--params", type=int, default=90000000)
    p = sub.add_parser("status"); p.add_argument("out", nargs="?", default="runs/cloud/pi")
    p = sub.add_parser("fetch"); p.add_argument("out", nargs="?", default="runs/cloud/pi")
    sub.add_parser("close")
    a = ap.parse_args()
    if a.cmd == "create": cmd_create(a.n)
    elif a.cmd == "wait": cmd_wait()
    elif a.cmd == "deploy": cmd_deploy()
    elif a.cmd == "start": cmd_start(a.arm, a.steps, a.out, a.params)
    elif a.cmd == "status": cmd_status(a.out)
    elif a.cmd == "fetch": cmd_fetch(a.out)
    elif a.cmd == "close": cmd_close()


if __name__ == "__main__":
    main()
