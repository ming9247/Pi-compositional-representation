"""自动启动器：在 queued 的多台 mission 里，谁先供应就用谁跑 π 一臂。
- 轮询 ids 直到某台 state ∈ supplying/succeed（或超时）
- 关掉其余仍在排队的（释放占位）
- 上传 bundle -> 解包 -> nohup 后台起 pi 训练
- 打印 LAUNCHED 与连接信息，写 runs/cloud/cloud_sessions.json，退出（训练在远端后台跑）
用 .venv python 运行。
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
import cephalon_api as C  # noqa
import paramiko  # noqa

CFG = C.load_cfg(r"D:\Pi\secrets\cephalon.json")
WORK = r"D:\Pi\runs\cloud"
ANY_FILE = os.path.join(WORK, "cloud_any.json")
SESS_FILE = os.path.join(WORK, "cloud_sessions.json")
BUNDLE = r"D:\Pi\runs\upload\pi_bundle.tgz"

ARM = os.environ.get("ARM", "pi")
STEPS = os.environ.get("STEPS", "80000")
OUT = os.environ.get("OUT", "runs/cloud/pi")
TIMEOUT_H = float(os.environ.get("TIMEOUT_H", "4"))
POLL = 15


def parse_hostport(urls):
    if isinstance(urls, list):
        urls = urls[0] if urls else ""
    s = str(urls).strip().split("//")[-1].split("/")[0]
    if ":" in s:
        h, p = s.rsplit(":", 1)
        try:
            return h, int(p)
        except ValueError:
            return h, 22
    return s, 22


def main():
    ids = json.load(open(ANY_FILE))["ids"]
    print(f"[auto] racing {len(ids)} missions for arm={ARM}: {ids}", flush=True)
    deadline = time.time() + TIMEOUT_H * 3600
    winner = None
    done = set()
    while time.time() < deadline:
        for mid in list(ids):
            if mid in done:
                continue
            try:
                d = C.get_mission(CFG, mid).get("data", {}) or {}
            except Exception as e:
                print(f"  [{mid}] query err {e!r}", flush=True); continue
            st = d.get("state")
            if st in ("supplying", "succeed"):
                winner = (mid, d); break
            if st in ("failed", "canceled", "done"):
                print(f"  [{mid}] dead state={st}, drop", flush=True); done.add(mid)
        if winner:
            break
        print(f"[auto] ...queued {int(time.time()-(deadline-TIMEOUT_H*3600))}s  states="
              + ",".join(f"{m[-4:]}:{C.get_mission(CFG,m).get('data',{}).get('state')}" for m in ids if m not in done),
              flush=True)
        time.sleep(POLL)

    if not winner:
        print("[auto] TIMEOUT: no mission supplied", flush=True); return

    mid, d = winner
    host, port = parse_hostport(d.get("urls"))
    user, pw = d.get("username"), d.get("password")
    print(f"[auto] WINNER {mid} {host}:{port} user={user} gpu={d.get('gpu_version')}", flush=True)

    # 关掉其余仍在排队的
    losers = [x for x in ids if x != mid]
    try:
        print("[auto] close losers:", C.close_missions(CFG, losers), flush=True)
    except Exception as e:
        print("[auto] close losers err", e, flush=True)

    # 连接 + 部署
    cli = paramiko.SSHClient(); cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(hostname=host, port=int(port), username=user, password=pw or None,
                timeout=30, banner_timeout=40, auth_timeout=40)
    print("[auto] uploading bundle ...", flush=True)
    sftp = cli.open_sftp(); sftp.put(BUNDLE, "pi_bundle.tgz"); sftp.close()

    def run(cmd, timeout=600):
        ch = cli.get_transport().open_session(); ch.exec_command(cmd)
        out = ch.makefile("rb").read().decode(errors="replace"); rc = ch.recv_exit_status()
        return rc, out

    rc, o = run("mkdir -p ~/pi && tar xzf ~/pi_bundle.tgz -C ~/pi && echo OK && ls ~/pi", 900)
    print(f"[auto] extract rc={rc} {o.strip()[:200]}", flush=True)

    rc, o = run("python3 -c \"import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')\" 2>&1", 120)
    print(f"[auto] box python: {o.strip()}", flush=True)

    cmd = (f"cd ~/pi && mkdir -p {OUT} && nohup bash deploy/cloud_run_arm.sh "
           f"{ARM} {STEPS} {OUT} > {OUT}/nohup.log 2>&1 & echo PID $!")
    rc, o = run(cmd, 60)
    print(f"[auto] start rc={rc} {o.strip()}", flush=True)

    json.dump([{"mid": mid, "host": host, "port": port, "user": user, "pw": pw,
                "gpu": d.get("gpu_version"), "out": OUT, "arm": ARM}],
              open(SESS_FILE, "w"), ensure_ascii=False, indent=2)
    print(f"[auto] LAUNCHED arm={ARM} on {mid} {host}:{port}; session saved", flush=True)
    cli.close()


if __name__ == "__main__":
    main()
