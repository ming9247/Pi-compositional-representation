"""轮询多个 mission，任一达到 supplying/succeed 即退出（用于 5090/4090 任一来机即用）。
用法: python -u scripts/_watch_any.py id1 id2 ... --timeout 14400 --interval 20
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import importlib.util
spec = importlib.util.spec_from_file_location("cep", r"D:\Pi\scripts\cephalon_api.py")
cep = importlib.util.module_from_spec(spec); spec.loader.exec_module(cep)

args = sys.argv[1:]
timeout, interval = 14400, 20
ids = []
i = 0
while i < len(args):
    if args[i] == "--timeout":
        timeout = int(args[i+1]); i += 2
    elif args[i] == "--interval":
        interval = int(args[i+1]); i += 2
    else:
        ids.append(args[i]); i += 1

cfg = cep.load_cfg(cep.CFG_DEFAULT)
t0 = time.time(); last = {}
while time.time() - t0 < timeout:
    ready = None
    for mid in ids:
        r = cep.get_mission(cfg, mid)
        d = r.get("data", {}) if isinstance(r, dict) else {}
        st = d.get("state") or d.get("status")
        if last.get(mid) != st:
            print(f"[{int(time.time()-t0):5d}s] {mid} state={st}", flush=True)
            last[mid] = st
        if st in ("supplying", "succeed"):
            ready = (mid, d, st)
        elif st in ("failed", "canceled"):
            print(f"[{int(time.time()-t0):5d}s] {mid} terminal {st}", flush=True)
    if ready:
        mid, d, st = ready
        print("READY " + json.dumps({"id": mid, "state": st, "urls": d.get("urls"),
              "username": d.get("username"), "password": d.get("password"),
              "gpu_version": d.get("gpu_version"), "gpu_num": d.get("gpu_num")}, ensure_ascii=False), flush=True)
        sys.exit(0)
    time.sleep(interval)
print("TIMEOUT", flush=True); sys.exit(2)
