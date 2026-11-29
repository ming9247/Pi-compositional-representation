"""轮询 mission 状态（简洁、不缓冲），供后台运行。用法: python -u scripts/_watch_state.py <id> [timeout_s] [interval_s]"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import importlib.util
spec = importlib.util.spec_from_file_location("cep", r"D:\Pi\scripts\cephalon_api.py")
cep = importlib.util.module_from_spec(spec); spec.loader.exec_module(cep)

mid = sys.argv[1]
timeout = int(sys.argv[2]) if len(sys.argv) > 2 else 3600
interval = int(sys.argv[3]) if len(sys.argv) > 3 else 15
cfg = cep.load_cfg(cep.CFG_DEFAULT)
t0 = time.time(); last = None
while time.time() - t0 < timeout:
    r = cep.get_mission(cfg, mid)
    d = r.get("data", {}) if isinstance(r, dict) else {}
    st = d.get("state") or d.get("status")
    if st != last:
        print(f"[{int(time.time()-t0):4d}s] state={st} urls={d.get('urls')} user={d.get('username')} pass={d.get('password')}", flush=True)
        last = st
    if st in ("supplying", "succeed", "failed", "canceled"):
        print(json.dumps({k: d.get(k) for k in ("id","state","urls","username","password","gpu_version","gpu_num")}, ensure_ascii=False), flush=True)
        sys.exit(0 if st in ("supplying","succeed") else 1)
    time.sleep(interval)
print("TIMEOUT", flush=True); sys.exit(2)
