"""轮询多个 mission id，返回第一个 supplying 的会话并写入 cloud_sessions.json。
用法：python deploy/wait_any.py <id1> <id2> ...
"""
import json
import sys
import time

sys.path.insert(0, r"D:\Pi\deploy")
import cloud_ctrl as CC
import cephalon_api as C

CFG = C.load_cfg(r"D:\Pi\secrets\cephalon.json")
ids = sys.argv[1:]
t0 = time.time()
while time.time() - t0 < 1500:
    for mid in list(ids):
        r = C.get_mission(CFG, mid)
        d = r.get("data", {}) if isinstance(r, dict) else {}
        st = d.get("state") or d.get("status")
        gpu = d.get("gpu_version")
        if st in ("supplying", "succeed"):
            host, port = CC._parse_hostport(d.get("urls"))
            sess = [{"mid": mid, "host": host, "port": port, "user": d.get("username"),
                     "pw": d.get("password"), "gpu": gpu, "urls_raw": d.get("urls")}]
            json.dump(sess, open(CC.SESS_FILE, "w"), ensure_ascii=False, indent=2)
            print(f"READY {mid} gpu={gpu} {host}:{port} user={sess[0]['user']}")
            print("other ids still waiting; remember to close losers:", [x for x in ids if x != mid])
            sys.exit(0)
        if st in ("failed", "canceled"):
            print(f"[{int(time.time()-t0)}s] {mid} failed/canceled"); ids.remove(mid)
    print(f"  ...waiting {len(ids)}  {int(time.time()-t0)}s", flush=True)
    time.sleep(10)
print("TIMEOUT waiting")
sys.exit(2)
