"""一次性：用 Cephalon API 创建排队 SSH 5090（token 失效时先试 HMAC-only）。"""
import json
import sys
import time

sys.path.insert(0, r"D:\Pi\scripts")
import cephalon_api as C  # noqa: E402

CFG = r"D:\Pi\secrets\cephalon.json"
cfg = C.load_cfg(CFG)

print("=== load-balance (HMAC only) ===")
r = C.call(cfg, "GET", cfg["load_balance_prefix"], host=cfg["load_balance_base"], auth=False)
print(json.dumps(r, ensure_ascii=False)[:600])

body = {"batch_size": 1, "type": "ssh", "gpu_version": "RTX5090", "gpu_num": 1}
print("\n=== create ssh RTX5090 (HMAC only) ===")
r2 = C.call(cfg, "POST", C.mission_path(cfg, "/batch"), body, auth=False)
print(json.dumps(r2, ensure_ascii=False)[:1500])

if r2.get("code") != 20000:
    print("\n=== retry create (with Bearer) ===")
    r3 = C.call(cfg, "POST", C.mission_path(cfg, "/batch"), body, auth=True)
    print(json.dumps(r3, ensure_ascii=False)[:1500])
    r2 = r3

if r2.get("code") == 20000:
    C._save_state({"ids": r2.get("data"), "type": "ssh", "gpu": "RTX5090", "num": 1,
                   "created_at": time.time()})
    print("\nSAVED to", C.STATE, "ids=", r2.get("data"))
