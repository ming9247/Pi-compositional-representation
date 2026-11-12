import sys, json
sys.path.insert(0, r"D:\Pi\scripts")
import cephalon_api as cap
cfg = cap.load_cfg(cap.CFG_DEFAULT)
P = cfg["mission_prefix"]

# 1) 关掉误建的任务
print("== close accidental 2120095348190400512 ==")
print(json.dumps(cap.close_missions(cfg, ["2120095348190400512"]), ensure_ascii=False)[:400])

# 2) 仅用 GET 尝试真正的列表接口（只读，安全）
for q in [
    "?PageIndex=1&PageSize=50&Type=ssh_time",
    "?PageIndex=1&PageSize=50&Type=jp_time",
    "?PageIndex=1&PageSize=50",
]:
    r = cap.call(cfg, "GET", P + q)
    print("== GET", q, "=>", json.dumps(r, ensure_ascii=False)[:900])
