import json, sys
sys.path.insert(0, r"D:\Pi\scripts")
import cephalon_api as C
cfg = C.load_cfg(r"D:\Pi\secrets\cephalon.json")
for mid in ["2120038490839846912"]:
    r = C.get_mission(cfg, mid)
    print("=== mission", mid, "===")
    print(json.dumps(r, ensure_ascii=False, indent=2)[:2000])
