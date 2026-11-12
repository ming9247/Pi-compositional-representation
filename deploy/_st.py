import sys, json
sys.path.insert(0, r"D:\Pi\scripts")
import cephalon_api as C
cfg=C.load_cfg(r"D:\Pi\secrets\cephalon.json")
ids=["2120160309701906432","2120160309701906433","2120160309701906434"]
for mid in ids:
    d=C.get_mission(cfg,mid).get("data",{})
    print(mid,"state=",d.get("state"),"status=",d.get("status"),"urls=",repr(d.get("urls")),"user=",d.get("username"),"gpu=",d.get("gpu_version"))
