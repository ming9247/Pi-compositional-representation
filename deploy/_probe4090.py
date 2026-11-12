import sys, json, time
sys.path.insert(0, r"D:\Pi\scripts")
import cephalon_api as C
cfg=C.load_cfg(r"D:\Pi\secrets\cephalon.json")
# 现状 5090
d=C.get_mission(cfg,"2120160309701906432").get("data",{})
print("5090 …432 state=",d.get("state"))
# 探 1 台 4090
r=C.create_missions(cfg, type_="ssh_time", gpu="RTX4090", gpu_num=1, batch_size=1)
print("create4090:", json.dumps(r, ensure_ascii=False)[:200])
ids=r.get("data") or []
if ids:
    mid=ids[0]
    json.dump({"ids":[mid],"created":time.time()}, open(r"D:\Pi\runs\cloud\probe4090.json","w"))
    for i in range(6):
        time.sleep(10)
        dd=C.get_mission(cfg,mid).get("data",{})
        print(f"  4090 {mid} t={10*(i+1)}s state={dd.get('state')} urls={repr(dd.get('urls'))}")
        if dd.get("state") in ("supplying","succeed"):
            print("  4090 READY:", dd.get("username"), dd.get("password")); break
