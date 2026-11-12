import sys, json, time, os
sys.path.insert(0, r"D:\Pi\scripts")
import cephalon_api as C
cfg=C.load_cfg(r"D:\Pi\secrets\cephalon.json")
mf=r"D:\Pi\runs\cloud\cloud_missions.json"
ids=json.load(open(mf))["ids"]
keep=ids[0]; drop=ids[1:]
print("keep:",keep," close:",drop)
r=C.close_missions(cfg, drop)
print("close resp:", json.dumps(r, ensure_ascii=False)[:300])
json.dump({"ids":[keep],"created":time.time()}, open(mf,"w"), ensure_ascii=False)
print("missions file now:", json.load(open(mf))["ids"])
