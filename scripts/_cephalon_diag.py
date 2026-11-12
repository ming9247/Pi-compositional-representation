import hashlib, hmac, json, urllib.request, urllib.error
cfg = json.load(open(r"D:\Pi\secrets\cephalon.json", encoding="utf-8"))
KEY, SECRET = cfg["hmac_key"], cfg["hmac_secret"]
URL = "https://prod.unicorn.org.cn/cephalon/user-center/v1/user/missions/batch"
BODY = json.dumps({"batch_size":1,"type":"ssh","gpu_version":"RTX4090","gpu_num":1}, sort_keys=True, separators=(",",":"))
PATH = "/cephalon/user-center/v1/user/missions/batch"
sig = hmac.new(SECRET.encode(), json.dumps(PATH+BODY, ensure_ascii=False).encode(), hashlib.sha256).hexdigest()

def go(name, headers):
    data = BODY.encode()
    req = urllib.request.Request(URL, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            print(name, "->", r.status, dict(r.headers).get("Content-Type"), r.read()[:200])
    except urllib.error.HTTPError as e:
        body = e.read()[:300]
        print(name, "-> HTTP", e.code, "| server:", e.headers.get("Server"), "| body:", body)

go("A hmac only        ", {"Hmac-Key":KEY,"Hmac":sig,"Content-Type":"application/json"})
go("B no auth no hmac   ", {"Content-Type":"application/json"})
go("C hmac + dummy Bearer", {"Hmac-Key":KEY,"Hmac":sig,"Content-Type":"application/json","Authorization":"Bearer dummy"})
go("D dummy Bearer only ", {"Content-Type":"application/json","Authorization":"Bearer dummy"})
