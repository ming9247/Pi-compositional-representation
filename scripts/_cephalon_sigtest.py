"""签名变体穷举：找出能让 create 返回 20000 的签名方式（错签只 401、不建任务不计费）。"""
import hashlib, hmac, json, urllib.request, urllib.error

cfg = json.load(open(r"D:\Pi\secrets\cephalon.json", encoding="utf-8"))
KEY, SECRET = cfg["hmac_key"], cfg["hmac_secret"]
HOST = "https://prod.unicorn.org.cn"
BODY = {"batch_size": 1, "type": "ssh", "gpu_version": "RTX4090", "gpu_num": 1}
BODY_S = json.dumps(BODY, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
PATH = "/cephalon/user-center/v1/user/missions/batch"
URL = HOST + PATH


def sig(uri_str, key_used, encode_msg=True):
    str_data = uri_str + BODY_S
    msg = json.dumps(str_data, ensure_ascii=False) if encode_msg else str_data
    return hmac.new(key_used.encode(), msg.encode(), hashlib.sha256).hexdigest()


def try_create(name, hmac_val):
    data = BODY_S.encode()
    headers = {"Hmac-Key": KEY, "Hmac": hmac_val, "Content-Type": "application/json"}
    req = urllib.request.Request(URL, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            j = json.load(r)
    except urllib.error.HTTPError as e:
        try:
            j = json.loads(e.read().decode())
        except Exception:
            j = {"code": e.code}
    except Exception as e:
        j = {"code": -1, "msg": repr(e)[:120]}
    print(f"{name:55s} -> code={j.get('code')} msg={j.get('msg')} data={j.get('data')}")
    return j


variants = []
for uiname, uri in [("PATH", PATH), ("URL", URL), ("PATH_noprefix", "/user-center/v1/user/missions/batch")]:
    for kname, k in [("secret64", SECRET), ("key32", KEY)]:
        for enc in [True, False]:
            nm = f"{uiname}|{kname}|jsonenc={enc}"
            variants.append((nm, sig(uri, k, enc)))

ok = None
for nm, hv in variants:
    j = try_create(nm, hv)
    if j.get("code") == 20000:
        ok = (nm, hv, j)
        break

print("\nRESULT:", "FOUND " + ok[0] if ok else "NONE WORKED (still 401/all)")
if ok:
    print("ids:", ok[2].get("data"), " hmac:", ok[1])
