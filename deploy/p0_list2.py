import sys, json, urllib.request, urllib.error
sys.path.insert(0, r"D:\Pi\scripts")
import cephalon_api as cap
cfg = cap.load_cfg(cap.CFG_DEFAULT)
base = cfg["base_url"].rstrip("/")
P = cfg["mission_prefix"]

def raw(method, path):
    url = base + path
    body_s = cap.canon_body(None)
    h = {"Hmac-Key": cfg["hmac_key"], "Hmac": cap.sign(path, None, cfg["hmac_secret"])}
    tok = cfg.get("authorization_token", "")
    if tok:
        h["Authorization"] = "Bearer " + tok
    req = urllib.request.Request(url, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, r.read().decode("utf-8", "replace")[:800]
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:800]
    except Exception as e:
        return -1, repr(e)[:200]

print("URL", base + P + "?PageIndex=1&PageSize=50")
for method, path in [
    ("GET", P + "?PageIndex=1&PageSize=50&Type=ssh_time"),
    ("GET", P + "/batch"),
    ("GET", P + "?PageIndex=1&PageSize=50"),
]:
    st, body = raw(method, path)
    print(f"\n== {method} {path} -> HTTP {st}\n{body}")
