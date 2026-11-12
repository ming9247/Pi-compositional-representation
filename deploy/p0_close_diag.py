import sys, json, urllib.request, urllib.error
sys.path.insert(0, r"D:\Pi\scripts")
import cephalon_api as cap
cfg = cap.load_cfg(cap.CFG_DEFAULT)
base = cfg["base_url"].rstrip("/")

def raw(method, path, body=None):
    body_s = cap.canon_body(body)
    h = {"Hmac-Key": cfg["hmac_key"], "Hmac": cap.sign(path, body, cfg["hmac_secret"])}
    if body_s:
        h["Content-Type"] = "application/json"
    data = body_s.encode("utf-8") if body_s else None
    tok = cfg.get("authorization_token", "")
    if tok:
        h["Authorization"] = "Bearer " + tok
    req = urllib.request.Request(base + path, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            b = r.read()
            return r.status, b
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:
        return -1, repr(e).encode()

for mid in ["2120038490839846912", "2120095348190400512"]:
    st, b = raw("PUT", "/cephalon/user-center/v1/user/missions/close/batch", {"ids": [mid]})
    print(f"close {mid}: HTTP {st} len {len(b)} body={b[:500]!r}")
