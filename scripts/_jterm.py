import json, re, sys, urllib.parse, urllib.request, http.cookiejar
import websocket

BASE = "http://wp08.unicorn.org.cn:17376"
PASSWORD = "cephalon"

cj = http.cookiejar.CookieJar()
op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))

def req(path, data=None, headers=None, method=None):
    url = BASE + path
    r = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    return op.open(r, timeout=20)

# login
html = req("/login").read().decode("utf-8", "replace")
m = re.search(r'name="_xsrf"\s+value="([^"]+)"', html)
xsrf = m.group(1) if m else ""
print("xsrf:", bool(xsrf))
body = urllib.parse.urlencode({"_xsrf": xsrf, "password": PASSWORD, "username": "admin"}).encode()
try:
    resp = req("/login?next=%2Flab", data=body, headers={"Content-Type": "application/x-www-form-urlencoded"}, method="POST")
    print("login status", resp.status)
except urllib.error.HTTPError as e:
    print("login http", e.code)
cookie_hdr = "; ".join(f"{c.name}={c.value}" for c in cj)
print("cookies:", [c.name for c in cj])

# term create
x = next((c.value for c in cj if c.name == "_xsrf"), "")
h = {"Content-Type": "application/json", "X-XSRFToken": x, "Cookie": cookie_hdr}
r = req("/api/terminals", data=b"{}", headers=h, method="POST")
term = json.loads(r.read().decode())
name = term.get("name")
print("terminal:", term)

ws_candidates = [f"/terminals/websocket/{name}", f"/api/terminals/websocket/{name}"]
ws = None
for cand in ws_candidates:
    try:
        ws = websocket.create_connection(BASE.replace("http", "ws") + cand, timeout=30,
                                         header=[f"Cookie: {cookie_hdr}", f"Origin: {BASE}"])
        print("ws connected:", cand); break
    except Exception as e:
        print("ws fail", cand, "->", str(e)[:80])
if ws is None:
    sys.exit(2)
cmd = ("echo __START__; whoami; pwd; python3 -V; nvidia-smi -L 2>&1 | head -2; "
       "python3 -c 'import torch;print(\"TORCH\",torch.__version__,torch.cuda.is_available())' 2>&1 | tail -2; "
       "python3 -c 'import diffusers,transformers;print(\"DIFF\",diffusers.__version__,transformers.__version__)' 2>&1 | tail -2; "
       "df -h . | tail -1; free -g | head -2; echo __DONE__\n")
ws.send(json.dumps(["stdin", cmd]))
buf = ""
import time
t0 = time.time()
while time.time() - t0 < 90:
    try:
        msg = ws.recv()
    except Exception as e:
        print("recv err", e); break
    try:
        arr = json.loads(msg)
        if isinstance(arr, list) and len(arr) == 2 and isinstance(arr[0], str):
            if arr[0] == "stdout":
                buf += arr[1]
            elif arr[0] == "disconnect":
                print("disconnect msg"); break
        else:
            buf += str(arr)
    except Exception:
        buf += str(msg)
    if "__DONE__" in buf:
        break
print("----- terminal output -----")
print(buf)
ws.close()
