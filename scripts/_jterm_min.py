import json, re, time, urllib.parse, urllib.request, http.cookiejar
import websocket
BASE="http://wp08.unicorn.org.cn:17376"; PW="cephalon"
cj=http.cookiejar.CookieJar(); op=urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
def req(p,data=None,h=None,m=None):
    return op.open(urllib.request.Request(BASE+p,data=data,headers=h or {},method=m),timeout=20)
html=req("/login").read().decode("utf-8","replace")
xsrf=re.search(r'name="_xsrf"\s+value="([^"]+)"',html).group(1)
req("/login?next=%2Flab",urllib.parse.urlencode({"_xsrf":xsrf,"password":PW,"username":"admin"}).encode(),
    {"Content-Type":"application/x-www-form-urlencoded"},"POST")
ch="; ".join(f"{c.name}={c.value}" for c in cj)
x=next(c.value for c in cj if c.name=="_xsrf")
r=req("/api/terminals",b"{}",{"Content-Type":"application/json","X-XSRFToken":x,"Cookie":ch},"POST")
name=json.loads(r.read())["name"]; print("term",name)
ws=websocket.create_connection(BASE.replace("http","ws")+f"/terminals/websocket/{name}",timeout=15,
    header=[f"Cookie: {ch}",f"Origin: {BASE}"])
# drain initial
t=time.time()
while time.time()-t<2:
    try: print("INIT",repr(ws.recv()))
    except Exception: break
ws.send(json.dumps(["stdin","echo AAA; echo BBB; echo CCC\n"]))
t=time.time()
while time.time()-t<15:
    try:
        m=ws.recv(); print("MSG",repr(m))
        if "CCC" in m: break
    except Exception as e:
        print("ERR",e); break
ws.close()
