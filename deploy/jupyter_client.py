"""通过 Jupyter Server REST + 终端 websocket 驱动云端实例（jp 镜像无裸 SSH 时用）。

能力：登录(cookie) / 上传文件(contents base64) / 建目录 / 在持久终端里执行命令并取回输出。

依赖：websocket-client（本机 .venv 已装）。
"""

from __future__ import annotations

import base64
import json
import os
import posixpath
import random
import re
import time
import urllib.parse
import urllib.request
import http.cookiejar

import websocket


class Jupyter:
    def __init__(self, base: str, password: str = "cephalon", user: str = "admin"):
        self.base = base.rstrip("/")
        self.cj = http.cookiejar.CookieJar()
        self.op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cj))
        html = self._raw("/login").read().decode("utf-8", "replace")
        m = re.search(r'name="_xsrf"\s+value="([^"]+)"', html)
        xsrf = m.group(1) if m else ""
        self._raw("/login?next=%2Flab",
                  data=urllib.parse.urlencode({"_xsrf": xsrf, "password": password, "username": user}).encode(),
                  headers={"Content-Type": "application/x-www-form-urlencoded"}, method="POST")
        self.xsrf = next((c.value for c in self.cj if c.name == "_xsrf"), "")
        self.cookie_hdr = "; ".join(f"{c.name}={c.value}" for c in self.cj)
        self._terminal = None

    def _raw(self, path, data=None, headers=None, method=None):
        return self.op.open(urllib.request.Request(self.base + path, data=data, headers=headers or {}, method=method),
                            timeout=60)

    def api(self, method, path, body=None):
        h = {"X-XSRFToken": self.xsrf, "Cookie": self.cookie_hdr}
        data = None
        if body is not None:
            h["Content-Type"] = "application/json"
            data = json.dumps(body).encode()
        r = self._raw(path, data=data, headers=h, method=method)
        txt = r.read().decode("utf-8", "replace")
        return json.loads(txt) if txt else {}

    # ---------- 文件 ----------
    def mkdir(self, path):
        """逐级创建目录（相对 Jupyter 根）。"""
        parts = [p for p in path.strip("/").split("/") if p]
        cur = ""
        for p in parts:
            cur = posixpath.join(cur, p) if cur else p
            try:
                self.api("PUT", "/api/contents/" + urllib.parse.quote(cur), {"type": "directory"})
            except Exception:
                pass

    def put_file(self, remote, local):
        self.mkdir(posixpath.dirname(remote))
        b64 = base64.b64encode(open(local, "rb").read()).decode()
        self.api("PUT", "/api/contents/" + urllib.parse.quote(remote),
                 {"type": "file", "format": "base64", "content": b64})
        return remote

    def get_text(self, remote):
        j = self.api("GET", "/api/contents/" + urllib.parse.quote(remote) + "?type=file&format=text&content=1")
        return j.get("content", "")

    # ---------- 内核（kernel 独立于客户端连接，断开后仍存活）----------
    def create_kernel(self):
        j = self.api("POST", "/api/kernels", {"name": "python3"})
        return j.get("id")

    def kernel_exec(self, code, timeout=120):
        import uuid as _uuid
        kid = self.create_kernel()
        sid = _uuid.uuid4().hex
        mid = _uuid.uuid4().hex
        ws = websocket.create_connection(
            self.base.replace("http", "ws") + f"/api/kernels/{kid}/channels",
            timeout=timeout + 30,
            header=[f"Cookie: {self.cookie_hdr}", f"Origin: {self.base}"])
        msg = {
            "header": {"msg_id": mid, "username": "", "session": sid,
                       "msg_type": "execute_request", "version": "5.3", "date": ""},
            "parent_header": {}, "metadata": {}, "channel": "shell", "buffers": [],
            "content": {"code": code, "silent": False, "store_history": False,
                        "user_expressions": {}, "allow_stdin": False, "stop_on_error": True},
        }
        ws.send(json.dumps(msg))
        text = ""
        t0 = time.time()
        try:
            while time.time() - t0 < timeout:
                try:
                    m = ws.recv()
                except Exception as e:
                    text += f"\n[recv err {e}]"; break
                arr = json.loads(m)
                ch = arr.get("channel"); h = arr.get("header", {}); c = arr.get("content", {})
                if ch == "iopub" and h.get("msg_type") == "stream":
                    text += c.get("text", "")
                if ch == "iopub" and h.get("msg_type") == "error":
                    text += "\n[ERROR] " + str(c.get("evalue"))
                if ch == "shell" and h.get("msg_type") == "execute_reply":
                    break
        finally:
            ws.close()
        return text, kid

    def kernel_fire(self, code, settle=1.0):
        """向新建 kernel 发一个执行请求后立即断开；kernel 会继续把该 cell 跑完（忙则不被 cull）。"""
        import uuid as _uuid
        kid = self.create_kernel()
        sid = _uuid.uuid4().hex
        mid = _uuid.uuid4().hex
        ws = websocket.create_connection(
            self.base.replace("http", "ws") + f"/api/kernels/{kid}/channels",
            timeout=30, header=[f"Cookie: {self.cookie_hdr}", f"Origin: {self.base}"])
        msg = {
            "header": {"msg_id": mid, "username": "", "session": sid,
                       "msg_type": "execute_request", "version": "5.3", "date": ""},
            "parent_header": {}, "metadata": {}, "channel": "shell", "buffers": [],
            "content": {"code": code, "silent": True, "store_history": False,
                        "user_expressions": {}, "allow_stdin": False, "stop_on_error": True},
        }
        ws.send(json.dumps(msg))
        time.sleep(settle)
        ws.close()
        return kid

    # ---------- 终端 ----------
    def terminal(self, name=None):
        if name:
            self._terminal = name
            return name
        j = self.api("POST", "/api/terminals", {})
        self._terminal = j["name"]
        return self._terminal

    def exec(self, cmd, timeout=300, term=None):
        name = term or self._terminal or self.terminal()
        hdr = [f"Cookie: {self.cookie_hdr}", f"Origin: {self.base}"]
        ws = websocket.create_connection(self.base.replace("http", "ws") + f"/terminals/websocket/{name}",
                                         timeout=timeout + 30, header=hdr)
        sentinel = "__JEND_%d__" % random.randint(100000, 999999)
        try:
            while True:  # drain setup/prompt
                ws.settimeout(0.4)
                try:
                    ws.recv()
                except Exception:
                    break
            ws.settimeout(timeout)
            payload = cmd + "\n" + f"printf '\\n{sentinel}\\n'\n"
            ws.send(json.dumps(["stdin", payload]))
            buf = ""
            t0 = time.time()
            while time.time() - t0 < timeout:
                try:
                    m = ws.recv()
                except Exception as e:
                    buf += f"\n[recv err: {e}]"; break
                try:
                    arr = json.loads(m)
                    if isinstance(arr, list) and len(arr) == 2 and arr[0] == "stdout":
                        buf += arr[1]
                except Exception:
                    buf += str(m)
                if sentinel in buf and ("\n" + sentinel) in buf:
                    # 去掉末尾 sentinel 行
                    buf = buf.split("\n" + sentinel)[0]
                    break
        finally:
            ws.close()
        return buf
