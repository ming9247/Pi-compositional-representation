"""本地临时文件服务：静态 GET（供浏览器读取本地文件）+ PUT（接收浏览器回传的云端产物）。

仅监听 127.0.0.1。
  GET  /<name>            -> 返回 runs/upload/lat10/<name>
  PUT  /upload/<name>?dir=<subdir>  -> 把请求体写入 runs/cloud_fetch/<subdir>/<name>
"""
from __future__ import annotations

import argparse
import functools
import http.server
import os
import urllib.parse


ROOT = r"D:\Pi"
SERVE_DIR = os.path.join(ROOT, "runs", "upload", "lat10")
FETCH_DIR = os.path.join(ROOT, "runs", "cloud_fetch")


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_OPTIONS(self):  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Methods", "GET,PUT,POST,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_PUT(self):  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        parts = [p for p in parsed.path.strip("/").split("/") if p]
        if len(parts) >= 2 and parts[0] == "upload":
            name = parts[-1]
            q = urllib.parse.parse_qs(parsed.query)
            sub = q.get("dir", [""])[0]
            out_dir = os.path.join(FETCH_DIR, sub) if sub else FETCH_DIR
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, name)
            length = int(self.headers.get("Content-Length", "0"))
            remaining = length
            with open(out_path, "wb") as f:
                while remaining > 0:
                    chunk = self.rfile.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)
            got = os.path.getsize(out_path)
            print(f"[recv] {out_path} {got} bytes", flush=True)
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(str(got).encode())
            return
        self.send_error(404)

    def log_message(self, fmt, *args):  # noqa: A003
        print("[serve]", fmt % args, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=SERVE_DIR)
    ap.add_argument("--port", type=int, default=8899)
    args = ap.parse_args()
    root = os.path.abspath(args.dir)
    os.makedirs(FETCH_DIR, exist_ok=True)
    handler = functools.partial(Handler, directory=root)
    http.server.ThreadingHTTPServer.allow_reuse_address = True
    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as httpd:
        print(f"serving {root} at http://127.0.0.1:{args.port}/ ; recv -> {FETCH_DIR}", flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
