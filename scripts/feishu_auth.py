"""飞书开放平台鉴权小工具：读取 secrets/feishu_app.json，换 tenant_access_token 并自检。

用法：
    D:\\Pi\\.venv\\Scripts\\python.exe D:\\Pi\\scripts\\feishu_auth.py
    ... --app-id cli_xxx --app-secret yyy      # 也可临时传，不写文件

只依赖标准库（urllib），无需额外安装。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

DEFAULT_JSON = r"D:\Pi\secrets\feishu_app.json"


def post_json(url: str, payload: dict, headers: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8")
    h = {"Content-Type": "application/json; charset=utf-8"}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, data=data, headers=h, method="POST")
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


def get_tenant_access_token(app_id: str, app_secret: str, base: str = "https://open.feishu.cn") -> dict:
    url = base.rstrip("/") + "/open-apis/auth/v3/tenant_access_token/internal"
    return post_json(url, {"app_id": app_id, "app_secret": app_secret})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--app-id", default="")
    ap.add_argument("--app-secret", default="")
    args = ap.parse_args()

    if args.app_id and args.app_secret:
        app_id, app_secret, base = args.app_id, args.app_secret, "https://open.feishu.cn"
    else:
        if not os.path.exists(args.json):
            print(f"找不到 {args.json}，请先填 app_id/app_secret")
            return 1
        cfg = json.load(open(args.json, encoding="utf-8"))
        app_id, app_secret = cfg.get("app_id", ""), cfg.get("app_secret", "")
        base = cfg.get("base_url", "https://open.feishu.cn")
        if app_id.startswith("cli_xxx") or not app_secret or app_secret.startswith("xxxx"):
            print("请先把 secrets/feishu_app.json 里的 app_id/app_secret 换成真实值")
            return 1

    try:
        resp = get_tenant_access_token(app_id, app_secret, base)
    except Exception as e:
        print("请求失败：", repr(e)[:300])
        return 2

    code = resp.get("code")
    msg = resp.get("msg")
    tok = resp.get("tenant_access_token", "")
    print(f"code={code} msg={msg}")
    if code == 0 and tok:
        print("OK: 已拿到 tenant_access_token（前 12 位）：", tok[:12], "...")
        print("有效期(秒)：", resp.get("expire"))
        # 缓存到同目录（不修改原密钥文件）
        cache = os.path.join(os.path.dirname(args.json), ".feishu_token")
        with open(cache, "w", encoding="utf-8") as f:
            f.write(tok)
        print("已缓存到", cache)
        return 0
    print("未能获取 token，检查 app_id/app_secret 是否正确、应用是否已发布/授权。")
    return 3


if __name__ == "__main__":
    sys.exit(main())
