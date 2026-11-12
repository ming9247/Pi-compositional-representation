"""Cephalon（端脑云）算力 API 客户端：HMAC 签名 + 创建/查询/关闭 Mission。

签名（对齐文档 Go 示例）：
    body_s = ""                                  # body 为空或 "{}" 时
    body_s = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    strData = request_path + body_s
    msg     = json.dumps(strData, ensure_ascii=False)   # 再当字符串做 JSON 编码（加引号/转义）
    Hmac    = HMAC_SHA256(secret, msg).hexdigest()
请求头：Hmac-Key: <key>, Hmac: <sig>, Authorization: Bearer <token>（若配置）。

CLI：
  selftest                  # 用 GET 负载均衡列表验证签名/密钥（不产生费用）
  create [--type ssh] [--gpu RTX4090] [--num 1] [--batch 1]
  status --id <id>
  watch  --id <id> [--timeout 1200] [--interval 10]
  close  --id <id> | --ids a,b,c
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import sys
import time
import urllib.request
import urllib.error

CFG_DEFAULT = r"D:\Pi\secrets\cephalon.json"
STATE = r"D:\Pi\runs\cloud\cephalon_state.json"


def load_cfg(path):
    cfg = json.load(open(path, encoding="utf-8"))
    return cfg


def canon_body(body):
    if body is None:
        return ""
    if isinstance(body, dict) and len(body) == 0:
        return ""
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sign(path: str, body, secret: str) -> str:
    body_s = canon_body(body)
    str_data = path + body_s
    msg = json.dumps(str_data, ensure_ascii=False)
    return hmac.new(secret.encode("utf-8"), msg.encode("utf-8"), hashlib.sha256).hexdigest()


def call(cfg, method, path, body=None, host=None, auth=True, timeout=30):
    host = host or cfg["base_url"]
    url = host.rstrip("/") + path
    key, secret = cfg["hmac_key"], cfg["hmac_secret"]
    data = None
    body_s = canon_body(body)
    headers = {"Hmac-Key": key, "Hmac": sign(path, body, secret)}
    if body_s:
        data = body_s.encode("utf-8")
        headers["Content-Type"] = "application/json"
    tok = cfg.get("authorization_token", "")
    if auth and tok:
        headers["Authorization"] = "Bearer " + tok
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            txt = r.read().decode("utf-8", "replace")
            try:
                return json.loads(txt)
            except json.JSONDecodeError:
                # 服务端偶尔返回重复拼接的 JSON（如 close 返回两个相同对象），取第一个
                return json.JSONDecoder().raw_decode(txt)[0]
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read().decode("utf-8"))
        except Exception:
            return {"code": e.code, "msg": f"HTTPError {e.code}"}
    except Exception as e:
        return {"code": -1, "msg": repr(e)[:300]}


# ---------------- 业务封装 ----------------
def mission_path(cfg, suffix=""):
    return cfg["mission_prefix"] + suffix


def create_missions(cfg, type_="ssh", gpu="RTX4090", gpu_num=1, batch_size=1):
    body = {"batch_size": batch_size, "type": type_, "gpu_version": gpu, "gpu_num": gpu_num}
    return call(cfg, "POST", mission_path(cfg, "/batch"), body)


def get_mission(cfg, mid):
    return call(cfg, "GET", mission_path(cfg, f"/{mid}"))


def close_missions(cfg, ids):
    return call(cfg, "PUT", mission_path(cfg, "/close/batch"), {"ids": list(ids)})


def list_load_balance(cfg):
    return call(cfg, "GET", cfg["load_balance_prefix"], host=cfg["load_balance_base"])


def _save_state(entry):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    data = []
    if os.path.exists(STATE):
        try:
            data = json.load(open(STATE, encoding="utf-8"))
        except Exception:
            data = []
    data.append(entry)
    json.dump(data, open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=CFG_DEFAULT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    p = sub.add_parser("create"); p.add_argument("--type", default=""); p.add_argument("--gpu", default=""); p.add_argument("--num", type=int, default=0); p.add_argument("--batch", type=int, default=1)
    p = sub.add_parser("status"); p.add_argument("--id", required=True)
    p = sub.add_parser("watch"); p.add_argument("--id", required=True); p.add_argument("--timeout", type=int, default=1200); p.add_argument("--interval", type=int, default=10)
    p = sub.add_parser("close"); p.add_argument("--id", default=""); p.add_argument("--ids", default="")
    args = ap.parse_args()
    cfg = load_cfg(args.cfg)

    if args.cmd == "selftest":
        r = list_load_balance(cfg)
        print(json.dumps(r, ensure_ascii=False, indent=2)[:1200])
        print("\n[sign 自检] 样例签名：", sign("/user-center/v1/load-balance", None, cfg["hmac_secret"]))
        return 0

    if args.cmd == "create":
        t = args.type or cfg.get("default_type", "ssh")
        g = args.gpu or cfg.get("default_gpu_version", "RTX4090")
        n = args.num or cfg.get("default_gpu_num", 1)
        r = create_missions(cfg, t, g, n, args.batch)
        print(json.dumps(r, ensure_ascii=False, indent=2))
        if r.get("code") == 20000:
            _save_state({"ids": r.get("data"), "type": t, "gpu": g, "num": n, "created_at": time.time()})
            print("已记录到", STATE)
        return 0

    if args.cmd == "status":
        print(json.dumps(get_mission(cfg, args.id), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "watch":
        t0 = time.time()
        last = None
        while time.time() - t0 < args.timeout:
            r = get_mission(cfg, args.id)
            d = r.get("data", {}) if isinstance(r, dict) else {}
            st = d.get("state") or d.get("status")
            if st != last:
                print(f"[{int(time.time()-t0)}s] id={args.id} state={st} urls={d.get('urls')} user={d.get('username')} pass={d.get('password')}")
                last = st
            if st in ("supplying", "succeed", "failed", "canceled"):
                print(json.dumps({k: d.get(k) for k in ("id", "state", "urls", "username", "password", "gpu_version", "gpu_num")}, ensure_ascii=False, indent=2))
                return 0 if st in ("supplying", "succeed") else 1
            time.sleep(args.interval)
        print("timeout watching", args.id)
        return 2

    if args.cmd == "close":
        ids = [x for x in (args.ids.split(",") if args.ids else [args.id]) if x]
        r = close_missions(cfg, ids)
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
