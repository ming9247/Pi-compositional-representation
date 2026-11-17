"""检查端脑云 GPU 空闲通知（用户在控制台订阅了 GPU 通知后使用）。

判定逻辑：
  1. 拉取站内消息列表 `GET /cephalon/user-center/v1/message`
  2. 拉取订阅状态 `GET /cephalon/user-center/v1/message/subscribe`
  3. 与本地游标 `runs/f1_setgen/gpu_notify_cursor.json` 比较，只报告**新增**消息
  4. 新增消息里含 GPU 关键字（RTX4090 / 空闲 / 可用 / 有货 / 库存 / 排队）时视为"可能可开机"

退出码：
  0 = 无新增 GPU 通知（不必重试开机）
  3 = 有新增 GPU 通知 → 应立即尝试 `f1_try_reboot.py`
  4 = 接口异常（可忽略，下轮再看）

输出同时写入 `runs/f1_setgen/gpu_notify_report.json`（UTF-8），便于后续读取。
"""
from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cephalon_api as cap  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CURSOR = os.path.join(ROOT, "runs", "f1_setgen", "gpu_notify_cursor.json")
REPORT = os.path.join(ROOT, "runs", "f1_setgen", "gpu_notify_report.json")

GPU_KEYS = ("rtx4090", "4090", "空闲", "可用", "有货", "库存", "排队", "gpu通知", "显卡")


def load_cursor():
    if os.path.exists(CURSOR):
        try:
            return json.load(open(CURSOR, encoding="utf-8"))
        except Exception:
            pass
    return {"last_id": None, "last_created_at": None}


def save_cursor(cur):
    os.makedirs(os.path.dirname(CURSOR), exist_ok=True)
    with open(CURSOR, "w", encoding="utf-8", newline="\n") as f:
        json.dump(cur, f, ensure_ascii=False, indent=2)
        f.write("\n")


def main() -> int:
    cfg = cap.load_cfg(cap.CFG_DEFAULT)
    msg = cap.call(cfg, "GET", "/cephalon/user-center/v1/message?page_index=1&page_size=50")
    sub = cap.call(cfg, "GET", "/cephalon/user-center/v1/message/subscribe")
    if msg.get("code") != 20000:
        rep = {"ok": False, "error": msg.get("msg"), "ts": None}
        json.dump(rep, open(REPORT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(json.dumps(rep, ensure_ascii=False))
        return 4

    d = msg.get("data") or {}
    lst = d.get("list") or []
    cur = load_cursor()
    last_id = cur.get("last_id")

    new_msgs = []
    for m in lst:
        if last_id and str(m.get("id")) == str(last_id):
            break
        new_msgs.append(m)

    # 推进游标到最新一条
    if lst:
        newest = lst[0]
        cur = {"last_id": newest.get("id"), "last_created_at": newest.get("created_at")}
        save_cursor(cur)

    hits = []
    for m in new_msgs:
        blob = " ".join(str(m.get(k, "")) for k in ("title", "content")).lower()
        mtype = str(m.get("msg_type", "")).lower()
        if any(k in blob for k in GPU_KEYS) or "supply" in mtype or "gpu" in mtype:
            hits.append(m)

    sub_data = sub.get("data")
    rep = {
        "ok": True,
        "total_messages": d.get("total"),
        "cursor": cur,
        "new_messages": len(new_msgs),
        "new_titles": [{"id": m.get("id"), "created_at": m.get("created_at"),
                        "msg_type": m.get("msg_type"),
                        "title": str(m.get("title", ""))[:120]} for m in new_msgs[:5]],
        "gpu_hits": [{"id": m.get("id"), "created_at": m.get("created_at"),
                      "msg_type": m.get("msg_type"),
                      "title": str(m.get("title", ""))[:200],
                      "content": str(m.get("content", ""))[:300]} for m in hits[:5]],
        "subscribe": sub_data if not isinstance(sub_data, (list, dict)) else str(sub_data)[:600],
    }
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({k: rep[k] for k in ("new_messages", "new_titles", "gpu_hits")},
                     ensure_ascii=False))
    # 任何新增消息都视为"可能有货"信号（GPU 通知的 msg_type 未公开，按保守策略触发尝试；
    # 多余的尝试在无 GPU 时立即失败且不计费）
    return 3 if new_msgs else 0


if __name__ == "__main__":
    raise SystemExit(main())
