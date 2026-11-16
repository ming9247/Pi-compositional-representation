"""尝试重启 F1 Phase C 的云端实例，并在启动后核验旧磁盘是否被挂回。

背景（docs/52 §5.5.1 / runs/f1_setgen/README_artifacts.md §5.1）：
  实例 2121906736830234624（RTX4090, wt_time_plan, 按小时计费）的 7 小时窗口
  于 2026-11-16 01:07:47 到期自动关闭，容器销毁，**磁盘按平台承诺保留到 2026-11-19 01:09**。
  「重新开机」会新建一个 restart 任务（old_mission_id 指向原实例）；GPU 无空闲时该任务
  立即 failed 且**不计费**。

用法：
  python3 scripts/f1_try_reboot.py                 # 尝试开机 + 跟踪 3 分钟
  python3 scripts/f1_try_reboot.py --watch 8       # 跟踪 8 分钟
  python3 scripts/f1_try_reboot.py --status-only   # 只查状态，不产生任何费用

成功开机会按 2060 脑力值/小时计费（约 ¥2.06/h），务必在取完产物后立即停机。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cephalon_api as cap  # noqa: E402

MISSION_ID = "2121906736830234624"
OPERATE_PATH = "/cephalon/user-center/v1/user/missions/operate"
DETAIL_PATH = "/cephalon/user-center/v1/user/missions/" + MISSION_ID


def detail(cfg, mid=MISSION_ID):
    r = cap.call(cfg, "GET", "/cephalon/user-center/v1/user/missions/" + mid)
    return r.get("data") or {}


def try_reboot(cfg, hours: int):
    body = {
        "mission_id": MISSION_ID,
        "operate_type": 2,                      # MACHINE
        "mission_type": "wt_time_plan",
        "billing_type": "time_plan_hour",
        "buy_duration": hours,
        "auto_renewal": False,                 # 无人值守时不要持续扣费
        "white_device_ids": [],
        "black_device_ids": [],
        "extra_service_list": [],
    }
    return cap.call(cfg, "PUT", OPERATE_PATH, body)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=1, help="购买时长（小时），默认 1")
    ap.add_argument("--watch", type=int, default=3, help="跟踪重启任务的最长分钟数")
    ap.add_argument("--status-only", action="store_true", help="只查状态，不尝试开机")
    args = ap.parse_args()

    cfg = cap.load_cfg(cap.CFG_DEFAULT)
    d = detail(cfg)
    print(json.dumps({k: d.get(k) for k in
                      ("id", "status", "state", "gpu_version", "urls", "username", "password",
                       "free_at", "closed_at", "close_way", "updated_at")}, ensure_ascii=False, indent=1))
    if args.status_only:
        return 0

    r = try_reboot(cfg, args.hours)
    print("operate ->", json.dumps(r, ensure_ascii=False)[:300])
    if r.get("code") != 20000:
        print("OPERATE_REJECTED（未计费）:", r.get("msg", "")[:120])
        return 2
    task = (r.get("data") or {}).get("new_task_id") or MISSION_ID
    print("restart_task:", task, "跟踪中 …")

    deadline = time.time() + args.watch * 60
    while time.time() < deadline:
        time.sleep(15)
        t = detail(cfg, task)
        st, sts, urls = t.get("status"), t.get("state"), (t.get("urls") or "").strip()
        print(f"  task {task}: status={st} state={sts} urls={urls[:100]!r}", flush=True)
        if st == "failed" or sts == "failed":
            print("GPU_BUSY：重启任务失败（没分到 GPU），未计费。稍后重试。")
            return 2
        if urls:
            print("BOOTED：WebSSH 入口 ->", urls)
            print("请立即进入实例执行：")
            print("  ls ~/pi/runs/f1_setgen          # 关键：旧磁盘是否被挂回（c1/ c2/ verdict.json）")
            print("  bash scripts/f1_pack_artifacts.sh  # 打包后回传")
            print("若 ~/pi/runs/f1_setgen 不存在 = 新建空机，旧数据不可得 → 立即停机，别烧钱")
            return 0
    print("TIMEOUT：任务仍在等待 GPU 或未返回 urls，未计费或已占用，请稍后复查")
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
