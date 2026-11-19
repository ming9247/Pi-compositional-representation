"""Step 1 训练结束后回填 status.json（供 step1_report.py 读取）。纯 CPU。
用法：python scripts/step1_update_status.py runs/genfloor/dit_p2_s0
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import re
import sys


def main() -> int:
    run_dir = sys.argv[1] if len(sys.argv) > 1 else r"runs\genfloor\dit_p2_s0"
    status_path = os.path.join(run_dir, "status.json")
    train_log = os.path.join(run_dir, "train.log")
    val_csv = os.path.join(run_dir, "val_loss.csv")
    status = {}
    if os.path.exists(status_path):
        with open(status_path, encoding="utf-8") as f:
            status = json.load(f)
    status.setdefault("progress", {})
    # val_loss.csv 末点
    if os.path.exists(val_csv):
        with open(val_csv, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows:
            last = rows[-1]
            status["progress"]["step"] = int(last["step"])
            status["last_val_loss"] = float(last["val_loss"])
    # train.log 末段（Tee-Object 在 Windows PowerShell 下写 UTF-16LE，需按 BOM 解码）
    if os.path.exists(train_log):
        raw = open(train_log, "rb").read()
        if raw.startswith(b"\xff\xfe"):
            text = raw.decode("utf-16")
        elif raw.startswith(b"\xef\xbb\xbf"):
            text = raw.decode("utf-8-sig")
        else:
            text = raw.decode("utf-8", errors="replace")
        m = re.search(r"saved\s+.*model\.pt\s+\((\d+)\s+steps,\s+(\d+)s,\s+([0-9.]+)\s+it/s\)", text)
        if m:
            status["progress"]["step"] = int(m.group(1))
            status["wall_sec"] = int(m.group(2))
            status["it_per_s"] = float(m.group(3))
        status["progress"]["total"] = int(status["progress"].get("total", 50000))
        if "RESULT: OK" in text:
            status["status"] = "completed"
            status["result"] = "OK"
        elif "RESULT: STOPPED_OVER_TIME" in text:
            status["status"] = "stopped"
            status["result"] = "STOPPED_OVER_TIME"
    status["last_update_local"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    with open(status_path, "w", encoding="utf-8") as f:
        json.dump(status, f, ensure_ascii=False, indent=2)
    print(f"status updated: {status.get('status')} step={status.get('progress', {}).get('step')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
