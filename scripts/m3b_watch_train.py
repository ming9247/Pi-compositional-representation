"""本地后台监视远端 train.log：result 行数达到 TARGET 或 DONE/异常即退出（用于唤醒主流程）。
用环境变量：WATCH_TARGET(默认3) WATCH_INTERVAL(180) WATCH_TIMEOUT(36000)
运行需 M3_HOST/M3_PORT/M3_USER/M3_PASS。
"""
import os, sys, time
sys.path.insert(0, r"D:\Pi\scripts")
import m3_remote as R

log = "/home/6rEPEJ/pi/runs/m3b/cloud/train.log"
target = int(os.environ.get("WATCH_TARGET", "3"))
interval = int(os.environ.get("WATCH_INTERVAL", "180"))
timeout = int(os.environ.get("WATCH_TIMEOUT", "36000"))

t0 = time.time()
while time.time() - t0 < timeout:
    try:
        c = R.client()
        cmd = (f"grep -c 'RESULT:' {log} 2>/dev/null; "
               f"grep -c 'DONE ->' {log} 2>/dev/null; "
               f"pgrep -f train_v2_fast | wc -l; "
               f"tail -2 {log} 2>/dev/null")
        rc, out, err = R.run(c, cmd, timeout=60)
        c.close()
        L = out.strip().splitlines()
        def num(i, d=-1):
            try: return int(L[i].strip())
            except Exception: return d
        result_cnt, done_cnt, proc_cnt = num(0), num(1), num(2)
        tail = " | ".join(L[3:]) if len(L) > 3 else ""
        print(f"[{int(time.time()-t0)}s] results={result_cnt} done={done_cnt} proc={proc_cnt} :: {tail}", flush=True)
        if done_cnt > 0:
            print("TRAIN_DONE", flush=True); sys.exit(0)
        if result_cnt >= target:
            print(f"TARGET_REACHED results={result_cnt}", flush=True); sys.exit(0)
        if proc_cnt == 0 and result_cnt < 3:
            print("PROC_GONE_EARLY", flush=True); sys.exit(1)
    except Exception as e:
        print("watch conn err:", type(e).__name__, str(e)[:80], flush=True)
    time.sleep(interval)
print("WATCH_TIMEOUT", flush=True); sys.exit(2)
