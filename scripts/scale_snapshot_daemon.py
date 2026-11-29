"""Scale-1 快照守护：轮询 <outdir>/ckpt.pt，一旦更新就把 payload['step'] 另存为 snap_{step}.pt。

用途：train_v2_fast.py 的 --ckpt_every 只覆盖写 ckpt.pt；本守护把 20k/40k/60k/80k 各存一份
snap_{step}.pt，供 docs/82 §5 的 KID-vs-step 标定使用。

用法（服务器 /root/pi）：python3 scripts/scale_snapshot_daemon.py <outdir> [interval_sec]
"""
import os
import shutil
import sys
import time

import torch


def main():
    outdir = sys.argv[1]
    interval = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    ck = os.path.join(outdir, "ckpt.pt")
    last_mtime = 0.0
    print(f"[snap] watching {ck} every {interval}s", flush=True)
    while True:
        try:
            if os.path.exists(ck):
                m = os.path.getmtime(ck)
                if m != last_mtime:
                    last_mtime = m
                    step = None
                    try:
                        p = torch.load(ck, map_location="cpu", weights_only=False)
                        step = int(p.get("step", -1))
                        del p
                    except Exception as e:  # 半写状态等
                        print(f"[snap] load warn: {type(e).__name__}: {e}", flush=True)
                    if step and step > 0:
                        snap = os.path.join(outdir, f"snap_{step}.pt")
                        if not os.path.exists(snap):
                            shutil.copy2(ck, snap)
                            print(f"[snap] step {step} -> {snap}", flush=True)
        except Exception as e:
            print(f"[snap] warn {type(e).__name__}: {e}", flush=True)
        time.sleep(interval)


if __name__ == "__main__":
    main()
