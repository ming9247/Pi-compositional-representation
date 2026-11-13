"""并行流式上传：多条独立 SSH 连接各自 `cat > part`，并发上传不同分片，最后远端拼接。
利用"每条新连接有速率突发"的特性叠加带宽。用法：
  python deploy/upload_parstream.py <local> <remote> [workers=6] [chunk_mb=6]
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, r"D:\Pi\deploy")
import cloud_ctrl as CC

local, remote = sys.argv[1], sys.argv[2]
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 6
chunk_mb = int(sys.argv[4]) if len(sys.argv) > 4 else 6
size = os.path.getsize(local)
chunk = chunk_mb * 1024 * 1024
ses = CC._load_sessions()[0]
tmpdir = os.path.join(os.path.dirname(os.path.abspath(local)), "_chunks")
os.makedirs(tmpdir, exist_ok=True)
base = os.path.basename(local)

parts = []
with open(local, "rb") as f:
    idx = 0
    while True:
        b = f.read(chunk)
        if not b:
            break
        p = os.path.join(tmpdir, f"{base}.pp{idx:03d}")
        with open(p, "wb") as pf: pf.write(b)
        parts.append(p); idx += 1
print(f"split {len(parts)} parts x {chunk_mb}MB, workers={workers}", flush=True)


def stream_one(path, rpath, stall_s=30, max_s=240):
    n_exp = os.path.getsize(path)
    for attempt in range(1, 4):
        c = CC._client(ses)
        ch = c.get_transport().open_session()
        ch.settimeout(600)
        try:
            ch.exec_command(f"cat > '{rpath}'")
            import threading
            st = {"sent": 0, "last": time.time(), "done": False, "rc": None}
            def sender():
                try:
                    with open(path, "rb") as f:
                        while True:
                            b = f.read(1 << 20)
                            if not b: break
                            ch.sendall(b); st["sent"] += len(b); st["last"] = time.time()
                except Exception:
                    pass
                try:
                    ch.shutdown_write(); st["rc"] = ch.recv_exit_status()
                except Exception:
                    st["rc"] = -9
                st["done"] = True
            th = threading.Thread(target=sender, daemon=True); t0 = time.time(); th.start()
            ab = False
            while not st["done"]:
                time.sleep(2)
                if time.time() - st["last"] > stall_s or time.time() - t0 > max_s:
                    ab = True
                    try: ch.close()
                    except Exception: pass
                    break
            th.join(3)
            if (not ab) and st["done"] and st["rc"] == 0 and st["sent"] == n_exp:
                return True
        finally:
            try: c.close()
            except Exception: pass
    return False


t0 = time.time()
results = {}
with ThreadPoolExecutor(max_workers=workers) as ex:
    futs = {ex.submit(stream_one, p, f"{remote}.pp{i:03d}"): i for i, p in enumerate(parts)}
    for fu in as_completed(futs):
        i = futs[fu]
        ok = fu.result()
        results[i] = ok
        print(f"  part {i} ok={ok}  ({sum(results.values())}/{len(parts)} done) {time.time()-t0:.1f}s", flush=True)

if not all(results.get(i) for i in range(len(parts))):
    print("!! some parts failed", flush=True)
    sys.exit(3)

rps = [f"{remote}.pp{i:03d}" for i in range(len(parts))]
c = CC._client(ses); ch = c.get_transport().open_session(); ch.settimeout(600)
ch.exec_command(f"cat {' '.join(rps)} > '{remote}' && rm -f {' '.join(rps)} && stat -c %s '{remote}'")
out = b""
while True:
    d = ch.recv(65536)
    if not d: break
    out += d
rc = ch.recv_exit_status(); ch.close(); c.close()
print(f"concat rc={rc} size={out.decode(errors='replace').strip()} local={size} TOTAL {time.time()-t0:.1f}s", flush=True)
