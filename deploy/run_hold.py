"""长连接守护：登录 Jupyter → 打开终端 websocket 并全程保持 → 依次执行
VAE 预下载 / 训练 / 采样 / 下载产物。连接不断，进程才不会被平台回收。

用法：
  python run_hold.py --base http://host:port --password cephalon --steps 2000 --tag pilot
"""
import argparse, base64, json, os, sys, time
import websocket
sys.path.insert(0, r"D:\Pi\deploy")
from jupyter_client import Jupyter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://wp08.unicorn.org.cn:17376")
    ap.add_argument("--password", default="cephalon")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--local_out", default=r"D:\Pi\runs\cloud")
    ap.add_argument("--skip_vae", action="store_true")
    ap.add_argument("--close_mission", default="")
    args = ap.parse_args()

    os.makedirs(args.local_out, exist_ok=True)
    J = Jupyter(args.base, args.password)
    term = J.terminal()
    ws = websocket.create_connection(args.base.replace("http", "ws") + f"/terminals/websocket/{term}",
                                     timeout=6 * 3600, header=[f"Cookie: {J.cookie_hdr}", f"Origin: {args.base}"])

    def run(cmd, tag, timeout=3600):
        sentinel = f"__END_{tag}__"
        payload = f"{cmd}\n echo {sentinel}\n"
        ws.settimeout(timeout + 30)
        ws.send(json.dumps(["stdin", payload]))
        buf = ""
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                m = ws.recv()
            except Exception as e:
                print(f"\n[ws recv err {e}]", flush=True)
                break
            try:
                a = json.loads(m)
                if isinstance(a, list) and len(a) == 2 and a[0] == "stdout":
                    buf += a[1]
                    sys.stdout.write(a[1]); sys.stdout.flush()
            except Exception:
                pass
            if buf.count(sentinel) >= 2:
                break
        return buf

    if not args.skip_vae:
        print("\n=== VAE predownload ===", flush=True)
        run("cd /root/pi && export HF_ENDPOINT=https://hf-mirror.com && "
            "python3 -c \"from diffusers import AutoencoderKL;AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-mse');print('VAE_OK')\"",
            "VAE", timeout=900)

    print(f"\n=== TRAIN steps={args.steps} ===", flush=True)
    run("cd /root/pi && export HF_ENDPOINT=https://hf-mirror.com && python3 -u scripts/train_v2.py "
        f"--arm pi --data data/guofeng2430/latents.npy --text_mode none --steps {args.steps} "
        "--batch 32 --depth 10 --match_params_to 60000000 --log_every 2000 --max_hours 10 --out runs/pi_full",
        "TRAIN", timeout=max(1200, int(args.steps / 6) + 900))

    print("\n=== SAMPLE ===", flush=True)
    run("cd /root/pi && python3 scripts/sample_v2.py --ckpt runs/pi_full/model.pt --n 16 --steps 50 "
        "--out runs/pi_full/samples", "SAMPLE", timeout=1800)

    # 下载产物（grid.png / loss.csv / 可能的模板）
    def get_file(remote, local):
        try:
            j = J.api("GET", "/api/contents/" + remote + "?type=file&format=base64&content=1")
            data = base64.b64decode(j["content"])
            open(local, "wb").write(data)
            print("downloaded", local, len(data), "bytes", flush=True)
        except Exception as e:
            print("download fail", remote, repr(e)[:120], flush=True)

    for f in ["runs/pi_full/samples/grid.png", "runs/pi_full/loss.csv", "runs/pi_full/model.pt"]:
        get_file(f, os.path.join(args.local_out, f"{args.tag}_" + os.path.basename(f)))

    ws.close()
    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    main()
