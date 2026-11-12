import paramiko, sys
HOST="wp08.unicorn.org.cn"; PORT=22
for user in ["admin","root","ubuntu","user"]:
    for pw in ["cephalon"]:
        try:
            c=paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect(HOST, port=PORT, username=user, password=pw, timeout=12, banner_timeout=12, auth_timeout=12)
            print(f"CONNECTED as {user}")
            def run(cmd):
                i,o,e=c.exec_command(cmd, timeout=30)
                out=o.read().decode(errors='replace'); err=e.read().decode(errors='replace')
                return out+err
            for cmd in ["whoami","pwd","nvidia-smi -L","python3 -V","python3 -c 'import torch;print(torch.__version__, torch.cuda.is_available())' 2>&1",
                        "python3 -c 'import diffusers,transformers,safetensors;print(diffusers.__version__,transformers.__version__)' 2>&1",
                        "df -h /root /home 2>/dev/null | tail -3","free -g | head -2"]:
                print(" $",cmd); print("  ", run(cmd).strip()[:300].replace("\n","\n   "))
            c.close()
            sys.exit(0)
        except Exception as ex:
            print(f"{user}: {repr(ex)[:120]}")
print("NO USER CONNECTED")
sys.exit(1)
