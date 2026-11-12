import sys, time, traceback
import torch
print("=== versions ===")
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
print("cuda available", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
try:
    import triton
    print("triton", triton.__version__)
except Exception as e:
    print("triton import err", e)
import os
tp = None
try:
    import triton.backends.nvidia as _b
    tp = os.path.join(os.path.dirname(_b.__file__), "bin", "ptxas")
except Exception:
    pass
if tp and os.path.exists(tp):
    import subprocess
    try:
        out = subprocess.run([tp, "--version"], capture_output=True, text=True, timeout=15)
        print("bundled ptxas:", (out.stdout or out.stderr).strip().splitlines()[0])
    except Exception as e:
        print("ptxas ver err", e)
print("=== compile smoke (tiny matmul) ===")
try:
    def f(x, y):
        return (x @ y).relu().sum()
    cf = torch.compile(f)
    x = torch.randn(2048, 2048, device="cuda")
    y = torch.randn(2048, 2048, device="cuda")
    t = time.time(); out = cf(x, y); torch.cuda.synchronize()
    print("COMPILE_OK first(loss=%s) %.1fs" % (float(out), time.time() - t))
    t = time.time(); out = cf(x, y); torch.cuda.synchronize()
    print("COMPILE_OK run2 %.3fs" % (time.time() - t))
except Exception:
    print("COMPILE_FAILED")
    traceback.print_exc()
