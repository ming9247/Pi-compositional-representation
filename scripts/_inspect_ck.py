import torch, os, sys

paths = sys.argv[1:]
for p in paths:
    if not os.path.exists(p):
        print("MISSING", p); continue
    ck = torch.load(p, map_location="cpu", weights_only=False)
    a = ck.get("args", {}) or {}
    print("==", p, "step", ck.get("step"), "| dcfg:", {k: ck.get("dcfg", {}).get(k) for k in ('n_slots','prim_dim','width','depth')})
    keys = ('seed', 'tokenizer', 'out', 'n', 'prefix', 'steps', 'batch', 'omit_prob', 'text_drop', 'omit_mode', 'pool_seed', 'preset')
    print("   args:", {k: a[k] for k in keys if k in a})
    print("   has fcfg:", "fcfg" in ck, "| ae:", ck.get("ae"), "| repr:", ck.get("repr"))
