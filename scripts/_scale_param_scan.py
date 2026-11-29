import sys, os
sys.path.insert(0, r"D:\Pi")
from pi.models.arms_v2 import ArmConfig, build_arm, count_params


def mk(arm, w, d, h):
    cfg = ArmConfig(n_tokens=256, token_dim=16, text_dim=768, text_len=77,
                    width=w, depth=d, heads=h, n_concepts=8, rank=8, op_hidden=256,
                    pi_v2_mode="cross", v2_use_geo=True, v2_use_op=True, v2_use_gc=True,
                    v2_pos="none", v2_op_mode="bounded", v2_geo_cap=True)
    return build_arm(arm, cfg)


print(f"{'model':<26}{'params(M)':>10}")
for name, arm, w, d, h in [
    ("pi_v2a w768 d24 h12", "pi_v2a", 768, 24, 12),
    ("dit   w768 d24 h12", "dit", 768, 24, 12),
    ("pi_v2a w704 d24 h11", "pi_v2a", 704, 24, 11),
    ("dit   w704 d24 h11", "dit", 704, 24, 11),
    ("pi_v2a w640 d28 h10", "pi_v2a", 640, 28, 10),
    ("dit   w640 d28 h10", "dit", 640, 28, 10),
    ("pi_v2a w512 d32 h8", "pi_v2a", 512, 32, 8),
    ("dit   w512 d32 h8", "dit", 512, 32, 8),
]:
    m = mk(arm, w, d, h)
    print(f"{name:<26}{count_params(m)/1e6:>10.2f}")
