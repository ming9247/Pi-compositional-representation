"""对照候选：参数 + 相对算力代理(depth*width^2 / cross-attn 结构)。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pi.models.arms_v2 import ArmConfig, build_arm, count_params


def mk(arm, w, d, h):
    cfg = ArmConfig(n_tokens=256, token_dim=16, text_dim=768, text_len=77,
                    width=w, depth=d, heads=h, n_concepts=8, rank=8, op_hidden=256,
                    pi_v2_mode="cross", v2_use_geo=True, v2_use_op=True, v2_use_gc=True,
                    v2_pos="none", v2_op_mode="bounded", v2_geo_cap=True)
    return build_arm(arm, cfg)


pi = mk("pi_v2a", 512, 24, 8)
n_pi = count_params(pi)
fl_pi = 24 * 512 ** 2
print(f"{'model':<22}{'params(M)':>10}{'vs_pi':>8}{'d*w^2 rel':>11}")
print(f"{'pi_v2a w512 d24 h8':<22}{n_pi/1e6:>10.2f}{'—':>8}{1.0:>11.2f}")
for name, w, d, h in [
    ("dit w512 d24 h8", 512, 24, 8),
    ("dit w576 d20 h8", 576, 20, 8),
    ("dit w608 d18 h8", 608, 18, 8),
    ("dit w640 d16 h8", 640, 16, 8),
    ("dit w544 d22 h8", 544, 22, 8),
]:
    m = mk("dit", w, d, h)
    n = count_params(m)
    fl = d * w ** 2
    print(f"{name:<22}{n/1e6:>10.2f}{(n-n_pi)/n_pi*100:>7.1f}%{fl/fl_pi:>11.2f}")
