"""扫描同规模 DiT 的参数配置，对照 pi_v2a L（w512/d24/h8=148.53M）。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pi.models.arms_v2 import ArmConfig, build_arm, count_params


def mk(arm, w, d, h):
    cfg = ArmConfig(n_tokens=256, token_dim=16, text_dim=768, text_len=77,
                    width=w, depth=d, heads=h, n_concepts=8, rank=8, op_hidden=256,
                    pi_v2_mode="cross", v2_use_geo=True, v2_use_op=True, v2_use_gc=True,
                    v2_pos="none", v2_op_mode="bounded", v2_geo_cap=True)
    return build_arm(arm, cfg), cfg


if __name__ == "__main__":
    pv, _ = mk("pi_v2a", 512, 24, 8)
    n_pi = count_params(pv)
    print(f"pi_v2a w512 d24 h8 = {n_pi/1e6:.3f}M  (target 148.53M)")

    print("\n-- DiT 网格（同 n_tokens/token_dim/text）--")
    # 先试与 pi 相同 w/d（看差多少）
    dtsame, _ = mk("dit", 512, 24, 8)
    print(f"dit   w512 d24 h8 = {count_params(dtsame)/1e6:.3f}M")

    best = None
    for w in range(384, 769, 16):
        for d in (16, 18, 20, 22, 24, 26, 28, 30):
            for h in (8, 10, 12, 16):
                if w % h != 0:
                    continue
                m, _ = mk("dit", w, d, h)
                n = count_params(m)
                dd = abs(n - n_pi)
                if best is None or dd < best[0]:
                    best = (dd, w, d, h, n)
                del m
    dd, w, d, h, n = best
    print(f"\nbest DiT match: w{w} d{d} h{h} = {n/1e6:.3f}M (diff {dd/1e6:.3f}M, {(n-n_pi)/n_pi*100:+.1f}%)")
