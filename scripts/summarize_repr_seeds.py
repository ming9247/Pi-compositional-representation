"""聚合表征探针多 seed 结果：按 (capacity, input) 汇总 counter-shape / rt_G2 的均值与范围。"""
import json, re, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

P = r"D:\Pi\runs\ec_hardcal_seed\repr\repr_probe.json"


def main():
    rows = json.load(open(P, encoding="utf-8"))
    groups = {}
    for r in rows:
        m = re.match(r"^(mask|lumnorm|leaky)(32|48)_s(\d+)$", r["name"])
        if not m:
            continue
        inp, cap, seed = m.group(1), int(m.group(2)), int(m.group(3))
        groups.setdefault((cap, inp), []).append(r)
    print(f"{'cap':>3} {'input':8s} {'n':>2} {'cntShape mean[min,max]':>26} {'rtG2 mean[min,max]':>24}")
    agg = {}
    for (cap, inp), rs in sorted(groups.items()):
        cs = [x["rt_counter_shape"] for x in rs]; g2 = [x["rt_G2"] for x in rs]
        agg[f"{cap}_{inp}"] = {"n": len(rs),
                               "cntShape_mean": float(np.mean(cs)), "cntShape_range": [float(min(cs)), float(max(cs))],
                               "rtG2_mean": float(np.mean(g2)), "rtG2_range": [float(min(g2)), float(max(g2))]}
        print(f"{cap:>3} {inp:8s} {len(rs):>2} {np.mean(cs):.3f}[{min(cs):.3f},{max(cs):.3f}]".ljust(56)
              + f" {np.mean(g2):.3f}[{min(g2):.3f},{max(g2):.3f}]")
    json.dump(agg, open(os.path.join(os.path.dirname(P), "agg.json"), "w"), ensure_ascii=False, indent=2)

    # figure with error bars (mean ± half-range)
    caps = [32, 48]; inputs = ["mask", "lumnorm"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    w = 0.36; x = np.arange(2)
    for axx, key, title in [(ax[0], "cntShape", "roundtrip counter-shape"), (ax[1], "rtG2", "roundtrip G2")]:
        for k, inp in enumerate(inputs):
            means = []; errs = []
            for cap in caps:
                a = agg.get(f"{cap}_{inp}")
                if a:
                    means.append(a[f"{key}_mean"]); errs.append((a[f"{key}_range"][1] - a[f"{key}_range"][0]) / 2)
                else:
                    means.append(0); errs.append(0)
            axx.bar(x + (k - 0.5) * w, means, w, yerr=errs, capsize=4,
                    label=inp, color="#2ca02c" if inp == "mask" else "#d9534f")
        axx.set_xticks(x); axx.set_xticklabels([f"{c}-slot" for c in caps]); axx.set_ylim(0, 1.05)
        axx.set_ylabel(title); axx.set_title(title + " (mean±range, 3 seeds)")
        axx.legend(fontsize=8)
    plt.tight_layout(); out = r"D:\Pi\runs\ec_hardcal_seed\fig_repr_seeds.png"; plt.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()
