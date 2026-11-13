"""汇总 A0 各臂结果：val-flow-loss 曲线 + 末段 train loss，出表并画图。
用法：python scripts/_a0_summarize.py [--root runs/_a0]
"""
import argparse
import csv
import os
import re

ARMS = ["pi", "pi_v2a", "pi_v2b", "dit", "mmdit"]


def read_csv(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r, None)
        for row in r:
            if len(row) >= 2:
                try:
                    rows.append((int(float(row[0])), float(row[1])))
                except ValueError:
                    pass
    return rows


def parse_params(trainlog):
    if not os.path.exists(trainlog):
        return "-"
    for line in open(trainlog, encoding="utf-8", errors="replace"):
        m = re.search(r"params=([0-9.]+)M", line)
        if m:
            return m.group(1) + "M"
    return "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\Pi\runs\_a0")
    args = ap.parse_args()
    root = args.root

    data = {}
    for arm in ARMS:
        d = os.path.join(root, arm)
        val = read_csv(os.path.join(d, "val_loss.csv"))
        tr = read_csv(os.path.join(d, "loss.csv"))
        last = tr[-2000:] if len(tr) >= 2000 else tr
        train_last = sum(v for _, v in last) / len(last) if last else float("nan")
        data[arm] = {"val": val, "train_last": train_last, "params": parse_params(os.path.join(d, "train.log"))}

    # 表
    lines = []
    lines.append("| 臂 | 参数 | 末段train loss | " + " | ".join(f"val@{s//1000}k" for s, _ in (data["pi"]["val"] or [])) + " | val@final |")
    lines.append("|---|---|---|" + "---|" * (len(data["pi"]["val"]) + 1))
    for arm in ARMS:
        d = data[arm]
        vs = d["val"]
        vcols = " | ".join(f"{v:.4f}" for _, v in vs) if vs else "-"
        vfin = f"{vs[-1][1]:.4f}" if vs else "-"
        lines.append(f"| {arm} | {d['params']} | {d['train_last']:.4f} | {vcols} | {vfin} |")
    table = "\n".join(lines)
    print(table)

    # 关键对比
    def fin(arm):
        v = data[arm]["val"]
        return v[-1][1] if v else None
    piv, pva, pvb, dit, mmdit = fin("pi"), fin("pi_v2a"), fin("pi_v2b"), fin("dit"), fin("mmdit")
    print("\n--- A0 判读 ---")
    if piv and pva:
        print(f"π(原) val_final={piv:.4f}  π_v2a val_final={pva:.4f}  Δ(v2a-π)={pva-piv:+.4f} ({(pva/piv-1)*100:+.1f}%)")
        print(f"π_v2b val_final={pvb:.4f}  DiT={dit:.4f}  MMDiT={mmdit:.4f}")
        best_base = min([x for x in (dit, mmdit) if x is not None])
        print(f"π_v2a / best_baseline = {pva/best_base:.2f}x ；π_v2b / best_baseline = {pvb/best_base:.2f}x")

    # 画图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        for arm in ARMS:
            vs = data[arm]["val"]
            if vs:
                plt.plot([s for s, _ in vs], [v for _, v in vs], marker="o", label=arm)
        plt.xlabel("step"); plt.ylabel("val flow loss"); plt.title("A0 val-flow-loss (train/val split)")
        plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
        out = os.path.join(root, "a0_val_loss.png")
        plt.savefig(out, dpi=130)
        print("\nsaved", out)
    except Exception as e:
        print("plot skipped:", repr(e))


if __name__ == "__main__":
    main()
