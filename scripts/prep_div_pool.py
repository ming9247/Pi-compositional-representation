"""构造「训练侧多样性」实验用的**嵌套**数据池：3000 ⊂ 8000 ⊂ 12000（按 h5 行号）。

背景
----
docs/15 的结论是：`gen_3000_full` 的多样性坍塌（pix_div≈1.5%、Vendi≈1.0、
Recall=0）与 3.6× 过拟合 gap 都在**训练侧**，需要做「数据多样性 / 正则 / EMA /
早停」对照。为了把「数据量/内容」这一变量单独拎出来，必须用**嵌套池**：
三个臂训练用的池子是严格包含关系，唯一差别是"用了池子里多少张"。

做法
----
1. 固定 rng = ``default_rng(seed=9999)``，从完整 3dshapes.h5（480000 行）
   **一次抽 12000 个唯一行号**（= pool_idx_12000）。
2. 从这 12000 个行号里构造**嵌套**的 3000 ⊂ 8000：
   - ``--nest-mode random``（**默认，推荐**）：用第二路固定 rng 给 12000 个行号
     打随机优先级，排序后取前 8000 / 前 3000 → **无偏的随机嵌套子集**。
   - ``--nest-mode prefix``：直接取"按行号升序后的前 8000 / 前 3000"（字面规格）。
     ⚠️ 3dshapes.h5 的行号是按因子字典序排列的（floor_hue 是主序），所以"升序
     前缀"会让小池严重偏向低 floor_hue——实测 3000 前缀池只覆盖 **3/10** 种
     floor_hue（0/1/2），而 12000 池是 10/10。这会把"数据多样性"实验污染成
     "某些因子只见过几档"，因此**默认不用 prefix**。两种模式的 3000⊂8000⊂12000
     都按行号集合严格成立。
3. 用 :func:`pi.data.shapes3d.load_subset_rows`（**内存安全版**）把每个池子落成
   实际图像/标签，**顺便预热 train_gen.py --preset 要用的缓存**
   （cache_key 与 ShapesSubset 的 preset 分支完全一致 → 训练时直接命中缓存，
   不再读 h5）。⚠️ 不要用旧 prepare_subset 的散点索引（会把虚拟内存顶到
   26 GiB，见 shapes3d.load_subset_rows 的注释）。
4. 打印每个池子的 6 个因子覆盖率；硬断言 3000⊂8000⊂12000（按行号集合）。

内存
----
load_subset_rows 按 max_span（默认 8192 行 ≈ 100 MB/段）做**连续切片**读取，
峰值内存 ≈ max_span×64×64×3 字节 + 输出数组（12000 行 ≈ 147 MB）≈ 250 MB 量级，
与"目标总行数"无关。脚本会读 Windows 峰值工作集做留证。

用法::

    # 正式构造（CPU 即可，不碰 GPU）
    & $py scripts\\prep_div_pool.py

    # 小规模路径验证（n=200 池，产物写到独立目录，不覆盖正式池）
    & $py scripts\\prep_div_pool.py --smoke --outdir D:\\Pi\\runs\\div_arms_smoke
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, r"D:\Pi")

# Windows 控制台常为 GBK，打印 ⊂/×/≈ 等符号会 UnicodeEncodeError；统一按 UTF-8 输出。
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

from pi.data.shapes3d import (  # noqa: E402
    FACTOR_NAMES,
    FACTOR_SIZES,
    load_subset_rows,
)

DEFAULT_H5 = r"D:\Pi\data\raw\3dshapes.h5"
DEFAULT_OUTDIR = r"D:\Pi\runs\div_arms"
DEFAULT_CACHE = r"D:\Pi\data\prepared"


# --------------------------------------------------------------------------
# 与 ShapesSubset.preset 分支完全一致的缓存 key（保证训练时命中同一缓存）
# --------------------------------------------------------------------------
def preset_cache_key(arr: np.ndarray) -> str:
    a = np.asarray(arr, dtype=np.int64).reshape(-1)
    return f"preset_{len(a)}_{hashlib.sha1(np.sort(a).tobytes()).hexdigest()[:12]}"


# --------------------------------------------------------------------------
# Windows 进程内存（ctypes，无需 psutil）
# --------------------------------------------------------------------------
class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _mem_mb() -> tuple[float | None, float | None]:
    """返回 (当前工作集 MB, 进程历史峰值工作集 MB)；失败返回 (None, None)。"""
    try:
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        # GetCurrentProcess() 伪句柄 = -1
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.c_void_p(-1), ctypes.byref(counters), counters.cb):
            return None, None
        return (counters.WorkingSetSize / 1e6, counters.PeakWorkingSetSize / 1e6)
    except Exception:  # noqa: BLE001 —— 非 Windows / 受限环境：不阻塞主流程
        return None, None


# --------------------------------------------------------------------------
# 因子覆盖率
# --------------------------------------------------------------------------
def factor_coverage(lab: np.ndarray) -> dict:
    out = {}
    for fi, name in enumerate(FACTOR_NAMES):
        cnts = np.bincount(lab[:, fi], minlength=FACTOR_SIZES[fi])
        out[name] = {
            "min": int(cnts.min()),
            "max": int(cnts.max()),
            "n_levels_seen": int((cnts > 0).sum()),
            "n_levels": int(FACTOR_SIZES[fi]),
            "counts": cnts.tolist(),
        }
    return out


def print_coverage(cov: dict, tag: str):
    print(f"\n== 因子覆盖率 · {tag} ==")
    print("%-12s %8s %8s %14s" % ("factor", "min", "max", "levels_seen"))
    for name, d in cov.items():
        print("%-12s %8d %8d %10d/%-3d" % (name, d["min"], d["max"],
                                           d["n_levels_seen"], d["n_levels"]))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", type=str, default=DEFAULT_H5)
    ap.add_argument("--outdir", type=str, default=DEFAULT_OUTDIR)
    ap.add_argument("--cache_dir", type=str, default=DEFAULT_CACHE,
                    help="load_subset_rows 的缓存目录（= ShapesConfig.cache_dir）")
    ap.add_argument("--n_full", type=int, default=12000,
                    help="先抽的唯一行号总数（正式=12000）")
    ap.add_argument("--sizes", nargs="+", type=int, default=[3000, 8000, 12000],
                    help="要落盘的嵌套池大小（取排序前缀，≤ n_full；random=随机优先级前缀，prefix=行号升序前缀）")
    ap.add_argument("--seed", type=int, default=9999, help="抽行号用的固定 rng 种子")
    ap.add_argument("--nest-mode", choices=["random", "prefix"], default="random",
                    help="嵌套方式：random=随机优先级取前 N（默认，无偏）；"
                         "prefix=按行号升序取前 N（字面规格，但会因子偏置，不推荐）")
    ap.add_argument("--max_span", type=int, default=8192,
                    help="load_subset_rows 单次连续切片行数上限（控制峰值内存）")
    ap.add_argument("--no-materialize", action="store_true",
                    help="只抽下标/存 npy/算覆盖率(用标签)，不落图像缓存（快速路径）")
    ap.add_argument("--smoke", action="store_true",
                    help="小规模路径验证：n_full=200, sizes=100 150 200")
    args = ap.parse_args()

    if args.smoke:
        args.n_full = 200
        args.sizes = [100, 150, 200]
        print("[smoke] n_full=200, sizes=[100,150,200]（仅路径验证，勿当作正式池）")

    sizes = sorted(set(int(s) for s in args.sizes))
    assert sizes, "--sizes 不能为空"
    assert all(1 <= s <= args.n_full for s in sizes), \
        f"sizes 必须都 ≤ n_full={args.n_full}，实际 {sizes}"

    os.makedirs(args.outdir, exist_ok=True)
    t_start = time.time()

    # ---- 1) 从 h5 抽 12000 个唯一行号 ----
    import h5py
    with h5py.File(args.h5, "r") as f:
        n_total = int(f["images"].shape[0])
    print(f"[h5] {args.h5}  images={n_total} 行")

    rng = np.random.default_rng(args.seed)
    idx_full = np.sort(rng.choice(n_total, size=args.n_full, replace=False)).astype(np.int64)
    assert len(np.unique(idx_full)) == args.n_full, "抽到重复行号（不应发生）"
    print(f"[draw] seed={args.seed}  抽出 {args.n_full} 个唯一行号  "
          f"范围 {idx_full.min()}..{idx_full.max()}")

    # ---- 2) 构造嵌套池 ----
    # 默认「随机优先级排序取前 N」→ 无偏随机嵌套子集。原因见模块 docstring：
    # h5 行号按因子字典序排列，直接取"升序前缀"会让小池严重偏向低 floor_hue。
    if args.nest_mode == "random":
        nest_rng = np.random.default_rng(args.seed + 1)
        order = nest_rng.permutation(args.n_full)
        pools = {s: np.sort(idx_full[order[:s]]).astype(np.int64) for s in sizes}
        print(f"[nest-mode] random（第二路 rng seed={args.seed + 1} 打乱后取前 N，无偏）")
    else:
        pools = {s: np.sort(idx_full[:s]).astype(np.int64) for s in sizes}
        print("[nest-mode] prefix（按行号升序取前 N —— 注意因子偏置！）")

    # 硬断言：小池是大池的行号集合子集（两种 nest-mode 的前缀构造都满足，仍显式校验）
    for i in range(len(sizes) - 1):
        a, b = sizes[i], sizes[i + 1]
        sa, sb = set(int(x) for x in pools[a]), set(int(x) for x in pools[b])
        assert len(pools[a]) == a and len(pools[b]) == b, "池大小不符"
        assert sa.issubset(sb), f"嵌套失败：{a} ⊄ {b}"
        print(f"[nest] {a} ⊂ {b}  |{a}∩{b}|={len(sa & sb)}  OK")
    if len(sizes) >= 3:
        s0, sN = sizes[0], sizes[-1]
        assert set(int(x) for x in pools[s0]).issubset(set(int(x) for x in pools[sN]))
        print(f"[nest] {s0} ⊂ {sN}  OK（传递闭包）")

    # ---- 3) 存下标 npy ----
    print()
    for s in sizes:
        p = os.path.join(args.outdir, f"pool_idx_{s}.npy")
        np.save(p, pools[s])
        print(f"[save] {p}  ({len(pools[s])} 行)")

    # ---- 4) 落成图像/标签（预热训练缓存）+ 因子覆盖率 + 内存留证 ----
    manifest = {
        "h5": args.h5,
        "h5_rows_total": n_total,
        "seed": int(args.seed),
        "n_full": int(args.n_full),
        "sizes": sizes,
        "nest_mode": args.nest_mode,
        "draw": f"np.random.default_rng({args.seed}).choice({n_total}, {args.n_full}, replace=False); "
                + ("second rng default_rng(seed+1).permutation(n_full) 排序取前缀（随机嵌套）"
                   if args.nest_mode == "random"
                   else "按行号升序取前缀（prefix，因子偏置）"),
        "files": {s: f"pool_idx_{s}.npy" for s in sizes},
        "nesting_assertion": "set(pool[s_i]) ⊂ set(pool[s_i+1]) for ascending sizes (row numbers)",
        "cache_dir": args.cache_dir,
        "max_span": int(args.max_span),
        "pools": {},
    }

    # 大池先读：这样 Windows 的“进程峰值工作集”读到的就是最大池的真实峰值
    for s in sorted(sizes, reverse=True):
        arr = pools[s]
        key = preset_cache_key(arr)
        cur0, peak0 = _mem_mb()
        t0 = time.time()
        imgs, lab = load_subset_rows(
            args.h5, arr, cache_dir=None if args.no_materialize else args.cache_dir,
            cache_key=key, max_span=args.max_span, verbose=True)
        dt = time.time() - t0
        cur1, peak1 = _mem_mb()
        memline = ""
        if peak1 is not None:
            memline = (f"  RSS {cur1:.0f}MB  peakWS {peak1:.0f}MB"
                       f"（峰值包含本进程此前开销；大池先读→即为最坏峰值）")
        print(f"[materialize] n={s}  imgs{tuple(imgs.shape)} lab{tuple(lab.shape)}  "
              f"{dt:.1f}s{memline}")

        cov = factor_coverage(lab)
        print_coverage(cov, f"pool {s}（cache_key={key}）")
        manifest["pools"][str(s)] = {
            "n": int(s),
            "cache_key": key,
            "imgs_shape": list(imgs.shape),
            "labels_shape": list(lab.shape),
            "coverage": cov,
            "peak_working_set_mb": (round(peak1, 1) if peak1 is not None else None),
        }
        del imgs  # 释放，避免多池叠加占内存

    # ---- 5) 写 manifest ----
    mpath = os.path.join(args.outdir, "pool_manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n[manifest] {mpath}")
    print(f"[done] {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
