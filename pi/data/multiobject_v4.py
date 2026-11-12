"""第 2 个组合任务（docs/29 C1/C2）：单物体 / 三物体 hue×shape systematicity 数据管线。

背景
----
docs/28 §3：ss2(side×shape)、hs2(hue×side) 两种「按位置绑形状/颜色」的任务在本规模下
G1 只能到 0.275/0.325（<0.90，模型 fit 不到），不能做 G2 载体。docs/29 因此改为
「物体内部因子相关」的变体，保证 G1 可 fit，只改结构维度（物体数）：

· **C1**：单物体，canonical 每色与 2 个形状共现（20 canonical / 20 counter），counter 只在
  test_heldout 出现。结构差异：物体数 2→1，去掉左右槽绑定。
· **C2**：三物体，每个物体各自 hue→shape canonical；counter 配对只在 test_heldout 里、
  恰好一个物体使用（另两个物体 canonical）。结构差异：物体数 2→3、三槽绑定（左/中/右）。

渲染 / 背景 / 颜色 / 文本词表全部复用 ``pi.data.multiobject``（同一套 10 色 × 4 形、
共享中性渐变背景），只有**物体布局与数量**不同。这样 C1/C2 与 mo2 属同一"渲染家族"，
可直接比表征。

⚠️ 与 mo2 的一个关键区别：mo2 的 tokenizer 只在 2 物体左/右位置上训练，实测对
「单物体居中」「三物体三槽」这类新布局的 roundtrip PSNR 只有 ~17 dB（docs/29 执行时
原型确认），所以 C1/C2 **必须各自重训 π tokenizer / patch-AE**（表征随任务重训），
再用同一条 train_gen/eval 管线。这与 mo2 内部"表征只在 mo2 train 上训练"的口径一致。

label 布局
----------
· C1：``(N, 2)`` = ``[hue, shape]``
· C2：``(N, 6)`` = ``[h1, s1, h2, s2, h3, s3]``（物体顺序 = 左/中/右）
scale / orientation 在本任务里固定（MO_SCALE / MO_ORIENT），不进入 label。
"""
from __future__ import annotations

import numpy as np

try:
    from torch.utils.data import Dataset
except ImportError:  # 允许无 torch 环境预览渲染
    class Dataset:  # type: ignore
        pass

from pi.data.multiobject import (
    MO_CY, MO_HUE_N, MO_HUE_RGB, MO_ORIENT, MO_SHAPE_N, MO_SCALE,
    _object_mask_at, background_map, build_mo_vocab,
)
from pi.data.multiobject_v2 import canonical_pairs, counter_pairs, all_pairs
from pi.data.shapes3d import HUE_NAMES, SHAPE_NAMES
from pi.data.synthetic import _shade

MO_NOISE = 0.005

# 任务布局：位置为归一化 (cx, cy)；size 为 _object_mask_at 的尺寸档（0..7）。
TASKS = {
    "c1": {"n_objects": 1, "positions": [(0.50, 0.60)], "size": 7, "box_half_y": 22},
    "c2": {"n_objects": 3, "positions": [(0.17, 0.60), (0.50, 0.60), (0.83, 0.60)],
           "size": 5, "box_half_y": 21},
}


# --------------------------------------------------------------------------
# 渲染
# --------------------------------------------------------------------------
def _draw_object_at(img, hue, shape, size, cx, cy, res):
    mask, nx, depth = _object_mask_at(int(shape), int(size), MO_ORIENT,
                                      cx * res, cy * res, res)
    base = MO_HUE_RGB[int(hue)]
    shaded = _shade(base[None, None, :], 0.0)          # orient=7 → 正面平光
    shaded = shaded * (0.65 + 0.35 * depth)[..., None]
    img[mask] = shaded[mask]


def render_scene_task(task: str, label_row, res: int = 64,
                      rng: np.random.Generator | None = None) -> np.ndarray:
    """按 task 与 label 行渲染一张场景，返回 (res,res,3) float32 ∈[0,1]。"""
    spec = TASKS[task]
    n = spec["n_objects"]
    lab = np.asarray(label_row, dtype=np.int64).ravel()
    assert len(lab) == 2 * n, f"{task} label 应为 {2*n} 维，得到 {len(lab)}"
    rng = rng or np.random.default_rng(0)
    img = background_map(res).copy()
    # 倒序画，保证顺序无关（物体互不重叠）
    for i in range(n - 1, -1, -1):
        hue, shape = int(lab[2 * i]), int(lab[2 * i + 1])
        cx, cy = spec["positions"][i]
        _draw_object_at(img, hue, shape, spec["size"], cx, cy, res)
    img = img + rng.normal(0, MO_NOISE, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def _render_many(task: str, labels, res: int, seed: int):
    n = len(labels)
    out = np.zeros((n, res, res, 3), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    for i in range(n):
        out[i] = (render_scene_task(task, labels[i], res=res, rng=rng) * 255).astype(np.uint8)
    return out


# --------------------------------------------------------------------------
# 文本
# --------------------------------------------------------------------------
def _phrase(h, s, omit_prob, rng):
    words = []
    if rng.random() >= omit_prob:
        words.append(HUE_NAMES[int(h)])
    if rng.random() >= omit_prob:
        words.append(SHAPE_NAMES[int(s)])
    return "a " + (" ".join(words) if words else "shape")


def render_text_task(task: str, label_row, omit_prob: float = 0.0,
                     rng: np.random.Generator | None = None) -> str:
    """label → 文本。C1: 'a red cube'；C2: 'a red cube and a blue sphere and a green cylinder'。"""
    rng = rng or np.random.default_rng(0)
    lab = np.asarray(label_row, dtype=np.int64).ravel()
    n = TASKS[task]["n_objects"]
    parts = [_phrase(lab[2 * i], lab[2 * i + 1], omit_prob, rng) for i in range(n)]
    return " and ".join(parts)


# --------------------------------------------------------------------------
# 数据集
# --------------------------------------------------------------------------
class TaskDataset(Dataset):
    """返回 (x[3,64,64] float, text_ids long, text_mask bool, labels long)。

    imgs   : (N,64,64,3) uint8
    labels : (N, 2*n_objects) int64
    train=True 时文本按 omit_prob 随机省略；val 永远用完整文本。
    """

    def __init__(self, task, imgs, labels, vocab=None, omit_prob=0.0,
                 train=True, seed=0):
        self.task = task
        self.imgs = np.asarray(imgs, dtype=np.uint8)
        self.labels = np.asarray(labels, dtype=np.int64)
        assert len(self.imgs) == len(self.labels)
        self.vocab = vocab or build_mo_vocab()
        self.omit_prob = float(omit_prob)
        self.train = bool(train)
        self.rng = np.random.default_rng(int(seed) + (0 if train else 999))

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        import torch
        lab = self.labels[i]
        text = render_text_task(self.task, lab, self.omit_prob if self.train else 0.0,
                                self.rng if self.train else None)
        ids, mask = self.vocab.encode(text)
        x = torch.from_numpy(self.imgs[i]).permute(2, 0, 1).float() / 255.0
        return (x, torch.tensor(ids, dtype=torch.long),
                torch.tensor(mask, dtype=torch.bool),
                torch.tensor([int(v) for v in lab], dtype=torch.long))


# --------------------------------------------------------------------------
# 划分
# --------------------------------------------------------------------------
def _to_label(task, rows):
    """rows: list of per-object (hue,shape) tuples per scene → (N, 2*n) int64。"""
    n = TASKS[task]["n_objects"]
    arr = np.asarray(rows, dtype=np.int64).reshape(-1, 2 * n)
    return arr


def _sample_objects(task, pool, n, rng):
    """从 pool（(hue,shape) 列表）为 n 个场景各抽 n_objects 个物体。"""
    n_obj = TASKS[task]["n_objects"]
    A = len(pool)
    out = np.empty((n, 2 * n_obj), dtype=np.int64)
    for i in range(n):
        idx = rng.integers(0, A, size=n_obj)
        for j, k in enumerate(idx):
            h, s = pool[int(k)]
            out[i, 2 * j] = h
            out[i, 2 * j + 1] = s
    return out


def build_split(task: str, n_train: int = 600, n_val: int = 80,
                n_test_seen: int = 40, n_test_heldout: int = 40,
                res: int = 64, seed: int = 0, render_seed: int = 52345,
                shapes_per_hue: int = 2) -> dict:
    """构造 C1/C2 的 train/val/test_seen（全 canonical）+ test_heldout（一物体 counter）。"""
    assert task in TASKS, f"未知 task {task!r}"
    n_obj = TASKS[task]["n_objects"]
    can = canonical_pairs(shapes_per_hue)
    cnt = counter_pairs(shapes_per_hue)
    can_set, cnt_set = set(can), set(cnt)
    assert len(cnt) >= 4 and len(can) >= 2

    rng = np.random.default_rng(seed)
    pool_can = list(can)

    # train / val / test_seen：全部物体从 canonical 抽
    train_rows = _sample_objects(task, pool_can, n_train, rng)
    val_rows = _sample_objects(task, pool_can, n_val, rng)
    seen_rows = _sample_objects(task, pool_can, n_test_seen, rng)

    # test_heldout：恰好一个物体用 counter 配对，其余物体 canonical，counter 位置轮换
    ho_rows = np.empty((n_test_heldout, 2 * n_obj), dtype=np.int64)
    which = np.empty((n_test_heldout,), dtype=np.int64)
    for k in range(n_test_heldout):
        cp = cnt[k % len(cnt)]
        ci = k % n_obj                      # counter 放在哪个物体槽
        row = np.empty(2 * n_obj, dtype=np.int64)
        for j in range(n_obj):
            if j == ci:
                row[2 * j], row[2 * j + 1] = cp
            else:
                h, s = pool_can[int(rng.integers(0, len(pool_can)))]
                row[2 * j], row[2 * j + 1] = h, s
        ho_rows[k] = row
        which[k] = ci

    train_labels = _to_label(task, train_rows)
    val_labels = _to_label(task, val_rows)
    seen_labels = _to_label(task, seen_rows)
    ho_labels = _to_label(task, ho_rows)

    # ---- 零泄漏硬断言 ----
    def _leak(labels, tag):
        bad = 0
        for row in labels:
            for j in range(n_obj):
                if (int(row[2 * j]), int(row[2 * j + 1])) in cnt_set:
                    bad += 1
        assert bad == 0, f"[零泄漏失败] {tag} 含 {bad} 个 counter 物体"
        return bad

    _leak(train_labels, "train")
    _leak(val_labels, "val")
    _leak(seen_labels, "test_seen")
    for i, row in enumerate(ho_labels):
        n_cnt = 0
        for j in range(n_obj):
            if (int(row[2 * j]), int(row[2 * j + 1])) in cnt_set:
                n_cnt += 1
        assert n_cnt == 1, f"test_heldout[{i}] 不是恰好 1 个 counter 物体（{n_cnt}）"
        cj = [j for j in range(n_obj)
              if (int(row[2 * j]), int(row[2 * j + 1])) in cnt_set][0]
        assert cj == int(which[i]), f"test_heldout[{i}] which 与 counter 位置不一致"

    # ---- 渲染 ----
    train_imgs = _render_many(task, train_labels, res, render_seed)
    val_imgs = _render_many(task, val_labels, res, render_seed + 1)
    seen_imgs = _render_many(task, seen_labels, res, render_seed + 2)
    ho_imgs = _render_many(task, ho_labels, res, render_seed + 3)

    coverage = {
        "n_objects": n_obj,
        "n_canonical": len(can), "n_counter": len(cnt),
        "train_has_only_canonical": True,
        "n_counter_in_train": 0,
    }
    for j in range(n_obj):
        coverage[f"obj{j}_hue_covered"] = int(
            (np.bincount(train_labels[:, 2 * j], minlength=MO_HUE_N) > 0).sum())
        coverage[f"obj{j}_shape_covered"] = int(
            (np.bincount(train_labels[:, 2 * j + 1], minlength=MO_SHAPE_N) > 0).sum())

    return {
        "task": task, "res": res, "n_objects": n_obj,
        "canonical_pairs": can, "counter_pairs": cnt,
        "train_imgs": train_imgs, "train_labels": train_labels,
        "val_imgs": val_imgs, "val_labels": val_labels,
        "test_seen_imgs": seen_imgs, "test_seen_labels": seen_labels,
        "test_heldout_imgs": ho_imgs, "test_heldout_labels": ho_labels,
        "test_heldout_which": which,
        "coverage": coverage, "zero_leak": True,
    }


# --------------------------------------------------------------------------
# 判级器：N 个物体各一个不重叠框，候选 = 40 个 (hue,shape)，框内 L1 最近邻
# --------------------------------------------------------------------------
def _boxes(task, res):
    """返回 [(y0,y1,x0,x1), ...]，每个物体一个互不重叠的像素框。"""
    spec = TASKS[task]
    n = spec["n_objects"]
    hy = spec["box_half_y"]
    cy = spec["positions"][0][1] * res
    y0 = max(0, int(round(cy - hy)))
    y1 = min(res, int(round(cy + hy)))
    if n == 1:
        return [(y0, y1, 0, res)]
    xs = [int(round(res * i / n)) for i in range(n + 1)]
    return [(y0, y1, xs[i], xs[i + 1]) for i in range(n)]


def _default_dummy():
    return (5, 2)   # cyan cylinder（任意固定值；框互不重叠 → 不污染目标框）


class NObjectJudge:
    """C1/C2 的物体区域近邻判级器（原理同 multiobject.SceneJudge，扩到 1/3 个物体）。"""

    def __init__(self, task: str, res: int = 64, dummy=None, seed: int = 848484):
        self.task = task
        self.res = int(res)
        self.n_objects = TASKS[task]["n_objects"]
        self.size = TASKS[task]["size"]
        self.dummy = tuple(dummy) if dummy is not None else _default_dummy()
        self.boxes = _boxes(task, res)
        self.candidates = [(h, s) for h in range(MO_HUE_N) for s in range(MO_SHAPE_N)]
        # 每个物体槽一组参考模板（只取该槽框内像素）
        self.refs = []
        for j in range(self.n_objects):
            y0, y1, x0, x1 = self.boxes[j]
            ref = np.empty((len(self.candidates), (y1 - y0) * (x1 - x0) * 3),
                           dtype=np.float32)
            rng = np.random.default_rng(seed + j)
            for ci, (h, s) in enumerate(self.candidates):
                objs = [list(self.dummy) for _ in range(self.n_objects)]
                objs[j] = [h, s]
                label = np.array([v for o in objs for v in o], dtype=np.int64)
                img = render_scene_task(task, label, res=res, rng=rng)
                ref[ci] = img[y0:y1, x0:x1].reshape(-1)
            self.refs.append(ref)

    def _region(self, img, box):
        y0, y1, x0, x1 = box
        return np.asarray(img, dtype=np.float32)[y0:y1, x0:x1].reshape(-1)

    def _predict(self, feat, refs):
        d = np.abs(refs - feat[None, :]).mean(axis=1)
        k = int(d.argmin())
        margin = float(np.sort(d)[1] - d[k]) if len(d) > 1 else 0.0
        return self.candidates[k], margin

    def judge(self, imgs):
        a = np.asarray(imgs)
        if a.ndim == 3:
            a = a[None]
        if a.dtype == np.uint8 or a.max() > 1.5:
            a = a.astype(np.float32) / 255.0
        n = len(a)
        out = {}
        for j in range(self.n_objects):
            out[f"o{j}_hue"] = np.zeros(n, dtype=np.int64)
            out[f"o{j}_shape"] = np.zeros(n, dtype=np.int64)
            out[f"o{j}_margin"] = np.zeros(n, dtype=np.float32)
        for i in range(n):
            for j in range(self.n_objects):
                feats = self._region(a[i], self.boxes[j])
                (ph, ps), m = self._predict(feats, self.refs[j])
                out[f"o{j}_hue"][i] = ph
                out[f"o{j}_shape"][i] = ps
                out[f"o{j}_margin"][i] = m
        return out

    def score(self, imgs, labels):
        """labels: (N, 2*n_objects)。返回 all_ok（所有物体都对）、obj_ok（N,n_obj）、preds 等。"""
        labels = np.asarray(labels, dtype=np.int64)
        pr = self.judge(imgs)
        N = len(labels)
        obj_ok = np.zeros((N, self.n_objects), dtype=bool)
        for j in range(self.n_objects):
            obj_ok[:, j] = ((pr[f"o{j}_hue"] == labels[:, 2 * j]) &
                            (pr[f"o{j}_shape"] == labels[:, 2 * j + 1]))
        all_ok = obj_ok.all(axis=1)
        return {
            "preds": pr,
            "obj_ok": obj_ok,
            "all_ok": all_ok,
            "both_ok": all_ok,   # 兼容既有口径命名
            "all_acc": float(all_ok.mean()) if N else float("nan"),
            "obj_acc": [float(obj_ok[:, j].mean()) if N else float("nan")
                        for j in range(self.n_objects)],
        }


def calibrate_judge(task: str, res: int = 64, seed: int = 0) -> dict:
    """真值渲染图当查询 → all_acc 应≈1.0。"""
    split = build_split(task, n_train=20, n_val=10, n_test_seen=40,
                        n_test_heldout=40, res=res, seed=seed)
    judge = NObjectJudge(task, res=res)
    imgs = np.concatenate([split["test_seen_imgs"], split["test_heldout_imgs"]], 0)
    labels = np.concatenate([split["test_seen_labels"], split["test_heldout_labels"]], 0)
    sc = judge.score(imgs, labels)
    return {"n": int(len(labels)), "all_acc": sc["all_acc"],
            "obj_acc": sc["obj_acc"], "calibrated_ok": bool(sc["all_acc"] >= 0.99)}


__all__ = [
    "TASKS", "render_scene_task", "render_text_task", "TaskDataset", "build_split",
    "NObjectJudge", "calibrate_judge", "canonical_pairs", "counter_pairs", "all_pairs",
    "build_mo_vocab", "HUE_NAMES", "SHAPE_NAMES",
]
