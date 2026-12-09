"""从 mo2_128/256 训练图生成随机 64² 裁剪块，供 64² π-T tokenizer 训练（验证"铺图"思路）。"""
import os
import numpy as np

PREP = r"D:\Pi\data\prepared"


def main():
    rng = np.random.default_rng(0)
    crops_tr, crops_va = [], []
    # train crops from both 128 and 256 train sets; val crops from 128 val
    for src, res, per in [("mo2_128", 128, 12), ("mo2_256", 256, 6)]:
        imgs = np.load(os.path.join(PREP, f"{src}_train_imgs.npy"))
        for i in range(len(imgs)):
            for _ in range(per):
                r = int(rng.integers(0, res - 63)); c = int(rng.integers(0, res - 63))
                crops_tr.append(imgs[i, r:r + 64, c:c + 64])
    imgs = np.load(os.path.join(PREP, "mo2_128_val_imgs.npy"))
    for i in range(len(imgs)):
        for _ in range(6):
            r = int(rng.integers(0, 128 - 63)); c = int(rng.integers(0, 128 - 63))
            crops_va.append(imgs[i, r:r + 64, c:c + 64])
    tr = np.stack(crops_tr, 0).astype(np.uint8); va = np.stack(crops_va, 0).astype(np.uint8)
    np.save(os.path.join(PREP, "cropmo_train_imgs.npy"), tr)
    np.save(os.path.join(PREP, "cropmo_train_labels.npy"), np.tile(np.array([0, 0, 0, 0, 7, 7], np.int64), (len(tr), 1)))
    np.save(os.path.join(PREP, "cropmo_val_imgs.npy"), va)
    np.save(os.path.join(PREP, "cropmo_val_labels.npy"), np.tile(np.array([0, 0, 0, 0, 7, 7], np.int64), (len(va), 1)))
    print(f"cropmo train {tr.shape} val {va.shape}")


if __name__ == "__main__":
    main()
