# P1 执行命令记录

> 对应预注册：`docs/66_形状颜色因子化tokenizer_预注册_v1.md`
> 本文件由执行队列脚本自动追加；手工命令也记录在此。

## 环境

- 工作目录：`D:\Pi`
- Python：`D:\Pi\.venv\Scripts\python.exe`（torch 2.8.0+cu128）
- GPU：RTX 4060 Laptop 8GB
- 云端成本：0

## 待执行命令

（由 `scripts/run_factorization_queue.py` 在启动时写入）

```
D:\Pi\.venv\Scripts\python.exe -u scripts/train_tokenizer_factorized.py --kind a3 --res 128 --steps 10000 --batch 16 --prefix mo2_128 --out D:\Pi\runs\factorization\tokenizers\a3_sraw --seed 0 --coord_bands 12 --max_freq 16 --shape_input raw
```

```
D:\Pi\.venv\Scripts\python.exe -u scripts/train_tokenizer_factorized.py --kind a1 --res 128 --steps 10000 --batch 16 --prefix mo2_128 --out D:\Pi\runs\factorization\tokenizers\a1 --seed 0 --coord_bands 12 --max_freq 16
```

```
D:\Pi\.venv\Scripts\python.exe -u scripts/train_tokenizer_factorized.py --kind a3 --res 128 --steps 10000 --batch 16 --prefix mo2_128 --out D:\Pi\runs\factorization\tokenizers\a3_snorm --seed 0 --coord_bands 12 --max_freq 16 --shape_input norm
```

```
D:\Pi\.venv\Scripts\python.exe -u scripts/train_tokenizer_factorized.py --kind a3 --res 128 --steps 10000 --batch 16 --prefix mo2_128 --out D:\Pi\runs\factorization\tokenizers\a3_smask --seed 0 --coord_bands 12 --max_freq 16 --shape_input mask --mask_edge
```

```
D:\Pi\.venv\Scripts\python.exe -u scripts/eval_tokenizer_heldout.py --ckpt D:\Pi\runs\factorization\tokenizers\a0_10k\tokenizer.pt --res 128 --prefix mo2_128 --heldout-prefix mo2_128_tokenheldout --outdir D:\Pi\runs\factorization\evals\a0_10k
```

```
D:\Pi\.venv\Scripts\python.exe -u scripts/eval_tokenizer_heldout.py --ckpt D:\Pi\runs\factorization\tokenizers\a1\a1_ae.pt --res 128 --prefix mo2_128 --heldout-prefix mo2_128_tokenheldout --outdir D:\Pi\runs\factorization\evals\a1
```

```
D:\Pi\.venv\Scripts\python.exe -u scripts/eval_tokenizer_heldout.py --ckpt D:\Pi\runs\factorization\tokenizers\a2\a2_ae.pt --res 128 --prefix mo2_128 --heldout-prefix mo2_128_tokenheldout --outdir D:\Pi\runs\factorization\evals\a2
```

```
D:\Pi\.venv\Scripts\python.exe -u scripts/eval_tokenizer_heldout.py --ckpt D:\Pi\runs\factorization\tokenizers\a3_sraw\a3_ae.pt --res 128 --prefix mo2_128 --heldout-prefix mo2_128_tokenheldout --outdir D:\Pi\runs\factorization\evals\a3_sraw
```

```
D:\Pi\.venv\Scripts\python.exe -u scripts/eval_tokenizer_heldout.py --ckpt D:\Pi\runs\factorization\tokenizers\a3_snorm\a3_ae.pt --res 128 --prefix mo2_128 --heldout-prefix mo2_128_tokenheldout --outdir D:\Pi\runs\factorization\evals\a3_snorm
```
