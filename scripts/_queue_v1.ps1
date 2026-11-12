# V1 GPU queue: eval 44k -> train canonical30 -> eval canonical30 (serial)
$py = "D:\Pi\.venv\Scripts\python.exe"
cd D:\Pi

Write-Output "=== [1/3] eval B0 44k (canonical20) ==="
& $py scripts\eval_multiobject_v2.py --ckpt D:\Pi\runs\gen_mo2_b0_44k\gen.pt --tokenizer D:\Pi\runs\tokenizer_mo2\tokenizer.pt --prefix mo2 --seeds_g1 0 1 2 3 4 --seeds_g2 0 1 2 3 4 5 6 7 8 9 --steps 60 --cfg 3.0 --shapes-per-hue 2 --outdir D:\Pi\runs\multiobject_v2\formal_v1\b0_44k 2>&1 | Tee-Object -FilePath D:\Pi\runs\_log_eval_b0_44k.txt

Write-Output "=== [2/3] train B0 canonical30 (22k) ==="
& $py scripts\train_gen_mo.py --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.0 --seed 0 --prefix mo2c3 --tokenizer D:\Pi\runs\tokenizer_mo2\tokenizer.pt --out D:\Pi\runs\gen_mo2c3_b0 2>&1 | Tee-Object -FilePath D:\Pi\runs\_log_train_mo2c3_b0.txt

Write-Output "=== [3/3] eval B0 canonical30 ==="
& $py scripts\eval_multiobject_v2.py --ckpt D:\Pi\runs\gen_mo2c3_b0\gen.pt --tokenizer D:\Pi\runs\tokenizer_mo2\tokenizer.pt --prefix mo2c3 --seeds_g1 0 1 2 3 4 --seeds_g2 0 1 2 3 4 5 6 7 8 9 --steps 60 --cfg 3.0 --shapes-per-hue 3 --outdir D:\Pi\runs\multiobject_v2\canon30\eval_b0 2>&1 | Tee-Object -FilePath D:\Pi\runs\_log_eval_mo2c3_b0.txt

Write-Output "=== QUEUE_V1_DONE ==="
