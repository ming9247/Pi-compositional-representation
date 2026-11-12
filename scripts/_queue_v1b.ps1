# V1b (clean larger-canonical arm): rebuild mo2c3 split with n_train=1200 (covers 900 unique scenes),
# retrain tokenizer on mo2c3, retrain gen, eval. Isolates "larger canonical set" under a well-fit task.
$py = "D:\Pi\.venv\Scripts\python.exe"
cd D:\Pi
function Log($m){ Write-Output ("[" + (Get-Date -Format HH:mm:ss) + "] " + $m) }

Log "V1b [1/4] rebuild mo2c3 split n_train=1200 n_val=100"
& $py scripts\make_multiobject_v2_split.py --shapes-per-hue 3 --prefix mo2c3 --n-train 1200 --n-val 100 --out D:\Pi\runs\multiobject_v2\canon30

Log "V1b [2/4] train tokenizer_mo2c3 (obj_weight 15, 6000 steps)"
& $py scripts\train_tokenizer_mo.py --prefix mo2c3 --steps 6000 --batch 32 --lr 8e-4 --obj_weight 15 --out D:\Pi\runs\tokenizer_mo2c3

Log "V1b [3/4] train gen B0 canonical30 (22k, proper tokenizer)"
& $py scripts\train_gen_mo.py --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.0 --seed 0 --prefix mo2c3 --tokenizer D:\Pi\runs\tokenizer_mo2c3\tokenizer.pt --out D:\Pi\runs\gen_mo2c3_b0_v2

Log "V1b [4/4] eval B0 canonical30 (proper)"
& $py scripts\eval_multiobject_v2.py --ckpt D:\Pi\runs\gen_mo2c3_b0_v2\gen.pt --tokenizer D:\Pi\runs\tokenizer_mo2c3\tokenizer.pt --prefix mo2c3 --seeds_g1 0 1 2 3 4 --seeds_g2 0 1 2 3 4 5 6 7 8 9 --steps 60 --cfg 3.0 --shapes-per-hue 3 --outdir D:\Pi\runs\multiobject_v2\canon30\eval_b0_v2

Log "QUEUE_V1B_DONE"
