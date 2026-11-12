# V3c (rel2, full-coverage refit): rebuild rel2c split n_train=2400 (covers 1600 unique), gen 28k, eval
$py = "D:\Pi\.venv\Scripts\python.exe"
cd D:\Pi
function Log($m){ Write-Output ("[" + (Get-Date -Format HH:mm:ss) + "] " + $m) }
Log "V3c [1/3] rebuild rel2c split (n_train=2400, full coverage of 1600 scenes)"
& $py scripts\make_relational_split.py --mode big_hue_shape --prefix rel2c --n-train 2400 --n-val 256 --out D:\Pi\runs\relational2b
Log "V3c [2/3] gen B0 rel2c (28k, reuse tokenizer_rel)"
& $py scripts\train_gen_rel.py --steps 28000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.0 --prefix rel2c --seed 0 --tokenizer D:\Pi\runs\tokenizer_rel\tokenizer.pt --out D:\Pi\runs\gen_rel2c_b0
Log "V3c [3/3] eval rel2c G1/G2"
& $py scripts\eval_relational.py --ckpt D:\Pi\runs\gen_rel2c_b0\gen.pt --tokenizer D:\Pi\runs\tokenizer_rel\tokenizer.pt --prefix rel2c --manifest D:\Pi\runs\relational2b\manifest.json --seeds_g1 0 1 2 3 4 --seeds_g2 0 1 2 3 4 5 6 7 8 9 --steps 60 --cfg 3.0 --outdir D:\Pi\runs\relational2b\eval
Log "QUEUE_V3C_DONE"
