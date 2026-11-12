# V3 GPU queue: tokenizer(rel) -> gen B0(rel) -> eval(rel)
$py = "D:\Pi\.venv\Scripts\python.exe"
cd D:\Pi
function Log($m){ Write-Output ("[" + (Get-Date -Format HH:mm:ss) + "] " + $m) }

Log "V3 [1/3] tokenizer rel (obj_weight 15, 6000 steps)"
& $py scripts\train_tokenizer_mo.py --prefix rel --steps 6000 --batch 32 --lr 8e-4 --obj_weight 15 --out D:\Pi\runs\tokenizer_rel

Log "V3 [2/3] gen B0 rel (22k)"
& $py scripts\train_gen_rel.py --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.0 --prefix rel --seed 0 --tokenizer D:\Pi\runs\tokenizer_rel\tokenizer.pt --out D:\Pi\runs\gen_rel_b0

Log "V3 [3/3] eval rel G1/G2"
& $py scripts\eval_relational.py --ckpt D:\Pi\runs\gen_rel_b0\gen.pt --tokenizer D:\Pi\runs\tokenizer_rel\tokenizer.pt --prefix rel --seeds_g1 0 1 2 3 4 --seeds_g2 0 1 2 3 4 5 6 7 8 9 --steps 60 --cfg 3.0 --outdir D:\Pi\runs\relational\eval

Log "QUEUE_V3_DONE"
