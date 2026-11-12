# V3b (rel2 softened): gen B0 on rel2 (reuse tokenizer_rel) -> eval
$py = "D:\Pi\.venv\Scripts\python.exe"
cd D:\Pi
function Log($m){ Write-Output ("[" + (Get-Date -Format HH:mm:ss) + "] " + $m) }
Log "V3b [1/2] gen B0 rel2 (22k)"
& $py scripts\train_gen_rel.py --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.0 --prefix rel2 --seed 0 --tokenizer D:\Pi\runs\tokenizer_rel\tokenizer.pt --out D:\Pi\runs\gen_rel2_b0
Log "V3b [2/2] eval rel2 G1/G2"
& $py scripts\eval_relational.py --ckpt D:\Pi\runs\gen_rel2_b0\gen.pt --tokenizer D:\Pi\runs\tokenizer_rel\tokenizer.pt --prefix rel2 --manifest D:\Pi\runs\relational2\manifest.json --seeds_g1 0 1 2 3 4 --seeds_g2 0 1 2 3 4 5 6 7 8 9 --steps 60 --cfg 3.0 --outdir D:\Pi\runs\relational2\eval
Log "QUEUE_V3B_DONE"
