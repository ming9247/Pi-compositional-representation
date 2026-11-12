# Combined GPU queue: V1 (eval44k, train+eval can30) + V2 (base3k/data12k/reg3k/ema999 + diags)
# Runs serially on the single GPU. Errors do not stop the chain (markers + per-step logs).
$py = "D:\Pi\.venv\Scripts\python.exe"
cd D:\Pi
function Log($m){ Write-Output ("[" + (Get-Date -Format HH:mm:ss) + "] " + $m) }
$TOK3 = "D:\Pi\runs\tokenizer_3000\tokenizer.pt"
$TOK2 = "D:\Pi\runs\tokenizer_mo2\tokenizer.pt"

Log "SANITY: eval existing gen_mo2_b0 with updated eval script (expect G2 approx 0.475)"
& $py scripts\eval_multiobject_v2.py --ckpt D:\Pi\runs\gen_mo2_b0\gen.pt --tokenizer $TOK2 --prefix mo2 --seeds_g1 0 1 2 3 4 --seeds_g2 0 1 2 3 4 5 6 7 8 9 --steps 60 --cfg 3.0 --shapes-per-hue 2 --outdir D:\Pi\runs\multiobject_v2\_sanity_b0

Log "V1 [1/3] eval B0 44k (canonical20)"
& $py scripts\eval_multiobject_v2.py --ckpt D:\Pi\runs\gen_mo2_b0_44k\gen.pt --tokenizer $TOK2 --prefix mo2 --seeds_g1 0 1 2 3 4 --seeds_g2 0 1 2 3 4 5 6 7 8 9 --steps 60 --cfg 3.0 --shapes-per-hue 2 --outdir D:\Pi\runs\multiobject_v2\formal_v1\b0_44k

Log "V1 [2/3] train B0 canonical30 (22k)"
& $py scripts\train_gen_mo.py --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.0 --seed 0 --prefix mo2c3 --tokenizer $TOK2 --out D:\Pi\runs\gen_mo2c3_b0

Log "V1 [3/3] eval B0 canonical30"
& $py scripts\eval_multiobject_v2.py --ckpt D:\Pi\runs\gen_mo2c3_b0\gen.pt --tokenizer $TOK2 --prefix mo2c3 --seeds_g1 0 1 2 3 4 --seeds_g2 0 1 2 3 4 5 6 7 8 9 --steps 60 --cfg 3.0 --shapes-per-hue 3 --outdir D:\Pi\runs\multiobject_v2\canon30\eval_b0

Log "V2 [A] train base3k"
& $py scripts\train_gen.py --preset D:\Pi\runs\div_arms\pool_idx_3000.npy --n 3000 --seed 0 --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.0 --save_every 11000 --out D:\Pi\runs\div_arms\base3k --tokenizer $TOK3
Log "V2 [A] diag base3k final"
& $py scripts\diag_div_arm.py --ckpt D:\Pi\runs\div_arms\base3k\gen.pt --tokenizer $TOK3 --preset D:\Pi\runs\div_arms\pool_idx_3000.npy --n 3000 --seed 0 --outdir D:\Pi\runs\div_arms\base3k
Log "V2 [A] diag base3k step11000 (early-stop)"
& $py scripts\diag_div_arm.py --ckpt D:\Pi\runs\div_arms\base3k\gen_step11000.pt --tokenizer $TOK3 --preset D:\Pi\runs\div_arms\pool_idx_3000.npy --n 3000 --seed 0 --outdir D:\Pi\runs\div_arms\base3k\diag_step11000

Log "V2 [B] train data12k"
& $py scripts\train_gen.py --preset D:\Pi\runs\div_arms\pool_idx_12000.npy --n 12000 --seed 0 --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.0 --save_every 11000 --out D:\Pi\runs\div_arms\data12k --tokenizer $TOK3
Log "V2 [B] diag data12k final"
& $py scripts\diag_div_arm.py --ckpt D:\Pi\runs\div_arms\data12k\gen.pt --tokenizer $TOK3 --preset D:\Pi\runs\div_arms\pool_idx_12000.npy --n 12000 --seed 0 --outdir D:\Pi\runs\div_arms\data12k
Log "V2 [B] diag data12k step11000 (early-stop)"
& $py scripts\diag_div_arm.py --ckpt D:\Pi\runs\div_arms\data12k\gen_step11000.pt --tokenizer $TOK3 --preset D:\Pi\runs\div_arms\pool_idx_12000.npy --n 12000 --seed 0 --outdir D:\Pi\runs\div_arms\data12k\diag_step11000

Log "V2 [C] train reg3k (wd0.1 + dropout0.1)"
& $py scripts\train_gen.py --preset D:\Pi\runs\div_arms\pool_idx_3000.npy --n 3000 --seed 0 --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.0 --weight_decay 0.1 --dropout 0.1 --save_every 11000 --out D:\Pi\runs\div_arms\reg3k --tokenizer $TOK3
Log "V2 [C] diag reg3k final"
& $py scripts\diag_div_arm.py --ckpt D:\Pi\runs\div_arms\reg3k\gen.pt --tokenizer $TOK3 --preset D:\Pi\runs\div_arms\pool_idx_3000.npy --n 3000 --seed 0 --outdir D:\Pi\runs\div_arms\reg3k

Log "V2 [D] train ema999 (ema_decay 0.999)"
& $py scripts\train_gen.py --preset D:\Pi\runs\div_arms\pool_idx_3000.npy --n 3000 --seed 0 --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.0 --ema_decay 0.999 --save_every 11000 --out D:\Pi\runs\div_arms\ema999 --tokenizer $TOK3
Log "V2 [D] diag ema999 final"
& $py scripts\diag_div_arm.py --ckpt D:\Pi\runs\div_arms\ema999\gen.pt --tokenizer $TOK3 --preset D:\Pi\runs\div_arms\pool_idx_3000.npy --n 3000 --seed 0 --outdir D:\Pi\runs\div_arms\ema999

Log "QUEUE_V1V2_DONE"
