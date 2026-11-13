# Phase-0c：从零重跑 pi_base / pi_op 各 20k（不用 resume）
param([int]$Steps = 20000)
$ErrorActionPreference = "Continue"
$py = "D:\Pi\.venv\Scripts\python.exe"
Set-Location D:\Pi
$outRoot = "runs\_phase0"
$common = @(
  "--data", "runs\real\guofeng1529\latents.npy",
  "--split_json", "runs\real\guofeng1529\split_v2.json",
  "--text_npz", "runs\real\guofeng1529\text_emb.npz",
  "--steps", "$Steps", "--batch", "32", "--lr", "1e-4",
  "--depth", "12", "--heads", "8", "--width", "560",
  "--text_dropout", "0.1", "--val_every", "2000", "--val_batch", "32", "--save_best",
  "--ema_decay", "0.999", "--ema_every", "10", "--log_every", "500",
  "--seed", "0", "--max_hours", "4"
)
$runs = @(
  @{ name = "pi_base_20k_fresh"; extra = @() },
  @{ name = "pi_op_20k_fresh";   extra = @("--v2_op_mode", "bounded") }
)
foreach ($r in $runs) {
  $outDir = Join-Path $outRoot $r.name
  New-Item -ItemType Directory -Force -Path $outDir | Out-Null
  if (Test-Path (Join-Path $outDir "model.pt")) { Write-Host "[skip] $($r.name)"; continue }
  Write-Host "===== RUN $($r.name) ====="
  $a = @("scripts\train_v2_fast.py", "--arm", "pi_v2a", "--out", $outDir) + $common + $r.extra
  & $py -u @a 2>&1 | Tee-Object -FilePath (Join-Path $outDir "train_console.log")
}
Write-Host "QUEUE-C DONE"
