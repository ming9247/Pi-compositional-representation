# Phase-0e：20k 关键对照（bounded π vs DiT），legacy 已证明会塌陷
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
  "--seed", "0", "--max_hours", "3"
)
$runs = @(
  @{ name = "pi_op_20k";   arm = "pi_v2a"; extra = @("--v2_op_mode", "bounded") },
  @{ name = "dit_ref_20k"; arm = "dit";    extra = @("--width", "576") }
)
foreach ($r in $runs) {
  $outDir = Join-Path $outRoot $r.name
  New-Item -ItemType Directory -Force -Path $outDir | Out-Null
  if (Test-Path (Join-Path $outDir "model.pt")) { Write-Host "[skip] $($r.name)"; continue }
  Write-Host "===== RUN $($r.name) ====="
  $a = @("scripts\train_v2_fast.py", "--arm", $r.arm, "--out", $outDir) + $common + $r.extra
  & $py -u @a 2>&1 | Tee-Object -FilePath (Join-Path $outDir "train_console.log")
}
Write-Host "QUEUE-E DONE"
