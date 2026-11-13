# Phase-0 20k A/B 队列（本机 RTX 4060 Laptop 8GB）
# 用法： powershell -ExecutionPolicy Bypass -File scripts\_phase0_queue.ps1 [-Steps 20000] [-Only "pi_base,pi_pos"]
param(
  [int]$Steps = 20000,
  [string]$Only = "",
  [int]$Seed = 0
)
$ErrorActionPreference = "Continue"
$py = "D:\Pi\.venv\Scripts\python.exe"
Set-Location D:\Pi
$outRoot = "runs\_phase0"
New-Item -ItemType Directory -Force -Path $outRoot | Out-Null

$common = @(
  "--data", "runs\real\guofeng1529\latents.npy",
  "--split_json", "runs\real\guofeng1529\split_v2.json",
  "--text_npz", "runs\real\guofeng1529\text_emb.npz",
  "--steps", "$Steps", "--batch", "32", "--lr", "1e-4",
  "--depth", "12", "--heads", "8", "--width", "560",
  "--text_dropout", "0.1", "--val_every", "2000", "--val_batch", "32", "--save_best",
  "--ema_decay", "0.999", "--ema_every", "10", "--log_every", "200",
  "--seed", "$Seed", "--max_hours", "4"
)

$runs = @(
  @{ name = "pi_base";   arm = "pi_v2a"; extra = @() },
  @{ name = "pi_pos";    arm = "pi_v2a"; extra = @("--v2_pos", "fourier") },
  @{ name = "pi_op";     arm = "pi_v2a"; extra = @("--v2_op_mode", "bounded") },
  @{ name = "pi_pos_op"; arm = "pi_v2a"; extra = @("--v2_pos", "fourier", "--v2_op_mode", "bounded") },
  @{ name = "pi_pos_op_geo"; arm = "pi_v2a"; extra = @("--v2_pos", "fourier", "--v2_op_mode", "bounded", "--v2_geo_cap") },
  @{ name = "dit_ref";   arm = "dit";    extra = @("--width", "576") }
)
if ($Only -ne "") {
  $keep = $Only.Split(",") | ForEach-Object { $_.Trim() }
  $runs = $runs | Where-Object { $keep -contains $_.name }
}

foreach ($r in $runs) {
  $outDir = Join-Path $outRoot $r.name
  if (Test-Path (Join-Path $outDir "model.pt")) { Write-Host "[skip] $($r.name) already done"; continue }
  Write-Host "===== RUN $($r.name) arm=$($r.arm) steps=$Steps ====="
  $trainArgs = @("scripts\train_v2_fast.py", "--arm", $r.arm, "--out", $outDir) + $common + $r.extra
  & $py -u @trainArgs 2>&1 | Tee-Object -FilePath (Join-Path $outDir "train_console.log")
  if ($LASTEXITCODE -ne 0) { Write-Host "[FAIL] $($r.name) exit=$LASTEXITCODE"; }
}
Write-Host "QUEUE DONE"
