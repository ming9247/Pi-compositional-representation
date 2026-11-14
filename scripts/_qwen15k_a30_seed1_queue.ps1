# A-min 30k seed1 replication (docs/47 A gate GRAY follow-up)
# Only two pi arms; DiT seed0 is enough for the "not worse than DiT+0.005" check.
param()
$ErrorActionPreference = "Continue"
$py = "D:\Pi\.venv\Scripts\python.exe"
Set-Location D:\Pi
$root = "runs\_qwen15k"
New-Item -ItemType Directory -Force -Path $root | Out-Null
$statusFile = Join-Path $root "queue_status_a30_seed1.log"

function Log([string]$msg) {
  $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
  Write-Host $line
  Add-Content -Path $statusFile -Value $line -Encoding utf8
}

$runs = @(
  @{ name = "a30_p1_o1_g0"; arm = "pi_v2a"; steps = 30000; extra = @("--v2_pos", "fourier", "--v2_op_mode", "bounded") },
  @{ name = "a30_p0_o1_g0"; arm = "pi_v2a"; steps = 30000; extra = @("--v2_op_mode", "bounded") }
)

Log "QUEUE a30_seed1 START (runs=$($runs.Count), seed=1)"
foreach ($r in $runs) {
  $runName = "$($r.name)_seed1"
  $outDir = Join-Path $root $runName
  $mp = Join-Path $outDir "model.pt"
  if (Test-Path $mp) {
    $sz = (Get-Item $mp).Length
    if ($sz -gt 100MB) { Log "SKIP $runName (model.pt exists, $([math]::Round($sz / 1MB, 1)) MB)"; continue }
    Log "WARN $runName model.pt too small ($sz bytes); rerun"
  }
  New-Item -ItemType Directory -Force -Path $outDir | Out-Null
  $common = @(
    "--data", "runs\real\qwen15k\latents.npy",
    "--split_json", "runs\real\qwen15k\split_v2.json",
    "--text_npz", "runs\real\qwen15k\text_emb.npz",
    "--batch", "32", "--lr", "1e-4",
    "--depth", "12", "--heads", "8", "--width", "560",
    "--text_dropout", "0.1", "--val_every", "1000", "--val_batch", "32", "--save_best",
    "--ema_decay", "0.999", "--ema_every", "10", "--log_every", "500",
    "--ckpt_every", "5000", "--seed", "1"
  )
  Log "START $runName arm=$($r.arm) steps=$($r.steps) seed=1 extra=[$($r.extra -join ' ')]"
  $trainArgs = @("scripts\train_v2_fast.py", "--arm", $r.arm, "--out", $outDir,
                 "--steps", "$($r.steps)", "--max_hours", "3") + $common + $r.extra
  & $py -u @trainArgs 2>&1 | Tee-Object -FilePath (Join-Path $outDir "train_console.log")
  $code = $LASTEXITCODE
  if ($code -ne 0) { Log "FAIL $runName exit=$code" } else { Log "DONE $runName" }
}
Log "QUEUE a30_seed1 DONE"
