# qwen15k training queue (local RTX 4060 Laptop 8GB)
# Stage=scan     : early-stop scan 10k->20k (pi_v2a bounded vs DiT w576 ref, 20k cosine, val every 1k)
# Stage=ablation : pos x op x geo 2x2x2 full ablation (8 cells, 10k steps, seed 0)
# Usage: pwsh -File scripts\_qwen15k_queue.ps1 -Stage scan
param(
  [ValidateSet("scan", "ablation")] [string]$Stage = "scan",
  [int]$Seed = 0
)
$ErrorActionPreference = "Continue"
$py = "D:\Pi\.venv\Scripts\python.exe"
Set-Location D:\Pi
$root = "runs\_qwen15k"
New-Item -ItemType Directory -Force -Path $root | Out-Null
$statusFile = Join-Path $root "queue_status_$Stage.log"

function Log([string]$msg) {
  $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
  Write-Host $line
  Add-Content -Path $statusFile -Value $line -Encoding utf8
}

# Same hyperparameters as docs/44 Phase-0; only the dataset changes to qwen15k.
$common = @(
  "--data", "runs\real\qwen15k\latents.npy",
  "--split_json", "runs\real\qwen15k\split_v2.json",
  "--text_npz", "runs\real\qwen15k\text_emb.npz",
  "--batch", "32", "--lr", "1e-4",
  "--depth", "12", "--heads", "8", "--width", "560",
  "--text_dropout", "0.1", "--val_every", "1000", "--val_batch", "32", "--save_best",
  "--ema_decay", "0.999", "--ema_every", "10", "--log_every", "500",
  "--ckpt_every", "5000", "--seed", "$Seed"
)

if ($Stage -eq "scan") {
  # 20k cosine schedule: val every 1k; model_best.pt is the global best checkpoint.
  $runs = @(
    @{ name = "scan_pi_op_20k";   arm = "pi_v2a"; steps = 20000; maxh = "4";   extra = @("--v2_op_mode", "bounded") },
    @{ name = "scan_dit_ref_20k"; arm = "dit";    steps = 20000; maxh = "4";   extra = @("--width", "576") }
  )
} else {
  # 2x2x2: pos in {none,fourier} x op in {legacy,bounded} x geo in {off,cap}
  # p0=pos none / p1=fourier ; o0=op legacy / o1=bounded ; g0=geo off / g1=geo cap
  $runs = @(
    @{ name = "abl_p0_o0_g0"; arm = "pi_v2a"; steps = 10000; maxh = "2.5"; extra = @() },
    @{ name = "abl_p0_o0_g1"; arm = "pi_v2a"; steps = 10000; maxh = "2.5"; extra = @("--v2_geo_cap") },
    @{ name = "abl_p0_o1_g0"; arm = "pi_v2a"; steps = 10000; maxh = "2.5"; extra = @("--v2_op_mode", "bounded") },
    @{ name = "abl_p0_o1_g1"; arm = "pi_v2a"; steps = 10000; maxh = "2.5"; extra = @("--v2_op_mode", "bounded", "--v2_geo_cap") },
    @{ name = "abl_p1_o0_g0"; arm = "pi_v2a"; steps = 10000; maxh = "2.5"; extra = @("--v2_pos", "fourier") },
    @{ name = "abl_p1_o0_g1"; arm = "pi_v2a"; steps = 10000; maxh = "2.5"; extra = @("--v2_pos", "fourier", "--v2_geo_cap") },
    @{ name = "abl_p1_o1_g0"; arm = "pi_v2a"; steps = 10000; maxh = "2.5"; extra = @("--v2_pos", "fourier", "--v2_op_mode", "bounded") },
    @{ name = "abl_p1_o1_g1"; arm = "pi_v2a"; steps = 10000; maxh = "2.5"; extra = @("--v2_pos", "fourier", "--v2_op_mode", "bounded", "--v2_geo_cap") }
  )
}

Log "QUEUE $Stage START (seed=$Seed, runs=$($runs.Count))"
foreach ($r in $runs) {
  $outDir = Join-Path $root $r.name
  $mp = Join-Path $outDir "model.pt"
  if (Test-Path $mp) {
    $sz = (Get-Item $mp).Length
    if ($sz -gt 100MB) {
      Log "SKIP $($r.name) (model.pt exists, $([math]::Round($sz / 1MB, 1)) MB)"
      continue
    }
    Log "WARN $($r.name) model.pt too small ($sz bytes); rerun"
  }
  New-Item -ItemType Directory -Force -Path $outDir | Out-Null
  Log "START $($r.name) arm=$($r.arm) steps=$($r.steps) extra=[$($r.extra -join ' ')]"
  $trainArgs = @("scripts\train_v2_fast.py", "--arm", $r.arm, "--out", $outDir,
                 "--steps", "$($r.steps)", "--max_hours", $r.maxh) + $common + $r.extra
  & $py -u @trainArgs 2>&1 | Tee-Object -FilePath (Join-Path $outDir "train_console.log")
  $code = $LASTEXITCODE
  if ($code -ne 0) {
    Log "FAIL $($r.name) exit=$code"
  } else {
    Log "DONE $($r.name)"
  }
}
Log "QUEUE $Stage DONE"
