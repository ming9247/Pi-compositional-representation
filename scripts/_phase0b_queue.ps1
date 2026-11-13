# Phase-0b：DiT 参照、geo-cap 消融、pi_base/pi_op 续到 20k
param(
  [int]$Steps = 20000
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
  "--seed", "0", "--max_hours", "4"
)
$common10 = @()
foreach ($x in $common) { $common10 += $x }
# 把 steps 替换为 10000（$common 里 --steps 后面那个值）
for ($i = 0; $i -lt $common10.Count; $i++) { if ($common10[$i] -eq "--steps") { $common10[$i + 1] = "10000" } }

function Run-Train($name, $arm, $extra, $useCommon10) {
  $outDir = Join-Path $outRoot $name
  if (Test-Path (Join-Path $outDir "model.pt")) { Write-Host "[skip] $name"; return }
  Write-Host "===== RUN $name arm=$arm ====="
  $base = if ($useCommon10) { $common10 } else { $common }
  $a = @("scripts\train_v2_fast.py", "--arm", $arm, "--out", $outDir) + $base + $extra
  & $py -u @a 2>&1 | Tee-Object -FilePath (Join-Path $outDir "train_console.log")
}

# 1) DiT 10k 参照
Run-Train "dit_ref_10k" "dit" @("--width", "576") $true
# 2) bounded + geo cap（10k，隔离 B3）
Run-Train "pi_op_geo_10k" "pi_v2a" @("--v2_op_mode", "bounded", "--v2_geo_cap") $true

# 3) pi_base / pi_op 续到 20k
foreach ($name in @("pi_base", "pi_op")) {
  $src = Join-Path $outRoot $name
  $dst = Join-Path $outRoot "${name}_20k"
  if (Test-Path (Join-Path $dst "model.pt")) { Write-Host "[skip] ${name}_20k"; continue }
  Write-Host "===== RESUME $name -> ${name}_20k ====="
  $a = @("scripts\train_v2_fast.py", "--arm", "pi_v2a", "--out", $dst,
         "--resume", (Join-Path $src "model.pt"))
  if ($name -eq "pi_op") { $a += @("--v2_op_mode", "bounded") }
  $a += $common
  & $py -u @a 2>&1 | Tee-Object -FilePath (Join-Path $dst "train_console.log")
}
Write-Host "QUEUE-B DONE"
