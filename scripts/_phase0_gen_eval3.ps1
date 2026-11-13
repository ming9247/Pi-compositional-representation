param(
  [string]$Cfgs = "1.0,2.0",
  [int]$Seeds = 8
)
$ErrorActionPreference = "Continue"
$comfy = "D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\python\python.exe"
Set-Location D:\Pi
$ckpts = @(
  "pi_op_20k=runs\_phase0\pi_op_20k_partial\model_best.pt",
  "dit_ref_20k=runs\_phase0\dit_ref_20k\model_best.pt"
)
$seedStr = (0..($Seeds - 1)) -join ","
foreach ($c in $Cfgs.Split(",")) {
  $tag = "cfg" + ($c -replace "\.", "")
  $outDir = "runs\_phase0\gen3_$tag"
  New-Item -ItemType Directory -Force -Path $outDir | Out-Null
  if (Test-Path (Join-Path $outDir "dit_ref_20k\latents.npy")) { Write-Host "[skip] $tag"; continue }
  Write-Host "===== SAMPLE $tag ====="
  $a = @("scripts\fast_sample.py", "--caps_npz", "runs\_phase0\eval_caps32.npz",
         "--seeds", $seedStr, "--steps", "40", "--cfg", $c, "--save_latents", "--out", $outDir)
  foreach ($ck in $ckpts) { $a += @("--ckpt", $ck) }
  & $comfy -u @a 2>&1 | Tee-Object -FilePath (Join-Path $outDir "sample.log")
  Write-Host "===== EVAL $tag ====="
  $e = @("scripts\eval_protocol_v2.py")
  foreach ($ck in $ckpts) {
    $arm = $ck.Split("=")[0]
    $e += @("--gen", "$arm=$(Join-Path $outDir $arm)")
  }
  $e += @("--ref_split", "val", "--n_boot", "300", "--out", "runs\_phase0\metrics3_$tag.json")
  & $comfy -u @e 2>&1 | Tee-Object -FilePath (Join-Path $outDir "eval.log")
}
Write-Host "GEN-EVAL3 DONE"
