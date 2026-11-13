# Phase-0 生成评测：5 臂 × 2 个 CFG × 32 caption × 4 seed × 40 步 + eval_protocol_v2
param(
  [string]$Cfgs = "1.0,2.0"
)
$ErrorActionPreference = "Continue"
$comfy = "D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\python\python.exe"
Set-Location D:\Pi

$ckpts = @(
  "pi_base=runs\_phase0\pi_base\model_best.pt",
  "pi_op=runs\_phase0\pi_op\model_best.pt",
  "pi_pos=runs\_phase0\pi_pos\model_best.pt",
  "pi_pos_op=runs\_phase0\pi_pos_op\model_best.pt",
  "dit_ref=runs\_phase0\dit_ref_10k\model_best.pt"
)

foreach ($c in $Cfgs.Split(",")) {
  $tag = "cfg" + ($c -replace "\.", "")
  $outDir = "runs\_phase0\gen_$tag"
  if (Test-Path (Join-Path $outDir "dit_ref\latents.npy")) { Write-Host "[skip] $tag"; continue }
  Write-Host "===== SAMPLE $tag ====="
  $a = @("scripts\sample_v3.py", "--caps_npz", "runs\_phase0\eval_caps32.npz",
         "--n", "1", "--seeds", "0,1,2,3", "--steps", "40", "--cfg", $c,
         "--save_latents", "--out", $outDir)
  foreach ($ck in $ckpts) { $a += @("--ckpt", $ck) }
  & $comfy -u @a 2>&1 | Tee-Object -FilePath (Join-Path $outDir "sample.log")

  Write-Host "===== EVAL $tag ====="
  $e = @("scripts\eval_protocol_v2.py")
  foreach ($ck in $ckpts) {
    $arm = $ck.Split("=")[0]
    $e += @("--gen", "$arm=$(Join-Path $outDir $arm)")
  }
  $e += @("--ref_split", "val", "--n_boot", "300", "--out", "runs\_phase0\metrics_$tag.json")
  & $comfy -u @e 2>&1 | Tee-Object -FilePath (Join-Path $outDir "eval.log")
}
Write-Host "GEN-EVAL DONE"
