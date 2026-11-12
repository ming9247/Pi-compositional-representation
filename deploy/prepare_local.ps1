# 本机打包：编码 2430 张古风 -> latent；生成 captions；打代码包
# 用法： powershell -ExecutionPolicy Bypass -File D:\Pi\deploy\prepare_local.ps1
$ErrorActionPreference = "Stop"
$root = "D:\Pi"
$cp = "D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\python\python.exe"
$out = "$root\runs\real\guofeng2430"

Write-Host "== 1) 编码 latent（若缺失） =="
if (-not (Test-Path "$out\latents.npy")) {
    & $cp "$root\scripts\prepare_real_latents.py" --folder "D:\图片\古风" --n 2430 --size 256 --batch 16 --out $out
} else { Write-Host "latents.npy 已存在，跳过" }

Write-Host "== 2) 生成 captions =="
& $cp "$root\scripts\make_captions.py" --manifest "$out\manifest.json" --out "$out\caps.json"

Write-Host "== 3) 打代码包（只含代码；暂存目录放在 deploy 之外，避免自嵌套） =="
$stage = "$root\_build_stage"
if (Test-Path $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
New-Item -ItemType Directory -Force -Path $stage | Out-Null
Copy-Item "$root\pi"      (Join-Path $stage "pi") -Recurse
Copy-Item "$root\scripts" (Join-Path $stage "scripts") -Recurse
if (Test-Path "$root\configs") { Copy-Item "$root\configs" (Join-Path $stage "configs") -Recurse }
Copy-Item "$root\deploy"  (Join-Path $stage "deploy") -Recurse
Copy-Item "$root\requirements-cloud.txt" $stage
# 去掉 pycache（用 -ErrorAction 兜底，避免因空目录报错中断）
Get-ChildItem $stage -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue |
    ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force -ErrorAction SilentlyContinue }
$zip = "$root\deploy\code_bundle.zip"
if (Test-Path $zip) { Remove-Item -LiteralPath $zip -Force }
Compress-Archive -Path (Join-Path $stage "*") -DestinationPath $zip
Remove-Item -LiteralPath $stage -Recurse -Force
Write-Host "== DONE =="
Write-Host "代码包: $zip"
Write-Host "数据:   $out\latents.npy / manifest.json / caps.json"
Write-Host "VAE:    D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\models\vae\vae-ft-mse-840000-ema-pruned.safetensors"
