# 打包 M3 云端 bundle：复制小数据 + 打代码 zip + 列出需单独上传的大文件
# 用法: pwsh -File runs/m3/pack_m3_bundle.ps1
$ErrorActionPreference = "Stop"
$Root = "D:\Pi"
$B = Join-Path $Root "runs\m3\bundle"
$Data = Join-Path $B "data"
New-Item -ItemType Directory -Force -Path $Data | Out-Null

# 1) 小数据（大文件 latents/text_emb 单独上传，不复制）
Copy-Item (Join-Path $Root "runs\real\qwen15k\split_v2.json") $Data -Force
Copy-Item (Join-Path $Root "runs\real\qwen15k\caps_v2.json") $Data -Force
Copy-Item (Join-Path $Root "runs\real\qwen15k\manifest.json") $Data -Force
Copy-Item (Join-Path $Root "runs\m2\qb\caps16.npz") $Data -Force
Copy-Item (Join-Path $B "checksums.sha256") $Data -Force

# 2) 代码 zip（pi 包 + scripts + configs；排除 __pycache__）
$tmp = Join-Path $B "_code_tmp"
if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
Copy-Item (Join-Path $Root "pi") (Join-Path $tmp "pi") -Recurse -Force
Copy-Item (Join-Path $Root "scripts") (Join-Path $tmp "scripts") -Recurse -Force
Copy-Item (Join-Path $Root "configs") (Join-Path $tmp "configs") -Recurse -Force
Get-ChildItem $tmp -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
$zip = Join-Path $B "code_bundle.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path (Join-Path $tmp "*") -DestinationPath $zip -Force
Remove-Item $tmp -Recurse -Force

# 3) 大文件上传清单
$list = @(
  "runs/real/qwen15k/latents.npy",
  "runs/real/qwen15k/text_emb.npz"
)
Set-Content -Path (Join-Path $B "UPLOAD_LIST.txt") -Value ($list -join "`n") -Encoding utf8

Write-Host "=== bundle ready ==="
Get-ChildItem $B | Select-Object Name,Length | Format-Table -AutoSize
Write-Host "code_bundle.zip size:" ([math]::Round((Get-Item $zip).Length/1MB,2)) "MB"
Write-Host "big files (upload separately):"; $list | ForEach-Object { "  $_" }
