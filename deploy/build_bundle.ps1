# 组装云端上传包 pi_bundle.tgz（代码 pi/ + scripts/ + deploy/ + 数据）
$stage = "D:\Pi\runs\upload\staging"
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory -Force -Path $stage | Out-Null

# 1) pi 包（只 .py，排除缓存）
$dstPi = Join-Path $stage "pi"
New-Item -ItemType Directory -Force -Path $dstPi | Out-Null
Get-ChildItem "D:\Pi\pi" -Recurse -File -Filter *.py | ForEach-Object {
    $rel = $_.FullName.Substring("D:\Pi\pi".Length).TrimStart('\')
    $tgt = Join-Path $dstPi $rel
    New-Item -ItemType Directory -Force -Path (Split-Path $tgt) | Out-Null
    Copy-Item $_.FullName $tgt
}

# 2) scripts / deploy
New-Item -ItemType Directory -Force -Path "$stage\scripts" | Out-Null
Copy-Item "D:\Pi\scripts\train_v2_fast.py" "$stage\scripts\"
New-Item -ItemType Directory -Force -Path "$stage\deploy" | Out-Null
Copy-Item "D:\Pi\deploy\runenv.sh","D:\Pi\deploy\cloud_run_arm.sh" "$stage\deploy\"

# 3) 数据
$d = "$stage\runs\real\guofeng2430"
New-Item -ItemType Directory -Force -Path $d | Out-Null
Copy-Item "D:\Pi\runs\real\guofeng2430\latents.npy","D:\Pi\runs\real\guofeng2430\manifest.json","D:\Pi\runs\real\guofeng2430\caps_v2.json","D:\Pi\runs\real\guofeng2430\split.json" $d

# 4) 打 tar
$tgz = "D:\Pi\runs\upload\pi_bundle.tgz"
if (Test-Path $tgz) { Remove-Item $tgz }
tar -czf $tgz -C $stage .
Write-Output "=== bundle ==="
Get-Item $tgz | Select-Object FullName,@{n='MB';e={[math]::Round($_.Length/1MB,2)}} | Format-List | Out-String
Write-Output "=== staging 顶层 ==="
Get-ChildItem $stage | Select-Object Name | Format-Table -AutoSize | Out-String
