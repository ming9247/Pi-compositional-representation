# Step 1 训练完成后自动评测：等待 train.log 出现 RESULT，然后跑 step1_eval_all.py
$ErrorActionPreference = "Continue"
$root = "D:\Pi"
Set-Location $root
$runDir = "runs\genfloor\dit_p2_s0"
$trainLog = Join-Path $runDir "train.log"
$watchLog = Join-Path $runDir "after_train.log"
$deadline = (Get-Date).AddHours(28)

function Log($msg) {
    $line = "[{0:yyyy-MM-dd HH:mm:ss}] {1}" -f (Get-Date), $msg
    Add-Content -Path $watchLog -Value $line -Encoding UTF8
}

Log "watcher started; waiting for $trainLog"
$finished = $false
while ((Get-Date) -lt $deadline) {
    if (Test-Path $trainLog) {
        $tail = (Get-Content $trainLog -Tail 40 -ErrorAction SilentlyContinue) -join "`n"
        if ($tail -match 'RESULT:\s*OK') { $finished = $true; Log "detected RESULT: OK"; break }
        if ($tail -match 'RESULT:\s*STOPPED_OVER_TIME') { $finished = $true; Log "detected RESULT: STOPPED_OVER_TIME"; break }
        if ($tail -match 'Traceback|OutOfMemoryError|CUDA error') {
            Log "detected possible failure marker in train.log (will keep waiting 10 min then stop)"
            Start-Sleep -Seconds 600
            $tail2 = (Get-Content $trainLog -Tail 40 -ErrorAction SilentlyContinue) -join "`n"
            if ($tail2 -match 'RESULT:') { $finished = $true; Log "detected RESULT after failure marker"; break }
            Log "no RESULT after failure marker; watcher aborting"
            exit 2
        }
    }
    Start-Sleep -Seconds 60
}
if (-not $finished) { Log "watcher deadline reached without RESULT"; exit 3 }
Start-Sleep -Seconds 5
$py = "D:\Pi\.venv\Scripts\python.exe"
Log "updating status.json"
& $py -u scripts\step1_update_status.py runs\genfloor\dit_p2_s0 2>&1 | Tee-Object -FilePath (Join-Path $runDir "status_update.log")
Start-Sleep -Seconds 5
$evalLog = Join-Path $runDir "eval_all.log"
Log "running step1_eval_all.py"
& $py -u scripts\step1_eval_all.py --ckpt runs\genfloor\dit_p2_s0\model_best.pt --outdir runs\genfloor\dit_p2_s0 --base_ckpt runs\genfloor\dit_base_s0\model_best.pt --workdir D:\Pi 2>&1 | Tee-Object -FilePath $evalLog
$code = $LASTEXITCODE
Log "step1_eval_all.py exit=$code"
$reportLog = Join-Path $runDir "report.log"
Log "running step1_report.py"
& $py -u scripts\step1_report.py --run-dir runs\genfloor\dit_p2_s0 --protocol docs\55_Step1_patch2_DiT_预注册.md --out docs\56_Step1_patch2_DiT_结果.md 2>&1 | Tee-Object -FilePath $reportLog
$rcode = $LASTEXITCODE
Log "step1_report.py exit=$rcode"
Log "done"
exit $code
