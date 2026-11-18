# _planA_admin_check.ps1 -- 需以管理员身份运行；日志写 D:\Pi\planA_admin_check.log
$ErrorActionPreference = 'Continue'
$log = 'D:\Pi\planA_admin_check.log'
function Log($m){ $ts = (Get-Date).ToString('HH:mm:ss'); "$ts  $m" | Tee-Object -FilePath $log -Append | Out-Null }
"" | Out-File $log -Encoding utf8
Log "===== PlanA admin check START ====="
Log ("User: " + (whoami))

Log "===== 1) SFC /scannow ====="
$sfc = & sfc /scannow 2>&1 | Out-String
$sfc | Out-File ($log -replace '\.log$','_sfc.log') -Encoding utf8
Log ("SFC tail: " + (($sfc -split "`n" | Where-Object {$_ -match '\S'} | Select-Object -Last 6) -join ' | '))

Log "===== 2) DISM CheckHealth ====="
$ch = & DISM /Online /Cleanup-Image /CheckHealth 2>&1 | Out-String
Log ("CheckHealth tail: " + (($ch -split "`n" | Where-Object {$_ -match '\S'} | Select-Object -Last 4) -join ' | '))

Log "===== 3) DISM ScanHealth (may take 5-15 min) ====="
$sh = & DISM /Online /Cleanup-Image /ScanHealth 2>&1 | Out-String
Log ("ScanHealth tail: " + (($sh -split "`n" | Where-Object {$_ -match '\S'} | Select-Object -Last 4) -join ' | '))

Log "===== 4) DISM RestoreHealth (may take 10-30 min) ====="
$rh = & DISM /Online /Cleanup-Image /RestoreHealth 2>&1 | Out-String
Log ("RestoreHealth tail: " + (($rh -split "`n" | Where-Object {$_ -match '\S'} | Select-Object -Last 4) -join ' | '))

Log "===== 5) Minidumps -> copy to D:\Pi\crash_dumps ====="
New-Item -ItemType Directory -Force -Path 'D:\Pi\crash_dumps' | Out-Null
try {
  $md = Get-ChildItem 'C:\Windows\Minidump' -Force -ErrorAction Stop
  Log ("Minidump count: " + $md.Count)
  Copy-Item 'C:\Windows\Minidump\*.dmp' 'D:\Pi\crash_dumps\' -Force -ErrorAction SilentlyContinue
  Log ("Copied: " + ((Get-ChildItem 'D:\Pi\crash_dumps' -ErrorAction SilentlyContinue).Name -join ', '))
} catch { Log ("Minidump access error: " + $_.Exception.Message) }

Log "===== 6) CrashDumpEnabled -> 7 (automatic) ====="
reg add "HKLM\SYSTEM\CurrentControlSet\Control\CrashControl" /v CrashDumpEnabled /t REG_DWORD /d 7 /f | Out-Null
Log "CrashDumpEnabled set to 7 (automatic)"

Log "===== DONE ====="
