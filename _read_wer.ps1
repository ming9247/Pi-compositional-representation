# 以管理员运行：读取 WER Kernel_d1 报告
$ErrorActionPreference='SilentlyContinue'
$out='D:\Pi\wer_d1_report.txt'
$lines=@()
$root='C:\ProgramData\Microsoft\Windows\WER\ReportArchive'
$d1 = Get-ChildItem $root -Directory | Where-Object { $_.Name -like 'Kernel_d1*' } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($d1) {
  $lines += "FOLDER: " + $d1.FullName
  $lines += (Get-ChildItem $d1.FullName -Recurse -Force | Select-Object Name,Length,LastWriteTime | Format-Table -Auto | Out-String)
  $wer = Join-Path $d1.FullName 'Report.wer'
  if (Test-Path $wer) { $lines += "--- Report.wer ---"; $lines += (Get-Content $wer -Raw) }
  Get-ChildItem $d1.FullName -Recurse -Include *.dmp,*.hdmp -ErrorAction SilentlyContinue | ForEach-Object { Copy-Item $_.FullName 'D:\Pi\crash_dumps\' -Force; $lines += ("COPIED: " + $_.Name) }
  # 也尝试 ReportQueue
  $q = Get-ChildItem 'C:\ProgramData\Microsoft\Windows\WER\ReportQueue' -Directory | Where-Object { $_.Name -like 'Kernel_d1*' } | Select-Object -First 1
  if ($q) { $lines += "QUEUE FOLDER: " + $q.FullName; $lines += (Get-ChildItem $q.FullName -Force | Select-Object Name,Length | Format-Table -Auto | Out-String) }
} else { $lines += "no Kernel_d1 folder found" }
$lines | Set-Content -Path $out -Encoding UTF8
