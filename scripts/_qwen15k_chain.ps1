# Wait for the scan queue to finish, then run the 2x2x2 ablation queue.
# ASCII-only on purpose: Windows PowerShell 5.1 mis-parses UTF-8 no-BOM scripts with Chinese text.
$ErrorActionPreference = "Continue"
Set-Location D:\Pi
$status = "D:\Pi\runs\_qwen15k\queue_status_scan.log"
$deadline = (Get-Date).AddHours(3.0)
while ($true) {
  $done = $false
  if (Test-Path $status) {
    $done = [bool](Select-String -Path $status -Pattern "QUEUE scan DONE" -Quiet)
  }
  if ($done) { break }
  if ((Get-Date) -gt $deadline) {
    "[{0}] CHAIN TIMEOUT waiting for scan queue" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss") | Tee-Object -FilePath "D:\Pi\runs\_qwen15k\queue_status_chain.log" -Append
    exit 2
  }
  Start-Sleep -Seconds 60
}
"[{0}] scan done -> starting ablation" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss") | Tee-Object -FilePath "D:\Pi\runs\_qwen15k\queue_status_chain.log" -Append
& D:\Pi\scripts\_qwen15k_queue.ps1 -Stage ablation
"[{0}] ablation queue finished" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss") | Tee-Object -FilePath "D:\Pi\runs\_qwen15k\queue_status_chain.log" -Append
