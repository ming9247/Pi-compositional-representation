# Wait for the 10k ablation queue to finish, then run the 20k extension queue.
# ASCII-only on purpose.
$ErrorActionPreference = "Continue"
Set-Location D:\Pi
$status = "D:\Pi\runs\_qwen15k\queue_status_ablation.log"
$deadline = (Get-Date).AddHours(4.0)
while ($true) {
  $done = $false
  if (Test-Path $status) {
    $done = [bool](Select-String -Path $status -Pattern "QUEUE ablation DONE" -Quiet)
  }
  if ($done) { break }
  if ((Get-Date) -gt $deadline) {
    "[{0}] CHAIN20 TIMEOUT waiting for ablation queue" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss") | Tee-Object -FilePath "D:\Pi\runs\_qwen15k\queue_status_chain20.log" -Append
    exit 2
  }
  Start-Sleep -Seconds 60
}
"[{0}] ablation done -> starting ext20" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss") | Tee-Object -FilePath "D:\Pi\runs\_qwen15k\queue_status_chain20.log" -Append
& D:\Pi\scripts\_qwen15k_ext20_queue.ps1
"[{0}] ext20 queue finished" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss") | Tee-Object -FilePath "D:\Pi\runs\_qwen15k\queue_status_chain20.log" -Append
