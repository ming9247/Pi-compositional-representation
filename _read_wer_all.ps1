$ErrorActionPreference='SilentlyContinue'
$root='C:\ProgramData\Microsoft\Windows\WER\ReportArchive'
$out='D:\Pi\wer_all_buckets.txt'
$lines=@()
foreach($d in (Get-ChildItem $root -Directory | Where-Object { $_.Name -match 'Kernel' } | Sort-Object LastWriteTime)){
  $wer=Join-Path $d.FullName 'Report.wer'
  if(Test-Path $wer){
    $c = Get-Content $wer
    $g = { param($k) $m = $c | Where-Object { $_ -like ($k + '=*') } | Select-Object -First 1; if($m){ ($m -replace ('^' + [regex]::Escape($k) + '='),'') } else { '' } }
    $et = & $g 'EventTime'
    $etd = ''
    if($et){ try { $etd = ([DateTime]::FromFileTime([int64]$et)).ToString('yyyy-MM-dd HH:mm:ss') } catch {} }
    $bk = & $g 'Sig[0].Value'
    $p4 = & $g 'Sig[4].Value'
    $bkt = & $g 'Response.BucketId'
    $rid = & $g 'ReportIdentifier'
    $lines += ("{0,-8} | {1} | Bugcheck=0x{2,-8} | P4={3,-18} | Bucket={4}" -f ($d.Name -split '_')[1], $etd, $bk, $p4, $bkt)
  } else { $lines += ($d.Name + "  <no Report.wer>") }
}
$lines | Set-Content -Path $out -Encoding UTF8
"done, lines=" + $lines.Count
