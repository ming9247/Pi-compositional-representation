# Stage 2 (phase-1): held-out training. Artifact-gated (robust to PS5.1 ExitCode quirk).
# Skips a stage whose expected artifact already exists. Memory guard unchanged.
param(
    [string]$Py = "D:\Pi\.venv\Scripts\python.exe",
    [double]$MemLimitGB = 8.0
)
$ErrorActionPreference = "Stop"
Set-Location D:\Pi
$env:PYTHONIOENCODING = "utf-8"
$preset = "D:\Pi\runs\heldout\train_idx_38400_holdout.npy"

function Invoke-Guarded([string]$name, [string[]]$argv, [string]$log, [string]$expect) {
    if (Test-Path $expect) {
        Write-Host "[$name] SKIP (exists $expect)"
        return
    }
    Write-Host "[$name] START $(Get-Date -Format 'HH:mm:ss')"
    $p = Start-Process -FilePath $Py -ArgumentList $argv -NoNewWindow -PassThru `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    $peak = 0.0
    while (-not $p.HasExited) {
        $procs = Get-Process -Name python -ErrorAction SilentlyContinue
        foreach ($pr in $procs) {
            $priv = $pr.PrivateMemorySize64 / 1GB
            if ($priv -gt $peak) { $peak = $priv }
            if ($priv -gt $MemLimitGB) {
                Write-Host ("[$name] MEM GUARD {0:N2} GB > {1} GB, kill PID {2}" -f $priv, $MemLimitGB, $pr.Id)
                Stop-Process -Id $pr.Id -Force
            }
        }
        Start-Sleep -Milliseconds 400
    }
    $p.WaitForExit()
    if (-not (Test-Path $expect)) {
        $tail = ""
        if (Test-Path "$log.err") { $tail = (Get-Content "$log.err" -Tail 8) -join "`n" }
        Write-Host "[$name] FAILED peak=$([math]::Round($peak,2))GB -- no artifact $expect"
        Write-Host $tail
        throw "[$name] did not produce $expect"
    }
    Write-Host ("[{0}] DONE peak={1:N2}GB artifact OK $(Get-Date -Format 'HH:mm:ss')" -f $name, $peak)
}

Invoke-Guarded "tokenizer_ho" @(
    "scripts\train_tokenizer.py", "--n", "38400", "--preset", $preset,
    "--seed", "0", "--steps", "20000", "--mode", "full", "--k_lo", "20",
    "--lr", "8e-4", "--batch", "32", "--out", "D:\Pi\runs\tokenizer_ho"
) "runs\logs_tok_ho.txt" "D:\Pi\runs\tokenizer_ho\tokenizer.pt"

Invoke-Guarded "gen_ho_full" @(
    "scripts\train_gen.py", "--n", "38400", "--preset", $preset,
    "--seed", "0", "--steps", "22000", "--batch", "64", "--lr", "2e-4",
    "--tokenizer", "D:\Pi\runs\tokenizer_ho\tokenizer.pt",
    "--omit_prob", "0.0", "--text_drop", "0.1", "--out", "D:\Pi\runs\gen_ho_full"
) "runs\logs_gen_ho_full.txt" "D:\Pi\runs\gen_ho_full\gen.pt"

Invoke-Guarded "gen_ho_partial" @(
    "scripts\train_gen.py", "--n", "38400", "--preset", $preset,
    "--seed", "0", "--steps", "22000", "--batch", "64", "--lr", "2e-4",
    "--tokenizer", "D:\Pi\runs\tokenizer_ho\tokenizer.pt",
    "--omit_prob", "0.3", "--text_drop", "0.1", "--out", "D:\Pi\runs\gen_ho_partial"
) "runs\logs_gen_ho_partial.txt" "D:\Pi\runs\gen_ho_partial\gen.pt"

Write-Host "ALL DONE $(Get-Date -Format 'HH:mm:ss')"
