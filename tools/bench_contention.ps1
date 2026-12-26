# What does a searched decision cost when the WHOLE FLEET is searching, not one bridge alone?
#
# The idle-bridge number (tools/sims_cost_sweep.ps1) is a latency measurement with every other core
# spare behind it. Collection runs many workers at once, and a searched decision is almost entirely
# JVM clone work -- so the per-decision cost under load is a DIFFERENT number, and it is the one
# that sets collection throughput. Collection's per-decision cost can be several times the idle
# bench's at the same sim count.
#
# Runs one bench_ismcts per bridge SIMULTANEOUSLY, same sims, and reports the spread.
param(
    [int]$BasePort  = 8800,
    [int]$Workers   = 12,
    [int]$Sims      = 3,
    [int]$Decisions = 20,
    [string]$Model  = 'data/az/playnet_comb_reg_e4.pt',
    [string]$Embed  = 'data/az/card_embeddings.bin',
    [string]$Out    = 'data/bench/contended.jsonl'
)
$ErrorActionPreference = 'Continue'
Set-Location 'C:\Users\Nadav\Documents\Magic AI'
$py = '.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force -Path (Split-Path $Out) | Out-Null
if (Test-Path $Out) { Remove-Item $Out -Force }   # this file is one experiment, not a log

$procs = @()
for ($i = 0; $i -lt $Workers; $i++) {
    $port = $BasePort + $i
    $args = @('-u', '-m', 'tools.bench_ismcts', '--forge-url', "http://127.0.0.1:$port",
              '--model', $Model, '--embed-matrix', $Embed,
              '--sims', "$Sims", '--ismcts', '--decisions', "$Decisions",
              '--seed', "$i",                      # different deals, or 12 copies of one game
              '--label', "contended-p$port", '--out', $Out)
    $procs += Start-Process -FilePath $py -ArgumentList $args -WorkingDirectory (Get-Location) `
        -RedirectStandardOutput "logs\bench-$port.log" -RedirectStandardError "logs\bench-$port.err" `
        -PassThru -WindowStyle Hidden
}
Write-Host "$Workers concurrent benches at sims=$Sims; waiting..." -ForegroundColor Cyan
$procs | Wait-Process -Timeout 1800
Write-Host "contended sweep done -> $Out" -ForegroundColor Green
