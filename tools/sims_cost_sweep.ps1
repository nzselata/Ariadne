# Why does a 3-sim search cost nearly as much as an 80-sim one? Separate FIXED per-decision cost
# from MARGINAL per-sim cost by sweeping --sims on one idle bridge.
#
# *** SEQUENTIAL, ONE BRIDGE, NOTHING ELSE RUNNING. *** This measures LATENCY, so a parallel sweep
# would have each arm contending with the others and every number would be a statement about load
# rather than about sims -- a loaded collection can read several times slower per decision than
# the same path measured idle.
#
# Cost model: search_s(sims) = fixed + marginal * sims. Fit it and the answer falls out --
# if `fixed` dominates at 3 sims then sim count is not the lever and never was.
param(
    [int]$Port = 8800,
    [int[]]$Sims = @(1, 3, 10, 40, 80),
    [int]$Decisions = 20,
    [string]$Model = 'data/az/playnet_comb_reg_e4.pt',
    [string]$Embed = 'data/az/card_embeddings.bin',
    [string]$Out   = 'data/bench/sims_sweep.jsonl',
    [string]$Label = 'newbuild'
)
$ErrorActionPreference = 'Continue'
Set-Location 'C:\Users\Nadav\Documents\Magic AI'
$py = '.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force -Path (Split-Path $Out) | Out-Null

foreach ($s in $Sims) {
    Write-Host "=== sims=$s ===" -ForegroundColor Cyan
    & $py -u -m tools.bench_ismcts --forge-url "http://127.0.0.1:$Port" `
        --model $Model --embed-matrix $Embed `
        --sims $s --ismcts --decisions $Decisions `
        --label "$Label-sims$s" --out $Out
}
Write-Host "sweep done -> $Out" -ForegroundColor Green
