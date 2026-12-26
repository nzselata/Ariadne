# How many collection workers actually produce more games per hour?
#
# A searched decision is almost entirely JVM clone work, so workers do NOT scale like independent
# jobs -- they compete for the same cores, so per-decision latency grows almost as fast as the
# worker count and a large fleet delivers barely more than ONE worker's decisions/sec. Every worker past the knee costs latency, RAM and a JVM for nothing.
#
# Throughput here is workers / mean_search_s = decisions per second across the fleet. That is the
# quantity collection throughput is proportional to; per-worker latency is not.
param(
    [int[]]$WorkerCounts = @(1, 2, 4, 6, 8, 12),
    [int]$Sims      = 3,
    [int]$Decisions = 15,
    [int]$BasePort  = 8800
)
$ErrorActionPreference = 'Continue'
Set-Location 'C:\Users\Nadav\Documents\Magic AI'
foreach ($w in $WorkerCounts) {
    Write-Host "=== workers=$w ===" -ForegroundColor Cyan
    & .\tools\bench_contention.ps1 -Workers $w -Sims $Sims -Decisions $Decisions `
        -BasePort $BasePort -Out "data/bench/knee_w$w.jsonl" | Out-Null
}
Write-Host "knee sweep done" -ForegroundColor Green
