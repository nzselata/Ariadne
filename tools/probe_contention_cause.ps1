# WHY do concurrent workers slow each other down? Sample the machine WHILE the fleet searches.
#
# A large slowdown with fewer workers than cores is not self-explanatory. If CPU sits near 100%
# the answer is "compute, buy fewer workers"; if it sits well below while throughput still degrades,
# the workers are stalling on something shared (memory bandwidth, cache, locks) and more cores would
# not have helped either.
#
# *** SAMPLE DURING THE SEARCH WINDOW, NOT AROUND IT. *** bench_ismcts spends a long time loading
# torch and the net before it searches anything; a probe that starts at t=0 measures the loader and
# reports a near-idle CPU for a fully busy fleet.
param(
    [int]$Workers   = 12,
    [int]$Sims      = 3,
    [int]$Decisions = 80,
    [int]$WarmupS   = 35,
    [int]$Samples   = 16
)
$ErrorActionPreference = 'Continue'
Set-Location 'C:\Users\Nadav\Documents\Magic AI'

Start-Process -FilePath 'powershell.exe' -ArgumentList @(
    '-ExecutionPolicy','Bypass','-NoProfile','-File','tools\bench_contention.ps1',
    '-Workers',"$Workers",'-Sims',"$Sims",'-Decisions',"$Decisions",
    '-Out',"data/bench/probe_cause_w$Workers.jsonl"
) -WorkingDirectory (Get-Location) -WindowStyle Hidden | Out-Null

Write-Host "warming up $WarmupS s (torch + net load) before sampling..." -ForegroundColor DarkGray
Start-Sleep -Seconds $WarmupS

$cpu = @(); $jThreads = @(); $pThreads = @(); $ctx = @()
for ($i = 0; $i -lt $Samples; $i++) {
    $cpu += [math]::Round((Get-Counter '\Processor(_Total)\% Processor Time' -ErrorAction SilentlyContinue).CounterSamples.CookedValue, 1)
    try { $ctx += [math]::Round((Get-Counter '\System\Context Switches/sec' -ErrorAction SilentlyContinue).CounterSamples.CookedValue, 0) } catch {}
    $j = Get-Process java -ErrorAction SilentlyContinue
    $p = Get-Process python -ErrorAction SilentlyContinue
    if ($j) { $jThreads += (($j | ForEach-Object { $_.Threads.Count }) | Measure-Object -Sum).Sum }
    if ($p) { $pThreads += (($p | ForEach-Object { $_.Threads.Count }) | Measure-Object -Sum).Sum }
    Start-Sleep -Milliseconds 1500
}
function Stat($a, $n) { if ($a.Count) { "$n mean $([math]::Round(($a|Measure-Object -Average).Average,1))  max $(($a|Measure-Object -Maximum).Maximum)" } else { "$n (no samples)" } }
Write-Host ""
Write-Host "--- while $Workers workers search (24 logical processors) ---" -ForegroundColor Cyan
Write-Host (Stat $cpu      'CPU %                ')
Write-Host (Stat $jThreads 'java threads (total) ')
Write-Host (Stat $pThreads 'python threads (total)')
Write-Host (Stat $ctx      'context switches/sec ')
