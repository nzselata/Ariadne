# Launch one short EXPERIMENT ARM of the gameplay R-NaD loop, detached, branched from a base checkpoint.
#
#   powershell -File tools\launch_arm.ps1 -Name eta05 -Extra '--eta 0.05'
#
# Every arm: --init-from the base, 6 generations of 1,900 games, evaluated vs Forge at gens 0 and 5
# on 540 mirrored pairs. Arms launched with the same --seed are scored on IDENTICAL deals at the same
# generation index, and tools\eval_vs_forge.py --gen 5 scores the base on those deals too.
param(
    [Parameter(Mandatory)][string]$Name,
    [string]$Extra = '',
    [string]$Base = 'checkpoints\m19_floor\gen045.pt',
    [int]$Generations = 6,
    [int]$Games = 1900,
    [int]$Threads = 12,
    # Continue an existing arm from its journal instead of starting it fresh.
    [switch]$Resume
)
# ONE ARM AT A TIME (a standing rule): parallel training arms contend for the
# same cores and the GPU, so each runs slower and none finishes sooner. Refuse if another arm lives.
$W0 = Split-Path $PSScriptRoot -Parent
foreach ($pf in Get-ChildItem "$W0\logs" -Filter "arm_*.driver.pid" -ErrorAction SilentlyContinue) {
    $other = $pf.Name -replace '\.driver\.pid$', ''
    if ($other -eq "arm_$Name") { continue }
    $opid = [int](Get-Content $pf.FullName)
    # A pid file outlives its process and Windows reuses pids, so "some process has this pid" is not
    # "that arm is running" -- a bare pid check refuses launches over reused pids. Count it only
    # if the process is that arm's rnad_loop.
    $op = Get-CimInstance Win32_Process -Filter "ProcessId=$opid" -ErrorAction SilentlyContinue
    if ($op -and $op.CommandLine -and $op.CommandLine -like "*rnad_loop.py*--run $other*") {
        throw "$other (pid $opid) is still running; one arm at a time"
    }
}
$W = Split-Path $PSScriptRoot -Parent
$env:FORGE_HOME = 'C:\Users\Nadav\Documents\Forge-2.0.14'
$run = "arm_$Name"
$argv = @('tools\rnad_loop.py', '--run', $run, '--init-from', $Base, '--games', "$Games",
          '--generations', "$Generations", '--warmup-iters', '0', '--no-eval-on-anchor',
          '--eval-every', '5', '--eval-games', '540', '--threads', "$Threads", '--own-weights',
          '--decks', 'data\az\decklist_m19_rnad_big.txt', '--grad-clip', '3')
if (-not $Resume) { $argv += '--fresh' }
if ($Extra) { $argv += ($Extra -split '\s+' | Where-Object { $_ }) }
$p = Start-Process -FilePath 'C:\Users\Nadav\Documents\Magic AI\.venv\Scripts\python.exe' -ArgumentList $argv `
    -WorkingDirectory $W -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput "$W\logs\$run.driver.log" -RedirectStandardError "$W\logs\$run.driver.err"
Set-Content "$W\logs\$run.driver.pid" $p.Id
"launched $run (pid $($p.Id)) : $Extra"
