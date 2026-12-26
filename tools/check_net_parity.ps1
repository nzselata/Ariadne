# Does the JAVA forward pass still compute the same function as PyTorch?
#
#   powershell -ExecutionPolicy Bypass -File tools\check_net_parity.ps1
#
# Seconds, no games. This is the cheap durable version of a question that was once answered by
# running a whole generation of self-play and reading the on-policy divergence out of the corpus --
# minutes, for a check that needs none of it.
#
# *** IT RUNS BOTH TRUNK DEPTHS, AND THAT IS THE POINT. *** Net.java once read "trunk.0.weight" and
# "trunk.2.weight" -- exactly two layers, hardcoded, in a file whose own header says the
# configuration is "DERIVED FROM THE WEIGHT SHAPES, never hardcoded". A depth-3 net loaded cleanly
# with its third layer SILENTLY IGNORED, making the actor a different function from the trainer.
# A fixture at one depth cannot show that the trunk loop generalises, so there are two.
#
# Verified to bite: exporting weights at 1024x2 and checking them against cases built at 1024x3
# fails all 9 cases with diffs ~5e-2 against a ~1e-6 noise floor, and ARGMAX DIFFERS on every one --
# the actor picks different moves. Regenerate fixtures with:
#     tools\export_weights.py --random --seed 0 --hidden-dim H --trunk-depth D --out ...
#     tools\gen_forward_cases.py --seed 0 --hidden-dim H --trunk-depth D --out ...
# The two MUST share --seed, --hidden-dim and --trunk-depth: they build the same random net twice.
# -Classes: the compiled bridge classes to check (default the live forge-bridge\out). A change can be checked from a
# scratch javac build before out/ is rebuilt, which must not happen while a run executes from it.
# -Gpu 1: the forward runs on the GPU (GpuNetJ) instead of the CPU path.
param(
    [string]$Dir = 'data\az\parity',
    [string]$Classes = '',
    [string]$Gpu = '0'
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$forge = if ($env:FORGE_HOME) { $env:FORGE_HOME } else { 'C:\Users\Nadav\Documents\Forge-2.0.14' }
$jdk = 'C:\Users\nadav\Documents\jdk-25-az\bin'   # the project runtime (tools/jvm.py)
if (Test-Path $jdk) { $env:PATH = "$jdk;$env:PATH" }
$jar = (Get-ChildItem "$forge\*jar-with-dependencies.jar" | Select-Object -First 1).FullName
if (-not $Classes) { $Classes = Join-Path $repo 'forge-bridge\out' }
Write-Host "classes $Classes, gpu $Gpu"

$py = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw "no venv python at $py" }
New-Item -ItemType Directory -Force -Path (Join-Path $repo $Dir) | Out-Null
$configs = @(@{h = 1024; d = 3 }, @{h = 512; d = 2 })
$failed = 0
foreach ($c in $configs) {
    $w = Join-Path $repo "$Dir\w_$($c.h)x$($c.d).bin"
    $k = Join-Path $repo "$Dir\cases_$($c.h)x$($c.d).bin"
    # *** REGENERATED EVERY RUN, NOT TRUSTED FROM DISK. ***
    # A fixture is a snapshot of PYTHON's net and inputs, so a stale one does not weaken the
    # comparison -- it silently NARROWS it. When the candidate block widens, stale fixtures contain
    # none of the new features: the script prints "PARITY OK at every trunk depth checked", every
    # case passes, and the block the change was about is never fed to Java at all. That is the
    # guard-that-scanned-nothing failure, and detecting staleness would only turn a false pass into
    # a manual step. Both files are derived from --seed and are cheap, so derive them.
    & $py -m tools.export_weights --random --seed 0 --hidden-dim $c.h --trunk-depth $c.d `
        --out $w | Out-Null
    if ($LASTEXITCODE -ne 0) { Write-Host "export_weights failed for $($c.h)x$($c.d)"; $failed++; continue }
    # the GPU forward takes library slots without features, as the encoder writes them
    # [string[]]: an if-expression unwraps a one-element array into a string, which splatting splits into characters
    [string[]]$zl = @()
    if ($Gpu -ne '0') { $zl = @('--zero-lib-features') }
    & $py -m tools.gen_forward_cases --seed 0 --hidden-dim $c.h --trunk-depth $c.d `
        --out $k @zl | Out-Null
    if ($LASTEXITCODE -ne 0) { Write-Host "gen_forward_cases failed for $($c.h)x$($c.d)"; $failed++; continue }
    Write-Host "--- hidden $($c.h), trunk depth $($c.d) ---"
    # the repo names the CUDA libraries: -Classes may lie outside it, where GpuClient cannot find them from the class path
    [string[]]$audit = @()
    if ($Gpu -ne '0') { $audit = @('-Daz.audit=gpucheck') }
    & java "-Daz.gpu=$Gpu" @audit "-Daz.repo=$repo" `
        -cp "$Classes;$forge\lib\*;$jar" `
        forge.azbridge.NetParity `
        $w "$repo\data\az\card_matrix.bin" $k "$repo\data\card_index.txt" |
        Select-String -Pattern 'trunk_layers|OK|FAIL|cases |CHECK'
    if ($LASTEXITCODE -ne 0) { $failed++ }
}
if ($failed) { Write-Host "PARITY FAILED for $failed configuration(s)"; exit 1 }
Write-Host "PARITY OK at every trunk depth checked"
