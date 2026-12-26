# Run the in-process Java self-play harness: a hand-run front end to `python -m tools.jvm selfplay`, which owns how it
# launches (the runtime, Forge home as the cwd, the classpath, the argfile, the decks recorded as -D). Nothing here
# builds a command line; a launch condition added here would be one the Python launchers do not have.
#
#   powershell -ExecutionPolicy Bypass -File tools\run_selfplay_java.ps1 `
#       -Name ec120 -Games 120 [-ExtraFlags '-Daz.trace=tracecast'] [-Deck0 GW] [-Deck1 RG]
#
# Writes logs\<Name>.log and data\az\c_<Name>\, and prints the throughput line. A fresh JVM per run with a fixed seed is
# what makes a single-thread run EXACTLY deterministic, so measurement runs use this one-shot path, never -Serve.
# -Dry writes and prints the argfile without starting a JVM.
param(
    [Parameter(Mandatory)][string]$Name,
    [int]$Games = 120,
    [long]$Seed = 1,
    [string]$ExtraFlags = '',
    [string]$Deck0 = 'GW',
    [string]$Deck1 = 'RG',
    # A file of deck paths, one per line, for a ROUND ROBIN over all of them. A real parameter rather than an
    # -ExtraFlags entry because deck names contain spaces and ExtraFlags is split on whitespace.
    [string]$DeckList = '',
    # A specific weights file instead of data\az\weights.bin; a real parameter for the same reason (the repo path holds
    # a space, so inside -ExtraFlags it would reach java as two arguments).
    [string]$Weights = '',
    # -Serve <dir>: one JVM that stays up and plays batch after batch (the caller drops cmd.properties into <dir>);
    # -Detach returns as soon as it is started.
    [string]$Serve = '',
    [switch]$Detach,
    [string]$Xmx = '2g',
    # Another entry point on the same classpath and flags (e.g. forge.azbridge.StateProbe).
    [string]$Main = 'forge.azbridge.SelfPlay',
    [switch]$Dry
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
# The project's Python: this tree's .venv, or the main tree's for a worktree (.claude\worktrees\<name> has none).
$py = $null
$d = $repo
while ($d) {
    if (Test-Path "$d\.venv\Scripts\python.exe") { $py = "$d\.venv\Scripts\python.exe"; break }
    $d = Split-Path $d -Parent
}
if (-not $py) { throw "no .venv\Scripts\python.exe at or above $repo" }
# Every value as --opt=value: PowerShell 5.1 drops an empty string argument to a native exe.
$a = @("$repo\tools\jvm.py", 'selfplay', "--name=$Name", "--games=$Games", "--seed=$Seed", "--extra-flags=$ExtraFlags",
       "--deck0=$Deck0", "--deck1=$Deck1", "--deck-list=$DeckList", "--weights=$Weights", "--serve=$Serve",
       "--xmx=$Xmx", "--main=$Main", "--repo=$repo")
if ($Detach) { $a += '--detach' }
if ($Dry) { $a += '--dry' }
& $py @a
if ($LASTEXITCODE -ne 0) { throw "tools.jvm selfplay exited $LASTEXITCODE" }
