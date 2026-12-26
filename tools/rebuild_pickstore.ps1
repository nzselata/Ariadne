# Rebuild data/deckbuild/pickstore_all for BOTH events, sharded by set across N workers.
#
# WHY A SCRIPT: the two passes differ in three arguments and getting any of them wrong is silent.
# Traditional needs --shard-suffix _trad (or it overwrites the Premier shard of the same set) and
# --min-rank "" (its rank column is blank, so a rank gate drops the event entirely -- that blank
# slice is a large share of all picks). Both passes exclude FDN, which is the held-out eval set.
#
# Each worker verifies nothing (--no-verify): they share one --cache, so a worker finishing early
# would otherwise load the shards the others are still writing. Verify once at the end instead.
#
# *** INVOKE WITH -ExecutionPolicy Bypass FROM ANYTHING THAT IS NOT THE POWERSHELL TOOL. ***
# `powershell -File tools/rebuild_pickstore.ps1` from bash dies with UnauthorizedAccess before a
# single line runs -- the machine's execution policy blocks unsigned scripts, and the PowerShell
# tool happens to bypass it. That failure looks nothing like a data problem, and a chain that does
# not check for it will happily train the next stage on the OLD store.
param(
  [string]$Cache   = "data/deckbuild/pickstore_all",
  [int]   $Workers = 6,
  [string]$Exclude = "FDN",
  [double]$CensorPrior = 1.0
)
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force -Path logs | Out-Null

# One shard per (set, event) that has a picks npz. Split by set so a set's two events land on the
# same worker -- they read the same source CSV-derived arrays and share OS page cache.
$sets = Get-ChildItem "data/17lands/picks" -Filter "*.npz" |
        ForEach-Object { $_.BaseName.Split(".")[1] } |
        Sort-Object -Unique | Where-Object { $_ -ne $Exclude }
Write-Host "$($sets.Count) sets -> $Workers workers"

$procs = @()
for ($i = 0; $i -lt $Workers; $i++) {
  $mine = @($sets | Where-Object { [array]::IndexOf($sets, $_) % $Workers -eq $i })
  if ($mine.Count -eq 0) { continue }
  Write-Host ("  worker {0}: {1}" -f $i, ($mine -join " "))
  # `none`, not "": PowerShell 5.1 drops an empty-string argument to a native executable, so
  # `--min-rank ""` arrives as a bare flag and argparse rejects it. That failure took out all six
  # workers on the first run of this script.
  $common = @("--cache", $Cache, "--min-rank", "none", "--mmap", "--no-verify",
              "--censor-prior", $CensorPrior, "--only") + $mine
  # Premier then Traditional, sequentially within the worker. Each argument is quoted separately;
  # note `-join` binds LOOSER than `+`, so the join must be fully parenthesised or the whole
  # command string gets folded into the array first.
  $q = { param($a) ($a | ForEach-Object { "'$_'" }) -join " " }
  $cmd = "& '$py' -m mtg_deckbuild.draft_stream " +
         (& $q ($common + @("--event", "PremierDraft"))) +
         "; if (`$LASTEXITCODE -ne 0) { exit 1 }; " +
         "& '$py' -m mtg_deckbuild.draft_stream " +
         (& $q ($common + @("--event", "TradDraft", "--shard-suffix", "_trad")))
  $procs += Start-Process -FilePath "powershell" -PassThru -NoNewWindow `
      -ArgumentList @("-NoProfile", "-Command", $cmd) `
      -RedirectStandardOutput "logs/pickstore-all-$i.log" `
      -RedirectStandardError  "logs/pickstore-all-$i.err"
}
$procs | Wait-Process
Write-Host "`nall workers done -- verifying the whole store"
& $py -c @"
import sys; sys.path.insert(0, '.')
from pathlib import Path
from mtg_deckbuild.draft_stream import DraftPickStore
st = DraftPickStore(Path(r'$Cache'))
prem = [s for s in st.sets if not s.endswith('_trad')]
trad = [s for s in st.sets if s.endswith('_trad')]
tot = sum(st.n_picks(s) for s in st.sets)
print(f'{len(prem)} Premier + {len(trad)} Traditional shards, {tot:,} eligible picks')
"@
