# Pure-Forge draft pods for one set -> deck dumps (Forge-drafted decks to play and evaluate on).
#
# Eight stock Forge bots (-Daz.agentseats=none): CardRanker picks, LimitedDeckBuilder decks. No nets.
# -Daz.gpp=0 plays NO games, so this is a seconds-long drafting pass; the games come later from
# SelfPlay / eval_vs_forge on the decklist that tools/limited_decklist.py builds from these dumps.
#
# -Daz.threads=1 on purpose: Forge's TokenDb lazy load is not thread-safe (HashMultimap race via
# DeckHints in parallel pod PREP) -- run several SETS side by side rather than threading one.
#
#   powershell -File tools\draft_forge_pods.ps1 -Set M11 -Block "Magic 2011" -Pods 168 -Seed 7001
param(
  [Parameter(Mandatory=$true)][string]$Set,
  [Parameter(Mandatory=$true)][string]$Block,
  [int]$Pods = 168,
  [int]$Seed = 7001,
  [string]$Repo = 'C:\Users\Nadav\Documents\Magic AI',
  [string]$ForgeHome = 'C:\Users\nadav\Documents\Forge-2.0.14',
  [string]$OutRoot = ''
)
$ErrorActionPreference = 'Stop'
if (-not $OutRoot) { $OutRoot = Join-Path $Repo 'data\az\clone_dump' }
$dump = Join-Path $OutRoot $Set
New-Item -ItemType Directory -Force -Path $dump | Out-Null

$jar = (Get-ChildItem $ForgeHome -Filter 'forge-gui-desktop-*-jar-with-dependencies.jar' |
        Select-Object -First 1).FullName
if (-not $jar) { throw "no forge jar under $ForgeHome" }
$env:PATH = 'C:\Users\nadav\Documents\jdk-25-az\bin;' + $env:PATH   # the project runtime (tools/jvm.py)

$cp = "$Repo\forge-bridge\out;$ForgeHome\lib\*;$jar"
$args = @(
  '-Xmx8g','-cp',$cp,
  "-Daz.repo=$Repo",
  "-Daz.pods=$Pods", '-Daz.gpp=0',
  "-Daz.block=$Block", "-Daz.set=$Set", "-Daz.seed=$Seed",
  '-Daz.agentseats=none', '-Daz.threads=1',
  "-Daz.dumpdir=$dump",
  'forge.azbridge.DraftPlay'
)
# *** DO NOT `2>&1` A NATIVE EXE IN POWERSHELL 5.1. ***
# It wraps every stderr line in an ErrorRecord (NativeCommandError) and sets $? to $false even when
# java exits 0 -- and with $ErrorActionPreference='Stop' that ErrorRecord is TERMINATING, so the
# script dies on Forge's ordinary warning chatter. Let stderr go to the console untouched and judge
# the run by the artifact it produced (the deck count below), which is the thing we actually need.
Push-Location $ForgeHome
try {
  $prev = $ErrorActionPreference
  $ErrorActionPreference = 'Continue'
  & java $args | Out-Null
  $ErrorActionPreference = $prev
} finally { Pop-Location }

$n = (Get-ChildItem $dump -Filter '*.deck.txt' -ErrorAction SilentlyContinue | Measure-Object).Count
Write-Host ("{0,-5} {1,5} decks -> {2}" -f $Set, $n, $dump)
if ($n -eq 0) { throw "$Set dumped NO decks (check -Daz.dumpdir reached the JVM)" }
