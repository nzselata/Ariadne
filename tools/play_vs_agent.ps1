# Play our agent in Forge's own app: every AI seat of a two-player game is our pilot (forge.azbridge.ForgeHost).
#
#   powershell -ExecutionPolicy Bypass -File tools\play_vs_agent.ps1 -Bundle data\az\p5r\archive\g056
#   powershell -ExecutionPolicy Bypass -File tools\play_vs_agent.ps1 -Bundle ... -Smoke -Deck0 a.dck -Deck1 b.dck
#
# The pilot comes from an ARCHIVE BUNDLE (tools/archive_generation.py): its manifest names the pilot net, the solver
# value net, the mulligan head and the eval flags that generation was evaluated under, and the bundle holds the card
# index and matrix they were trained against. Nothing here restates a production flag by hand.
#
# -Smoke runs forge.azbridge.ForgeHostSmoke instead of the app: one headless game through the same hooks, our agent on
# seat -AgentSeat and Forge's AI on the other, printing a RESULT line.
#
# Nets run on the CPU (-Daz.gpu=0): a human-paced game does not need the GPU, a training loop may be using it, and it
# is what a tablet runs. Only the bundle's sets' cards are held in memory (-Daz.cardsets, from the manifest); a card
# from another set reads as unknown and is counted, so pass -AllCards to play decks from outside those sets.
param(
    # an archived generation, or an agent bundle folder (tools/agent_bundle.py) holding azagent.properties
    [string]$Bundle = '',
    # instead of -Bundle, with -Smoke: a folder of app bundles (one draft, one constructed), both pilots in one JVM as
    # the packaged app hosts them: a constructed match of -Deck0 vs -Deck1, a draft of -Draft, then the decks swapped
    [string]$Agents = '',
    [switch]$Smoke,
    # with -Smoke: draft this block (e.g. 'Magic 2014') instead of playing -Deck0 against -Deck1
    [string]$Draft = '',
    # with -Smoke: best-of-3 matches of -Deck0 against -Deck1 (-Games matches) instead of single games
    [switch]$Match,
    [string]$Deck0 = '',
    [string]$Deck1 = '',
    [long]$Seed = 1,
    [int]$AgentSeat = 0,
    [int]$Games = 1,
    [string]$Name = 'play_vs_agent',
    [string]$Xmx = '4g',
    [switch]$AllCards,
    [string]$ExtraFlags = '',
    # -Web: the play server (forge.azbridge.web.PlayServer) instead of Forge's app: invited testers draft and play the
    # bundle's agent from a browser, on 127.0.0.1:-Port. Sessions and their logs live under data\playtest\, and the
    # invite codes in -Invites (one random code per line and no names; the server holds none).
    [switch]$Web,
    [int]$Port = 8765,
    [string]$Invites = '',
    [int]$MaxSessions = 4,
    # with -Web: the folder of sessions and their logs (default data\playtest\); every unfinished session in it resumes
    [string]$PlayDir = '',
    # with -Web: the developer action "dumpstate" (the live game in Forge's game-state format, for -Shot)
    [switch]$WebDev,
    # -Shot <state.txt>: Forge's own desktop screen on that position, painted to -ShotOut (forge.azbridge.web.ForgeScreenshot)
    [string]$Shot = '',
    [string]$ShotOut = ''
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$forge = if ($env:FORGE_HOME) { $env:FORGE_HOME } else { 'C:\Users\Nadav\Documents\Forge-2.0.14' }
$jdk = if ($env:AZ_JDK) { $env:AZ_JDK } else { 'C:\Users\nadav\Documents\jdk-25-az\bin' }
if (-not (Test-Path "$jdk\java.exe")) { throw "no java.exe at $jdk" }
$jar = @(Get-ChildItem "$forge\forge-gui-desktop-*-jar-with-dependencies.jar")[0].FullName

# data/ is gitignored, so a worktree has none of its own: fall back to the main checkout's, as conftest.py does.
$dataRoot = $repo
if (-not (Test-Path "$repo\data\az")) {
    $common = (& git -C $repo rev-parse --path-format=absolute --git-common-dir).Trim()
    $dataRoot = Split-Path $common -Parent
}
$argfile = "$env:TEMP\$Name.args"
$classes = if ($env:AZ_BRIDGE_OUT) { $env:AZ_BRIDGE_OUT } else { "$repo\forge-bridge\out" }
if ($Agents) {
# THE PACKAGED APP'S TWO PILOTS: every setting from the bundles under -Agents (AppProfile), none from here.
if (-not $Smoke -or -not $Draft -or -not $Deck0 -or -not $Deck1) { throw "-Agents needs -Smoke, -Draft, -Deck0, -Deck1" }
$pilot = (Resolve-Path $Agents).Path
$lines = @(
    "-Xmx$Xmx"
    "-cp `"$classes;$forge\lib\*;$jar`""
    "-Daz.agentseat=1"
)
$lines += ($ExtraFlags -split '\s+' | Where-Object { $_ })
$lines += @(
    "forge.azbridge.ForgeHostSmoke"
    "both"
    "`"$pilot`""
    "`"$Draft`""
    "`"$((Resolve-Path $Deck0).Path)`""
    "`"$((Resolve-Path $Deck1).Path)`""
    "$Seed"
)
} else {
if (-not $Bundle) { throw "name -Bundle (or -Agents with -Smoke)" }
$b = (Resolve-Path (Join-Path $dataRoot $Bundle -Resolve:$false) -ErrorAction SilentlyContinue)
if (-not $b) { $b = Resolve-Path $Bundle }
$b = $b.Path
$props = "$b\azagent.properties"
if (Test-Path $props) {
# An AGENT BUNDLE (tools/agent_bundle.py): every agent setting comes from its azagent.properties alone, exactly as
# Forge's Android app reads it. The command line wins over the file, which is how -AllCards widens the card set.
$pilot = "$b\pilot.bin"
$lines = @(
    "-Xmx$Xmx"
    "-cp `"$classes;$forge\lib\*;$jar`""
    "-Daz.propsfile=`"$props`""
)
if ($AllCards) { $lines += "-Daz.cardsets=" }
} else {
$m = Get-Content "$b\manifest.json" -Raw | ConvertFrom-Json
$pilot = "$b\pilot\" + (Split-Path $m.pilot_bin -Leaf)
$solver = "$b\solver\" + (Split-Path $m.solver_value -Leaf)
$mull = "$b\mull\" + (Split-Path $m.mull_head -Leaf)
foreach ($f in @($pilot, $solver, $mull, "$b\repr\card_index.txt", "$b\repr\card_matrix.bin")) {
    if (-not (Test-Path $f)) { throw "bundle $b has no $f" }
}
# The layout spec belongs to the classes being run, so it comes from this checkout, not from data/.
$layout = "$repo\data\encoder_layout.txt"

$lines = @(
    "-Xmx$Xmx"
    "-cp `"$classes;$forge\lib\*;$jar`""
    "-Daz.agent=1"
    "-Daz.gpu=0"
    # App mode: a session plays game after game in one JVM on reused threads. None of these changes a decision:
    # twinonly drops fp32 copies behind exact bf16 twins, memocap shrinks memos that verify their full key, and
    # lkicache=0 turns off a thread-local copy cache that would outlive games on Forge's pooled game threads.
    "-Daz.twinonly=1"
    "-Daz.memocap=1024"
    "-Daz.lkicache=0"
    "-Daz.repo=`"$dataRoot`""
)
# The pilot's files; with every other -Daz flag they become -Daz.pilot and -Daz.run before the argfile is written.
$lines += @("-Daz.layoutspec=$layout", "-Daz.cardindex=$b\repr\card_index.txt",
    "-Daz.pilotmatrix=$b\repr\card_matrix.bin", "-Daz.pilotweights=$pilot", "-Daz.pilotsolvervalue=$solver",
    "-Daz.pilotmullhead=$mull")
$lines += @($m.eval_flags.jvm_flags -split '\s+' | Where-Object { $_ })
if (-not $AllCards) { $lines += "-Daz.cardsets=$($m.sets -join ',')" }
}
$lines += ($ExtraFlags -split '\s+' | Where-Object { $_ })
}
if ($Agents) {
    # the two-pilot smoke's command line is complete above
} elseif ($Smoke -and $Draft) {
    # A Forge booster draft of block -Draft (our drafter and builder on the bot seats), then best-of-3 matches against
    # the first -Games bot decks with our pilot on the bot's seat (ForgeHostSmoke draft).
    $lines += "-Daz.agentseat=1"
    $lines += "forge.azbridge.ForgeHostSmoke"
    $lines += "draft"
    $lines += "`"$Draft`""
    $lines += "$Seed"
    $lines += "$Games"
} elseif ($Smoke -and $Match) {
    # best-of-3 constructed matches of -Deck0 (seat 0) against -Deck1 in Forge's own Match: sideboarding between
    # games takes the app's path (ForgeHostSmoke match)
    if (-not $Deck0 -or -not $Deck1) { throw "-Match needs -Deck0 and -Deck1" }
    $lines += "-Daz.agentseat=$AgentSeat"
    $lines += "forge.azbridge.ForgeHostSmoke"
    $lines += "match"
    $lines += "`"$((Resolve-Path $Deck0).Path)`""
    $lines += "`"$((Resolve-Path $Deck1).Path)`""
    $lines += "$Seed"
    $lines += "$Games"
} elseif ($Smoke) {
    if (-not $Deck0 -or -not $Deck1) { throw "-Smoke needs -Deck0 and -Deck1" }
    $lines += "-Daz.agentseat=$AgentSeat"
    $lines += "forge.azbridge.ForgeHostSmoke"
    $lines += "`"$((Resolve-Path $Deck0).Path)`""
    $lines += "`"$((Resolve-Path $Deck1).Path)`""
    $lines += "$Seed"
    $lines += "$Games"
} elseif ($Web) {
    # the play server: Forge's draft and match flow with the human's seat in a browser (forge.azbridge.web)
    $playdir = if ($PlayDir) { [IO.Path]::GetFullPath($PlayDir) } else { "$dataRoot\data\playtest" }
    $inv = if ($Invites) { (Resolve-Path $Invites).Path } else { "$playdir\invites.txt" }
    New-Item -ItemType Directory -Force -Path $playdir | Out-Null
    if (-not (Test-Path $inv)) { throw "no invite file at $inv (one code per line)" }
    $lines += "-Daz.port=$Port"
    $lines += "-Daz.maxsessions=$MaxSessions"
    $lines += "-Daz.webroot=`"$repo\webui`""
    $lines += "-Daz.playdir=`"$playdir`""
    $lines += "-Daz.invites=`"$inv`""
    # Forge's own user and cache folders kept apart from the user's Forge install (both or neither: ForgeProfileProperties)
    $lines += "-Daz.forgeuserdir=`"$playdir\forge_user`""
    $lines += "-Daz.forgecachedir=`"$playdir\forge_cache`""
    if ($WebDev) { $lines += "-Daz.trace=webdev" }
    $lines += "forge.azbridge.web.PlayServer"
} elseif ($Shot) {
    # Forge's own desktop screen on a position the play server dumped (-WebDev, "dumpstate"), painted to -ShotOut
    $playdir = "$dataRoot\data\playtest"
    $lines += "-Daz.forgeuserdir=`"$playdir\forge_user_shot`""
    $lines += "-Daz.forgecachedir=`"$playdir\forge_cache`""
    $lines += "forge.azbridge.web.ForgeScreenshot"
    $lines += "`"$((Resolve-Path $Shot).Path)`""
    $lines += "`"$ShotOut`""
} else {
    $lines += "forge.view.Main"
}
# Every -Daz flag above goes through tools/jvm.py launch_flags: the pilot's files and settings become one -Daz.pilot
# directory and the job's settings one -Daz.run file, as for every launch from Python.
$dFlags = @($lines | Where-Object { $_ -like '-Daz.*' } | ForEach-Object { $_ -replace '"', '' })
$rest = @($lines | Where-Object { $_ -notlike '-Daz.*' })
Push-Location $repo
$conv = @(& "$repo\.venv\Scripts\python.exe" -m tools.jvm flags --main forge.azbridge.ForgeHost -- @dFlags)
Pop-Location
if ($LASTEXITCODE -ne 0) { throw "launch flags failed: $conv" }
$conv = @($conv | ForEach-Object { $kv = $_ -split '=', 2; "$($kv[0])=`"$($kv[1])`"" })
$lines = @($rest[0], $rest[1]) + $conv + @($rest | Select-Object -Skip 2)
$lines = $lines -replace '\\', '/'
Set-Content -Path $argfile -Value $lines -Encoding ascii

New-Item -ItemType Directory -Force -Path "$dataRoot\logs" | Out-Null
Write-Host "pilot $pilot, classes $classes"
Push-Location $forge            # FModel resolves res/ against the cwd
try {
    $p = Start-Process -FilePath "$jdk\java.exe" -ArgumentList "`@$argfile" -WorkingDirectory $forge `
        -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput "$dataRoot\logs\$Name.log" -RedirectStandardError "$dataRoot\logs\$Name.err"
} finally {
    Pop-Location
}
Select-String -Path "$dataRoot\logs\$Name.log" -Pattern '^SEAT |^RESULT |^PILOT|^CARD SUBSET|^HISTO |^APP DRAFT|^DRAFT |^DECK |^GAME |^MATCH |^BOARD |^SIDEBOARDER' | ForEach-Object { $_.Line }
if ($p.ExitCode -ne 0) { throw "exited $($p.ExitCode) -- see $dataRoot\logs\$Name.err" }
