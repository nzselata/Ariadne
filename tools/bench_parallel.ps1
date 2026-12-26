# Where is the knee in parallel self-play throughput?
#
#   powershell -ExecutionPolicy Bypass -File tools\bench_parallel.ps1 -Workers 1,2,4,8,12,16,24 -Games 60
#
# PROCESS-level parallelism, not threads, and that is forced rather than chosen:
# ExternalController.defaultDecider is a static, documented single-session -- one shared agent would
# answer every worker's games and silently serialise them behind its scratch buffers. N JVMs each
# get their own static. The cost is N card-DB loads (each slow and memory-heavy), which is why the arms
# below are sized in GAMES rather than seconds.
#
# THE METRIC. SelfPlay reports games/s as completed / SUM(per-game wall), so it excludes JVM
# startup and the card DB load -- it is pure play time. Aggregate throughput is therefore the SUM
# of per-worker rates, and per-worker rate against the N=1 rate is the efficiency that locates the
# knee. Both are reported: a flat aggregate with collapsing per-worker rates is a saturated
# machine, while a falling aggregate is contention that is actively costing throughput.
#
# EVERY WORKER IN AN ARM PLAYS THE SAME SEED, so the games are identical across workers and any
# rate difference is contention rather than a harder deal. That makes the arm a controlled
# measurement; it is NOT how a real collection run should be seeded.
param(
    [string]$Workers = '1,2,4,8,12,16,24',   # string, not int[]: `powershell -File`
                                             # flattens `-Workers 1,2` to 12 and runs
                                             # a 12-worker arm without complaining

    [int]$Games = 60,
    [long]$Seed = 1,
    [string]$Deck0 = 'GW',
    [string]$Deck1 = 'RG',
    [switch]$KeepCorpus,          # arms discard their corpus once scored; set to inspect one
    # 2g: the heap makes no difference once Forge's forced per-game System.gc() is gone, and
    # memory per worker is what binds this sweep.
    [string]$Xmx = '2g',
    # Stop at the first arm that does not meaningfully beat the previous one. The knee is the
    # answer; arms past it cost minutes to confirm a curve that is already flat.
    [double]$FlatThreshold = 0.05,
    # EMPTY. The verified fast paths are AzFlags defaults now, and this list used to enable
    # -Daz.pinstatics, which is deliberately opt-in (it corrupted combat legality once and its
    # pool guard was vacuous until 2026-09-05). The collector is the project runtime's default.
    [string]$Flags = ''
)
$ErrorActionPreference = 'Stop'
$repo  = Split-Path $PSScriptRoot -Parent
$forge = if ($env:FORGE_HOME) { $env:FORGE_HOME } else { 'C:\Users\Nadav\Documents\Forge-2.0.14' }
$jdk   = 'C:\Users\nadav\Documents\jdk-25-az\bin'
$env:PATH = "$jdk;$env:PATH"
$jar = @(Get-ChildItem "$forge\forge-gui-desktop-*-jar-with-dependencies.jar")[0].FullName
$d0  = "$forge\res\quest\precons\Core Set 2019 Welcome Deck $Deck0.dck"
$d1  = "$forge\res\quest\precons\Core Set 2019 Welcome Deck $Deck1.dck"

# A competing process invalidates every arm, not just slows it. Refuse rather than report.
$busy = @(Get-CimInstance Win32_Process -Filter "Name='java.exe'")
if ($busy.Count -gt 0) { throw "$($busy.Count) java.exe already running -- a parallel benchmark on a busy box measures the other workload." }

$workerList = @($Workers -split ',' | ForEach-Object { [int]$_.Trim() })
Write-Host "arms: $($workerList -join ', ')"
$results = @()
foreach ($n in $workerList) {
    $freeGB = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
    Write-Host "`n=== N=$n workers x $Games games (free RAM ${freeGB} GB) ===" -ForegroundColor Cyan
    $procs = @()
    for ($i = 0; $i -lt $n; $i++) {
        $tag = "par${n}_$i"
        $corpus = "$repo\data\az\c_$tag"
        if (Test-Path $corpus) { Remove-Item $corpus -Recurse -Force }
        New-Item -ItemType Directory -Force -Path $corpus | Out-Null
        # the repo's default pilot and this worker's job, as -Daz.pilot and -Daz.run (tools/jvm.py launch_flags)
        $dFlags = @("-Daz.repo=$repo", "-Daz.weights=$repo\data\az\weights.bin",
            "-Daz.matrix=$repo\data\az\card_matrix.bin", "-Daz.cardindex=$repo\data\card_index.txt",
            "-Daz.layoutspec=$repo\data\encoder_layout.txt", "-Daz.corpus=$corpus") + @($Flags -split '\s+' | Where-Object { $_ })
        Push-Location $repo
        $conv = @(& "$repo\.venv\Scripts\python.exe" -m tools.jvm flags -- @dFlags)
        Pop-Location
        if ($LASTEXITCODE -ne 0) { throw "launch flags failed: $conv" }
        $lines = @(
            "-Xmx$Xmx"
            "-cp `"$repo\forge-bridge\out;$forge\lib\*;$jar`""
        ) + @($conv | ForEach-Object { $kv = $_ -split '=', 2; "$($kv[0])=`"$($kv[1])`"" }) + @(
            "forge.azbridge.SelfPlay", "`"$d0`"", "`"$d1`"", "$Games", "$Seed")
        # Forward slashes: a java argfile treats backslash as an escape.
        $af = "$env:TEMP\bench_$tag.args"
        Set-Content -Path $af -Value ($lines -replace '\\', '/') -Encoding ascii
        $procs += Start-Process -FilePath java -ArgumentList "`@$af" -WorkingDirectory $forge `
            -NoNewWindow -PassThru `
            -RedirectStandardOutput "$repo\logs\$tag.log" -RedirectStandardError "$repo\logs\$tag.err"
    }
    # Peak working set across the arm, sampled while it runs: catches paging before it silently
    # turns the measurement into a disk benchmark.
    $peakGB = 0.0
    while ($procs | Where-Object { -not $_.HasExited }) {
        Start-Sleep -Seconds 5
        # Re-read liveness AFTER the sleep and guard the empty case: workers can all exit inside
        # the 5 s window, and Get-Process -Id $null throws rather than returning nothing.
        $live = @($procs | Where-Object { -not $_.HasExited } | ForEach-Object { $_.Id })
        if ($live.Count -eq 0) { break }
        $ws = ((Get-Process -Id $live -ErrorAction SilentlyContinue) |
               Measure-Object WorkingSet64 -Sum).Sum
        if ($ws) { $peakGB = [math]::Max($peakGB, [math]::Round($ws / 1GB, 2)) }
    }
    $rates = @()
    $done = 0
    for ($i = 0; $i -lt $n; $i++) {
        $log = "$repo\logs\par${n}_$i.log"
        $m = Select-String -Path $log -Pattern '([\d.]+) games/s single-threaded' | Select-Object -First 1
        $c = Select-String -Path $log -Pattern '^(\d+)/(\d+) games completed' | Select-Object -First 1
        if ($m) { $rates += [double]$m.Matches[0].Groups[1].Value }
        if ($c) { $done += [int]$c.Matches[0].Groups[1].Value }
    }
    if ($rates.Count -ne $n) { Write-Host "  WARNING: only $($rates.Count)/$n workers reported a rate" -ForegroundColor Yellow }
    # DROP THE CORPUS AS SOON AS THE ARM IS SCORED. A throughput arm's output has no consumer --
    # the rate comes from the log, and the corpus is only there because SelfPlay always writes one.
    # Deleted per arm rather than at the end so N=24 never has 24 arms' worth on disk at once.
    # (Same shape the training loop wants: under R-NaD a corpus is stale the moment the policy
    # updates, so it is generated, consumed, and discarded rather than accumulated.)
    if (-not $KeepCorpus) {
        # The path here held a literal BEL byte (0x07) instead of `\a`, from a write that
        # interpreted the escape: "$repo\data\az\..." had become "$repo\data<BEL>z\...".
        # Invisible twice over -- a terminal renders BEL as nothing, so it greps and reads as
        # `dataz`, and -ErrorAction SilentlyContinue swallowed the resulting miss, so every
        # arm kept its corpora. Verify a path at the BYTE level when a silent cleanup
        # appears not to run.
        for ($i = 0; $i -lt $n; $i++) { Remove-Item "$repo\data\az\c_par${n}_$i" -Recurse -Force -ErrorAction SilentlyContinue }
    }
    $agg = ($rates | Measure-Object -Sum).Sum
    $per = ($rates | Measure-Object -Average).Average
    $results += [pscustomobject]@{
        N = $n; Aggregate = [math]::Round($agg, 2); PerWorker = [math]::Round($per, 3)
        Min = [math]::Round(($rates | Measure-Object -Minimum).Minimum, 3)
        Max = [math]::Round(($rates | Measure-Object -Maximum).Maximum, 3)
        GamesDone = $done; Expected = $n * $Games; PeakRAM_GB = $peakGB
    }
    $results[-1] | Format-Table -AutoSize | Out-String | Write-Host

    # *** STOP AT THE KNEE. ***
    if ($results.Count -ge 2) {
        $prev = $results[-2].Aggregate
        $gain = if ($prev -gt 0) { ($agg - $prev) / $prev } else { 1 }
        if ($gain -lt $FlatThreshold) {
            Write-Host ("  FLAT: N={0} gained {1:P1} over N={2} (threshold {3:P0}). Stopping." -f `
                $n, $gain, $results[-2].N, $FlatThreshold) -ForegroundColor Yellow
            break
        }
    }
}
Write-Host "`n=== KNEE SWEEP ===" -ForegroundColor Green
$base = ($results | Where-Object { $_.N -eq $workerList[0] }).PerWorker
$results | ForEach-Object {
    $_ | Add-Member -NotePropertyName Efficiency -NotePropertyValue ([math]::Round($_.PerWorker / $base, 3)) -PassThru
} | Format-Table N, Aggregate, PerWorker, Efficiency, Min, Max, GamesDone, Expected, PeakRAM_GB -AutoSize
