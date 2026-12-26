# Is 8 workers really equal to 12, or did one run flatter one of them?
#
# The knee sweep measured each worker count ONCE. Repeat runs of the same config spread about as
# widely as the 8-vs-12 difference being argued about. One run per arm cannot separate them.
#
# *** ALTERNATE THE ARMS, DO NOT BLOCK THEM. *** A cold JVM is several times slower than a warm one and the
# fleet keeps warming across a session, so running 8,8,8 then 12,12,12 would hand the second arm a
# hotter machine and call it a win. Alternating shares any drift equally between them.
param(
    [int]$Repeats   = 3,
    [int[]]$Arms    = @(8, 12),
    [int]$Sims      = 3,
    [int]$Decisions = 40
)
$ErrorActionPreference = 'Continue'
Set-Location 'C:\Users\Nadav\Documents\Magic AI'
for ($r = 1; $r -le $Repeats; $r++) {
    foreach ($w in $Arms) {
        Write-Host "=== rep $r  workers=$w ===" -ForegroundColor Cyan
        & .\tools\bench_contention.ps1 -Workers $w -Sims $Sims -Decisions $Decisions `
            -Out "data/bench/ab_w${w}_r$r.jsonl" | Out-Null
    }
}
Write-Host "A/B repeats done" -ForegroundColor Green
