# Generate oracle-imitation draft datasets for every training set (all core sets except the M20
# holdout), via tools/build_draft_dataset.py (pure simulation from Forge's per-set draft rankings --
# no bridge, no games). Each record is tagged with its set_code so the multi-set trainers can pick
# the right per-set universe / format context.
param(
    [int]$Pods = 300
)
$ErrorActionPreference = 'Stop'
$root = 'C:\Users\Nadav\Documents\Magic AI'
Set-Location $root
$py = Join-Path $root '.venv\Scripts\python.exe'

# set_code -> optional explicit edition name (only ORI departs from the "Magic 20XX" convention).
$sets = @(
    @{ code = 'M10' }, @{ code = 'M11' }, @{ code = 'M12' }, @{ code = 'M13' },
    @{ code = 'M14' }, @{ code = 'M15' }, @{ code = 'ORI'; edition = 'Magic Origins' },
    @{ code = 'M19' }, @{ code = 'M21' }
)

foreach ($s in $sets) {
    $code = $s.code
    Write-Host "=== oracle data: $code ($Pods pods) ===" -ForegroundColor Cyan
    $args = @('-m', 'tools.build_draft_dataset', '--set-code', $code, '--pods', $Pods)
    if ($s.edition) { $args += @('--edition-name', $s.edition) }
    & $py @args
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED on $code (exit $LASTEXITCODE)" -ForegroundColor Red; exit 1 }
}
Write-Host "All oracle datasets generated." -ForegroundColor Green
