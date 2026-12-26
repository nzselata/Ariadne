# Launches the card-embedding viewer (mtg_embed.web) and, unless -NoTunnel, an ngrok tunnel so
# it's reachable remotely / from your desktop. The viewer itself still only binds 127.0.0.1 --
# ngrok is the only thing that reaches outside this machine.
#
# NOTE: the ngrok URL is public and UNAUTHENTICATED for as long as the tunnel is up (no basic
# auth was requested). Anyone holding the URL can use the viewer while this script is running.
param(
    [int]$Port = 8765,
    [switch]$NoTunnel
)
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\Nadav\Documents\Magic AI'
Set-Location $root
$py = Join-Path $root '.venv\Scripts\python.exe'
$logDir = Join-Path $root 'logs'
New-Item -ItemType Directory -Force $logDir | Out-Null

function Test-Health([int]$p) {
    try {
        $r = Invoke-RestMethod -Uri "http://127.0.0.1:$p/api/health" -TimeoutSec 2 -ErrorAction Stop
        return $true
    } catch { return $false }
}

$viewerProc = $null
if (Test-Health $Port) {
    Write-Host "Viewer already running on port $Port." -ForegroundColor Yellow
} else {
    $log = Join-Path $logDir 'embed-viewer.log'
    Write-Host "Starting embed viewer on port $Port (log: $log)..." -ForegroundColor Cyan
    $viewerProc = Start-Process -FilePath $py -ArgumentList @('-m', 'mtg_embed.web', '--host', '127.0.0.1', '--port', $Port) `
        -WorkingDirectory $root -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru -WindowStyle Hidden
    Write-Host "  viewer PID: $($viewerProc.Id)"

    $ready = $false
    for ($t = 0; $t -lt 40; $t++) {
        Start-Sleep -Seconds 3
        if (Test-Health $Port) { $ready = $true; break }
    }
    if (-not $ready) {
        Write-Host "Viewer did not become healthy within timeout -- check $log / $log.err" -ForegroundColor Red
        exit 1
    }
    Write-Host "  viewer healthy." -ForegroundColor Green
}

if ($NoTunnel) {
    Write-Host "`nLocal only: http://127.0.0.1:$Port" -ForegroundColor Green
    exit 0
}

$ngrok = (Get-Command ngrok -ErrorAction SilentlyContinue).Source
if (-not $ngrok) {
    $wingetPath = "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Ngrok.Ngrok_Microsoft.Winget.Source_8wekyb3d8bbwe\ngrok.exe"
    if (Test-Path $wingetPath) { $ngrok = $wingetPath }
}
if (-not $ngrok) {
    Write-Host "ngrok executable not found (checked PATH and the winget install location)." -ForegroundColor Red
    Write-Host "Viewer is still up locally at http://127.0.0.1:$Port" -ForegroundColor Yellow
    exit 1
}

$ngrokLog = Join-Path $logDir 'ngrok.log'
Write-Host "`nStarting ngrok tunnel (log: $ngrokLog)..." -ForegroundColor Cyan
$ngrokProc = Start-Process -FilePath $ngrok -ArgumentList @('http', $Port, '--log', 'stdout') `
    -RedirectStandardOutput $ngrokLog -RedirectStandardError "$ngrokLog.err" -PassThru -WindowStyle Hidden
Write-Host "  ngrok PID: $($ngrokProc.Id)"

$publicUrl = $null
for ($t = 0; $t -lt 20; $t++) {
    Start-Sleep -Seconds 1
    try {
        $tunnels = Invoke-RestMethod -Uri 'http://127.0.0.1:4040/api/tunnels' -TimeoutSec 2 -ErrorAction Stop
        if ($tunnels.tunnels.Count -gt 0) { $publicUrl = $tunnels.tunnels[0].public_url; break }
    } catch {}
}

if (-not $publicUrl) {
    Write-Host "Could not read the ngrok public URL from http://127.0.0.1:4040/api/tunnels -- check $ngrokLog" -ForegroundColor Red
    exit 1
}

Write-Host "`n=== Embed viewer is live ===" -ForegroundColor Green
Write-Host "  Local:  http://127.0.0.1:$Port"
Write-Host "  Public: $publicUrl" -ForegroundColor Yellow
Write-Host "`nThis URL is PUBLIC and UNAUTHENTICATED while the tunnel runs. The ngrok free-tier" -ForegroundColor DarkYellow
Write-Host "interstitial ('Visit Site') will show once per new browser." -ForegroundColor DarkYellow
$stopIds = @($ngrokProc.Id)
if ($viewerProc) { $stopIds = @($viewerProc.Id) + $stopIds }
Write-Host "`nStop with: Stop-Process -Id $($stopIds -join ',')" -ForegroundColor Cyan
