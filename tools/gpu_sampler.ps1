# WHO is using the GPU while a run is live, and is the run's memory being pushed into system RAM?
# Every -EverySec while -WatchPid lives: one flushed line per sample -- the GPU's used memory, SM clock, power and
# utilisation, then the top processes by dedicated GPU memory, each with its SHARED GPU memory (on Windows the driver
# moves a process's allocations into system RAM under VRAM pressure instead of failing them, and every GPU call then
# crawls over PCIe: a run whose shared usage climbs is being starved by whoever holds the dedicated memory).
#   powershell -File tools\gpu_sampler.ps1 -WatchPid 1234 -Out logs\gpu_sampler.tsv
param([int]$WatchPid, [string]$Out, [int]$EverySec = 60, [int]$Top = 5)
if (-not (Test-Path $Out)) {
    "time`tgpu_used_mib`tsm_mhz`tpower_w`tutil_pct`ttop_by_dedicated (name:pid:dedicated_mib/shared_mib)" |
        Out-File -FilePath $Out -Encoding utf8
}
while (Get-Process -Id $WatchPid -ErrorAction SilentlyContinue) {
    $line = Get-Date -Format 'MM-dd HH:mm:ss'
    try {
        $g = ((& nvidia-smi --query-gpu=memory.used,clocks.sm,power.draw,utilization.gpu --format=csv,noheader,nounits) |
              Out-String).Trim() -split ',\s*'
        $line += "`t$($g[0])`t$($g[1])`t$($g[2])`t$($g[3])"
        $c = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage', '\GPU Process Memory(*)\Shared Usage' -ErrorAction Stop).CounterSamples
        $by = @{}
        foreach ($s in $c) {
            if ($s.InstanceName -match 'pid_(\d+)_') {
                $p = [int]$matches[1]
                if (-not $by.ContainsKey($p)) { $by[$p] = @(0.0, 0.0) }
                if ($s.Path -match 'dedicated') { $by[$p][0] += $s.CookedValue } else { $by[$p][1] += $s.CookedValue }
            }
        }
        $tops = $by.GetEnumerator() | Sort-Object { $_.Value[0] } -Descending | Select-Object -First $Top | ForEach-Object {
            $n = (Get-Process -Id $_.Key -ErrorAction SilentlyContinue).ProcessName
            "${n}:$($_.Key):$([int]($_.Value[0] / 1MB))/$([int]($_.Value[1] / 1MB))"
        }
        $line += "`t" + ($tops -join ' ')
    } catch {
        $line += "`tERROR $($_.Exception.Message)"
    }
    $line | Out-File -FilePath $Out -Append -Encoding utf8
    Start-Sleep -Seconds $EverySec
}
