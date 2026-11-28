# Paper 2: ONE COMMAND before leaving. It
#   1. stops Windows from sleeping or hibernating on mains power, and makes closing the lid do nothing on mains power;
#   2. registers the watchdog (Task Scheduler task "P2Watchdog": every 15 minutes and at log-on) that restarts the
#      run after a reboot or crash and kills a job that has been silent for 2 hours;
#   3. starts the run in this window: preflight -> smoke test (30-45 min) -> the whole queue (jobs_p2.txt).
# Leave this window open. When you are back: p2_away_off.ps1 removes the watchdog and restores nothing else
# (the power settings stay; change them in Settings > System > Power if you want sleep back).
#   powershell -ExecutionPolicy Bypass -File ".\p2_prepare_away.ps1"
param([switch]$NoStart)
$ErrorActionPreference = "Continue"
$here = $PSScriptRoot; $root = Split-Path -Parent $here; $res = "$here\p2_results"
New-Item -ItemType Directory -Force -Path $res | Out-Null
if (Test-Path "$res\AWAY_OFF") { Remove-Item "$res\AWAY_OFF" -Force }

Write-Host "1/3 power settings (mains power): never sleep, never hibernate, lid close = do nothing"
& powercfg /change standby-timeout-ac 0
& powercfg /change hibernate-timeout-ac 0
& powercfg /change monitor-timeout-ac 10
& powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
& powercfg /setactive SCHEME_CURRENT

Write-Host "2/3 registering the watchdog task (P2Watchdog)"
$ok = $false
try {
    $arg = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$here\p2_watchdog.ps1`""
    $act = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arg
    $t1 = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(15) -RepetitionInterval (New-TimeSpan -Minutes 15) -RepetitionDuration (New-TimeSpan -Days 21)
    $t2 = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
    $set = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 10)
    Register-ScheduledTask -TaskName "P2Watchdog" -Action $act -Trigger @($t1, $t2) -Settings $set -Description "Restarts the paper-2 experiment queue if it stops" -Force -ErrorAction Stop | Out-Null
    $ok = $true
} catch { Write-Host "   first attempt failed: $($_.Exception.Message)" }
if (-not $ok) {
    try {                                      # fallback without the log-on trigger (needs no extra rights)
        & schtasks /Create /F /SC MINUTE /MO 15 /TN "P2Watchdog" /TR "powershell.exe -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File \`"$here\p2_watchdog.ps1\`"" | Out-Null
        if ($LASTEXITCODE -eq 0) { $ok = $true }
    } catch {}
}
if ($ok) { Write-Host "   watchdog registered." } else { Write-Host "   WARNING: the watchdog could NOT be registered. The run still starts, but it will not restart itself after a reboot." }
Add-Content -Path "$res\away_log.txt" -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm') prepare_away: watchdog registered = $ok"

Write-Host ""
Write-Host "Do these by hand (10 seconds each):"
Write-Host "   - Settings > Windows Update > Pause updates (pick the longest option), so Windows does not reboot mid-run."
Write-Host "   - Keep the laptop plugged in, on a hard surface, and leave any remote-monitoring tool you use running."
Write-Host ""
if ($NoStart) { Write-Host "Not starting the run (-NoStart). The watchdog will start it within 15 minutes."; exit 0 }
Write-Host "3/3 starting the run in this window. Leave it open."
& "$here\run_p2_away.ps1"
