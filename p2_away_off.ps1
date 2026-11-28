# Paper 2: switch unattended mode off (run this when you are back, or to stop the run for good).
#   - removes the watchdog task, so nothing restarts by itself;
#   - writes p2_results\AWAY_OFF, so a stray launcher exits at once;
#   - with -StopNow it also adds STOP to jobs_p2.txt: the queue ends after the job that is running now.
#   powershell -ExecutionPolicy Bypass -File ".\p2_away_off.ps1"
param([switch]$StopNow)
$here = $PSScriptRoot; $root = Split-Path -Parent $here; $res = "$here\p2_results"
New-Item -ItemType Directory -Force -Path $res | Out-Null
try { Unregister-ScheduledTask -TaskName "P2Watchdog" -Confirm:$false -ErrorAction Stop; Write-Host "watchdog task removed" }
catch { & schtasks /Delete /F /TN "P2Watchdog" | Out-Null; Write-Host "watchdog task removed (or was not there)" }
Set-Content -Path "$res\AWAY_OFF" -Value "unattended mode switched off $(Get-Date)"
if ($StopNow) { Add-Content -Path "$here\jobs_p2.txt" -Value "STOP"; Write-Host "STOP added: the queue ends after the current job." }
else { Write-Host "The queue that is running now keeps going until its jobs are done. Use -StopNow to end it after the current job." }
