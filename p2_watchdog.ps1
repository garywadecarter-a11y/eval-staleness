# Paper 2 WATCHDOG. Run by Windows Task Scheduler every 15 minutes and at log-on (registered by p2_prepare_away.ps1).
#   1. If paper 2 is not running (after a reboot, a crash, a closed window), start run_p2_away.ps1 again.
#   2. If it is running but nothing has been written for 120 minutes, the current job is hung: kill its python
#      process. The queue then records one failure and retries the job, which resumes from its saved state.
# Switch it off: create the file p2_results\AWAY_OFF (or run p2_away_off.ps1). Log: p2_results\watchdog_log.txt
$ErrorActionPreference = "Continue"
$here = $PSScriptRoot; $root = Split-Path -Parent $here; $res = "$here\p2_results"
New-Item -ItemType Directory -Force -Path $res | Out-Null
$wlog = "$res\watchdog_log.txt"
function Note($s) { Add-Content -Path $wlog -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm') $s" }
if (Test-Path "$res\AWAY_OFF") { exit 0 }
Set-Content -Path "$res\watchdog_beat.txt" -Value "watchdog last ran $(Get-Date -Format 'yyyy-MM-dd HH:mm')"

$m = New-Object System.Threading.Mutex($false, "P2Queue")
$free = $false
try { $free = $m.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $free = $true }
if ($free) {
    $m.ReleaseMutex(); $m.Dispose()
    Note "paper 2 was not running: starting run_p2_away.ps1"
    Start-Process -FilePath "powershell.exe" -WindowStyle Minimized -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$here\run_p2_away.ps1`"", "-Auto")
    exit 0
}
$m.Dispose()

# running: hang check
$stamps = @()
foreach ($f in @(Get-ChildItem -Path $res -File -ErrorAction SilentlyContinue)) { $stamps += $f.LastWriteTime }
if (Test-Path "$here\p2_smoke") { foreach ($f in @(Get-ChildItem -Path "$here\p2_smoke" -File -ErrorAction SilentlyContinue)) { $stamps += $f.LastWriteTime } }
if ($stamps.Count -eq 0) { exit 0 }
$newest = ($stamps | Sort-Object | Select-Object -Last 1)
$idleMin = [math]::Round(((Get-Date) - $newest).TotalMinutes)
if ($idleMin -ge 120) {
    $procs = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
        $_.CommandLine -like "*safety_stream2.py*" -or $_.CommandLine -like "*judge2.py*" -or $_.CommandLine -like "*analyze_p2.py*" -or
        $_.CommandLine -like "*followup_analysis.py*" -or $_.CommandLine -like "*selftest_p2.py*" -or $_.CommandLine -like "*count_dolly.py*" })
    if ($procs.Count -gt 0) {
        foreach ($p in $procs) { Note "no output for $idleMin min: killing hung python process $($p.ProcessId)"; Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
    } else { Note "no output for $idleMin min but no paper-2 python process found (queue idle or waiting)" }
}
