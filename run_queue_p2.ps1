# Paper 2 v2 MAIN QUEUE (dynamic runner; same rules as paper 1's run_queue3.ps1, own job file and results folder).
# Normally started by run_p2_away.ps1 (which runs the smoke test first). It can also be started by hand.
# Before EVERY job it re-reads jobs_p2.txt, so jobs can be added, reordered or skipped by editing that file; no restart.
#   jobs_p2.txt line:   name | script.py | --arg1 value1 --arg2 value2        ('#' lines are comments)
#   In the args, {RES} is replaced by the results folder and {HERE} by the safety_drift folder.
#   A job runs if p2_results\<name>.json does not exist and p2_results\<name>.fails is below 3.
#   A failed stream job is retried and RESUMES from its saved checkpoints. To retry after 3 failures: write 0 into
#   p2_results\<name>.fails. To end the queue: add a line STOP. When nothing is runnable it waits 10 minutes.
#   Progress: p2_results\STATUS.md (rewritten after every job) and
#   p2_results\queue_log.txt (one line per finished or failed job, with minutes).
# Unattended-run safety (added for the 100-hour run):
#   - only one copy can run (named mutex), so the watchdog can call the launcher as often as it likes;
#   - Windows is asked not to sleep while the queue is alive;
#   - if the drive has less than 6 GB free, no new job is started (it re-checks every 10 minutes);
#   - every job writes p2_results\heartbeat.txt at least every 30 s of logging (used by p2_watchdog.ps1).
#   powershell -ExecutionPolicy Bypass -File ".\run_queue_p2.ps1"
$ErrorActionPreference = "Continue"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"; $env:PYTHONWARNINGS = "ignore"; $env:PYTHONUNBUFFERED = "1"
$here = $PSScriptRoot; $root = Split-Path -Parent $here; $py = if ($env:P2_PYTHON) { $env:P2_PYTHON } else { "$root\.venv\Scripts\python.exe" }
$res = "$here\p2_results"; $jobs = "$here\jobs_p2.txt"
New-Item -ItemType Directory -Force -Path $res | Out-Null
$env:P2_HEARTBEAT = "$res\heartbeat.txt"
$minFreeGB = 6

# --- single instance ---
$script:p2mutex = New-Object System.Threading.Mutex($false, "P2Queue")
$got = $false
try { $got = $script:p2mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $got = $true }
if (-not $got) { Write-Host "The paper-2 queue is already running in another window; nothing to do."; exit 0 }

# --- a click in the console window must not freeze the run (switch QuickEdit selection off) ---
try {
    Add-Type -Namespace P2 -Name Con -MemberDefinition '[DllImport("kernel32.dll")] public static extern System.IntPtr GetStdHandle(int n); [DllImport("kernel32.dll")] public static extern bool GetConsoleMode(System.IntPtr h, out uint mode); [DllImport("kernel32.dll")] public static extern bool SetConsoleMode(System.IntPtr h, uint mode);' -ErrorAction Stop
    $p2h = [P2.Con]::GetStdHandle(-10); [uint32]$p2m = 0
    if ([P2.Con]::GetConsoleMode($p2h, [ref]$p2m)) { [void][P2.Con]::SetConsoleMode($p2h, [uint32](($p2m -band -65) -bor 128)) }
} catch { }

# --- keep Windows awake while this process lives ---
try {
    Add-Type -Namespace P2 -Name Awake -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);' -ErrorAction Stop
    [void][P2.Awake]::SetThreadExecutionState([uint32]2147483649)     # ES_CONTINUOUS + ES_SYSTEM_REQUIRED
} catch { Write-Host "note: could not set the keep-awake flag ($($_.Exception.Message)); rely on the power settings" }

function FreeGB {
    try { return [math]::Round((Get-PSDrive -Name $here.Substring(0, 1)).Free / 1GB, 1) } catch { return 999 }
}
function Busy {
    @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
        $_.CommandLine -like "*edit_bench*.py*" -or $_.CommandLine -like "*safety_stream*.py*" -or $_.CommandLine -like "*judge2.py*" -or $_.CommandLine -like "*safety_smoke*.py*" }).Count -gt 0
}
function ReadJobs {
    $list = @()
    foreach ($line in @(Get-Content $jobs | ForEach-Object { $_.Trim() })) {
        if ($line -eq "" -or $line.StartsWith("#") -or $line -eq "STOP") { continue }
        $p = $line.Split("|")
        if ($p.Count -lt 3) { continue }
        $name = $p[0].Trim()
        $fails = 0
        if (Test-Path "$res\$name.fails") {
            try { $fails = [int]((Get-Content "$res\$name.fails" | Select-Object -First 1).Trim()) } catch { $fails = 0 }
        }
        $jargs = @($p[2].Trim().Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries) | ForEach-Object { $_.Replace("{RES}", $res).Replace("{HERE}", $here) })
        $list += @{ name = $name; py = $p[1].Trim(); args = $jargs; fails = $fails; done = (Test-Path "$res\$name.json") }
    }
    return $list
}
function WriteStatus($list, $current) {
    $nDone = @($list | Where-Object { $_.done }).Count
    $nFail = @($list | Where-Object { (-not $_.done) -and ($_.fails -ge 3) }).Count
    $lines = @("# Paper 2 queue status", "", "Updated: $(Get-Date -Format 'yyyy-MM-dd HH:mm')", "Running now: $current",
               "Jobs: $nDone done, $nFail given up, $($list.Count - $nDone - $nFail) to go. Free disk: $(FreeGB) GB.", "", "| job | state |", "|---|---|")
    foreach ($j in $list) {
        $state = "pending"
        if ($j.done) { $state = "DONE" } elseif ($j.fails -ge 3) { $state = "FAILED 3 times - skipped (see $($j.name).log)" } elseif ($j.fails -gt 0) { $state = "failed $($j.fails)x, will retry" }
        $lines += "| $($j.name) | $state |"
    }
    Set-Content -Path "$res\STATUS.md" -Value $lines -Encoding UTF8
}

Write-Host "Waiting until no other experiment is using the GPU (checks every 2 min)..."
$idle = 0
while ($idle -lt 2) {
    if (Busy) { $idle = 0 } else { $idle++ }
    if ($idle -lt 2) { Start-Sleep -Seconds 120 }
}
Write-Host "GPU free. Starting the paper-2 queue at $(Get-Date)"
Add-Content -Path "$res\queue_log.txt" -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm') queue started (free disk $(FreeGB) GB)"

while ($true) {
    $raw = @(Get-Content $jobs | ForEach-Object { $_.Trim() })
    $list = ReadJobs
    if ($raw -contains "STOP") { Write-Host "STOP found in jobs_p2.txt"; WriteStatus $list "stopped (STOP line)"; break }
    $next = $null
    foreach ($j in $list) { if ((-not $j.done) -and ($j.fails -lt 3)) { $next = $j; break } }
    if (-not $next) {
        WriteStatus $list "nothing runnable (waiting; add STOP to end)"
        Write-Host "No runnable jobs in jobs_p2.txt at $(Get-Date); checking again in 10 min (add STOP to end the queue)"
        Start-Sleep -Seconds 600
        continue
    }
    $free = FreeGB
    if ($free -lt $minFreeGB) {
        WriteStatus $list "PAUSED: only $free GB free on the drive (needs $minFreeGB GB). Free some space; the queue re-checks every 10 min."
        Write-Host "!!! Only $free GB free; not starting $($next.name). Re-checking in 10 min."
        Start-Sleep -Seconds 600
        continue
    }
    WriteStatus $list "$($next.name) (attempt $($next.fails + 1), started $(Get-Date -Format 'yyyy-MM-dd HH:mm'))"
    $out = "$res\$($next.name).json"
    Write-Host "=== $($next.name) (attempt $($next.fails + 1)) === $(Get-Date)"
    $append = @{}; if ($next.fails -gt 0) { $append = @{Append = $true} }
    $jargs = $next.args; $jscript = "$here\$($next.py)"; $logf = "$res\$($next.name).log"
    $t0 = Get-Date
    Set-Content -Path "$res\heartbeat.txt" -Value (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')
    & $py $jscript @jargs --out $out 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $logf @append
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    if (-not (Test-Path $out)) {
        Set-Content -Path "$res\$($next.name).fails" -Value ($next.fails + 1)
        Add-Content -Path "$res\queue_log.txt" -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm') FAILED $($next.name) attempt $($next.fails + 1) after $mins min"
        Write-Host "!!! $($next.name) failed (attempt $($next.fails + 1) of 3); see its .log"
        Start-Sleep -Seconds 60
    } else {
        Add-Content -Path "$res\queue_log.txt" -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm') done $($next.name) in $mins min (free disk $(FreeGB) GB)"
    }
}
WriteStatus (ReadJobs) "queue ended $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
Write-Host "PAPER-2 QUEUE ENDED at $(Get-Date). Results in $res"
