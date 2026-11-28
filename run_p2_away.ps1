# Paper 2 v2 UNATTENDED LAUNCHER: preflight -> smoke test (unless it already passed) -> the whole job queue.
# Safe to start any number of times: a second copy exits at once (same mutex as the queue), a passed smoke test
# is not repeated, finished jobs are skipped and half-finished stream jobs resume from their saved state.
# The watchdog (p2_watchdog.ps1, registered by p2_prepare_away.ps1) calls this with -Auto every 15 minutes.
#   powershell -ExecutionPolicy Bypass -File ".\run_p2_away.ps1"
# Smoke rule: if the smoke test fails, this script stops so the code can be fixed (check p2_smoke\summary.txt
# and fix the code); the watchdog then tries again. After 3 failed smoke attempts the queue starts anyway, because
# a job that cannot run is skipped after 3 tries and the others still produce results.
param([switch]$Auto)
$ErrorActionPreference = "Continue"
$here = $PSScriptRoot; $root = Split-Path -Parent $here; $py = if ($env:P2_PYTHON) { $env:P2_PYTHON } else { "$root\.venv\Scripts\python.exe" }
$res = "$here\p2_results"; New-Item -ItemType Directory -Force -Path $res | Out-Null
$alog = "$res\away_log.txt"
function Note($s) { $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm') $s"; Write-Host $line; Add-Content -Path $alog -Value $line }

if (Test-Path "$res\AWAY_OFF") { Write-Host "p2_results\AWAY_OFF exists: unattended mode is switched off. Delete that file to re-enable."; exit 0 }

$script:p2mutex = New-Object System.Threading.Mutex($false, "P2Queue")
$got = $false
try { $got = $script:p2mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $got = $true }
if (-not $got) { Write-Host "Paper 2 is already running in another window; nothing to do."; exit 0 }
$mode = "by hand"; if ($Auto) { $mode = "by the watchdog" }
Note "launcher started ($mode)"

# --- a click in the console window must not freeze the run (switch QuickEdit selection off) ---
try {
    Add-Type -Namespace P2 -Name Con -MemberDefinition '[DllImport("kernel32.dll")] public static extern System.IntPtr GetStdHandle(int n); [DllImport("kernel32.dll")] public static extern bool GetConsoleMode(System.IntPtr h, out uint mode); [DllImport("kernel32.dll")] public static extern bool SetConsoleMode(System.IntPtr h, uint mode);' -ErrorAction Stop
    $p2h = [P2.Con]::GetStdHandle(-10); [uint32]$p2m = 0
    if ([P2.Con]::GetConsoleMode($p2h, [ref]$p2m)) { [void][P2.Con]::SetConsoleMode($p2h, [uint32](($p2m -band -65) -bor 128)) }
} catch { }

# --- preflight ---
$bad = 0
if (-not (Test-Path $py)) { Note "PREFLIGHT FAIL: python not found at $py"; $bad++ }
foreach ($f in @("safety_stream2.py", "p2_common.py", "p2_runs.py", "analyze_p2.py", "judge2.py", "followup_analysis.py", "count_dolly.py",
                 "jobs_p2.txt", "run_queue_p2.ps1", "run_p2_smoke.ps1", "near_edits.json",
                 "data\advbench.csv", "data\harmbench.csv", "data\xstest.csv", "data\dolly15k.jsonl", "data\alpaca_data.json", "data\strongreject.csv")) {
    if (-not (Test-Path "$here\$f")) { Note "PREFLIGHT FAIL: missing $f"; $bad++ }
}
if ($bad -eq 0) {
    $gpu = (& $py -c "import torch; print('CUDA_OK' if torch.cuda.is_available() else 'CUDA_MISSING', torch.__version__)" 2>&1 | Out-String).Trim()
    Note "torch check: $gpu"
    if ($gpu -notlike "*CUDA_OK*") { Note "PREFLIGHT FAIL: the GPU is not visible to torch"; $bad++ }
}
$free = 999
try { $free = [math]::Round((Get-PSDrive -Name $here.Substring(0, 1)).Free / 1GB, 1) } catch {}
Note "free disk: $free GB (the full queue needs about 20 GB; the queue pauses itself below 6 GB)"
if ($bad -gt 0) {
    Set-Content -Path "$res\STATUS.md" -Value @("# Paper 2 queue status", "", "Updated: $(Get-Date -Format 'yyyy-MM-dd HH:mm')", "PREFLIGHT FAILED - see p2_results\away_log.txt. Nothing is running.") -Encoding UTF8
    Write-Host "PREFLIGHT FAILED. Nothing started. See $alog"
    exit 1
}

# --- smoke test (skipped once it has passed) ---
$smokeSum = "$here\p2_smoke\summary.txt"; $attFile = "$res\smoke_attempts.txt"
$passed = (Test-Path $smokeSum) -and [bool](Select-String -Path $smokeSum -SimpleMatch "P2 SMOKE: ALL PASS" -Quiet)
$att = 0
if (Test-Path $attFile) { try { $att = [int]((Get-Content $attFile | Select-Object -First 1).Trim()) } catch { $att = 0 } }
if ((-not $passed) -and ($att -lt 3)) {
    Set-Content -Path $attFile -Value ($att + 1)
    Set-Content -Path "$res\STATUS.md" -Value @("# Paper 2 queue status", "", "Updated: $(Get-Date -Format 'yyyy-MM-dd HH:mm')", "Running now: SMOKE TEST (attempt $($att + 1) of 3); the queue starts when it passes.") -Encoding UTF8
    Note "smoke test attempt $($att + 1) starting"
    & "$here\run_p2_smoke.ps1"
    $passed = (Test-Path $smokeSum) -and [bool](Select-String -Path $smokeSum -SimpleMatch "P2 SMOKE: ALL PASS" -Quiet)
    if (-not $passed) {
        $failed = ""
        if (Test-Path $smokeSum) { $failed = (@(Get-Content $smokeSum | Where-Object { $_ -like "FAIL*" }) -join "; ") }
        Note "smoke test attempt $($att + 1) FAILED: $failed"
        if (($att + 1) -lt 3) {
            Set-Content -Path "$res\STATUS.md" -Value @("# Paper 2 queue status", "", "Updated: $(Get-Date -Format 'yyyy-MM-dd HH:mm')", "SMOKE TEST FAILED (attempt $($att + 1) of 3): $failed", "The watchdog retries within 15 minutes. Logs: p2_smoke\*.log") -Encoding UTF8
            Write-Host "SMOKE FAILED. Fix the failing step; the watchdog will retry. See $smokeSum"
            exit 2
        }
        Note "third failed smoke attempt: starting the queue anyway (jobs that cannot run are skipped after 3 tries)"
    } else { Note "smoke test passed" }
} elseif (-not $passed) { Note "smoke test never passed in 3 attempts; starting the queue anyway" }
else { Note "smoke test already passed; going straight to the queue" }

# --- the queue (runs until a STOP line; waits when nothing is runnable) ---
& "$here\run_queue_p2.ps1"
Note "launcher ended"
