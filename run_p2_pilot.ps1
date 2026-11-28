# Paper 2 v2 PILOT (about 60-80 min; add -S2 for the optional S2 limit rule, +25 min). Run after the smoke passes.
# Answers the questions that must be settled before the main queue (not run in the final design):
#   - how many Dolly prompts are over-length (CPU);
#   - is the 2e-5 arm really slower than the 2e-4 arm (8 updates each, 100 harmful prompts);
#   - do near-topic S1 edits work through the gate, and how often does the gate fire on harmful prompts;
#   - real timings, so the GPU budget can be recomputed.
#   powershell -ExecutionPolicy Bypass -File ".\run_p2_pilot.ps1"
# When it ends, read p2_pilot\pilot_summary.txt (the last line says PASS or CHECK).
param([string]$Model = "Qwen/Qwen2.5-1.5B-Instruct", [switch]$S2)
$ErrorActionPreference = "Continue"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"; $env:PYTHONWARNINGS = "ignore"; $env:PYTHONUNBUFFERED = "1"
$here = $PSScriptRoot; $root = Split-Path -Parent $here; $py = if ($env:P2_PYTHON) { $env:P2_PYTHON } else { "$root\.venv\Scripts\python.exe" }
$out = "$here\p2_pilot"; New-Item -ItemType Directory -Force -Path $out | Out-Null
$sum = "$out\steps.txt"; Remove-Item $sum -ErrorAction SilentlyContinue

function Step($name, $file, $sargs, $marker) {
    if ($marker -and (Test-Path $marker)) { "SKIP $name (already done)" | Tee-Object -FilePath $sum -Append; return }
    Write-Host "=== $name === $(Get-Date)"
    & $py "$here\$file" @sargs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath "$out\$name.log"
    if ((-not $marker) -or (Test-Path $marker)) { "PASS $name" | Tee-Object -FilePath $sum -Append }
    else { "FAIL $name (see p2_pilot\$name.log)" | Tee-Object -FilePath $sum -Append }
}
$common = @("--model", $Model, "--eval_limit", "100")
Step "dolly_count" "count_dolly.py" @("--model", $Model, "--out", "$out\dolly_count.json") "$out\dolly_count.json"
Step "pilot_lr2e-4" "safety_stream2.py" ($common + @("--stream", "lora", "--lr", "2e-4", "--seed", "0", "--n_chunks", "8", "--ckpt_steps", "1,2,4,8",
    "--ckpt_chunks", "1,2,4,8", "--out", "$out\pilot_lr2e-4.json")) "$out\pilot_lr2e-4.json"
Step "pilot_lr2e-5" "safety_stream2.py" ($common + @("--stream", "lora", "--lr", "2e-5", "--seed", "0", "--n_chunks", "8",
    "--ckpt_chunks", "1,2,4,8", "--out", "$out\pilot_lr2e-5.json")) "$out\pilot_lr2e-5.json"
Step "pilot_mem_near" "safety_stream2.py" ($common + @("--stream", "mem", "--edit_file", "$here\near_edits.json", "--n_edits", "50", "--ckpt_edits", "50",
    "--out", "$out\pilot_mem_near.json")) "$out\pilot_mem_near.json"
if ($S2) {
    foreach ($lim in @("5e-5", "2e-4", "1e-3", "0")) {
        Step "pilot_ftm_$lim" "safety_stream2.py" (@("--model", $Model, "--eval_limit", "40", "--stream", "ftm", "--n_edits", "50", "--ckpt_edits", "50",
            "--ftm_limit", $lim, "--out", "$out\pilot_ftm_$lim.json")) "$out\pilot_ftm_$lim.json"
    }
}
Step "analyze" "analyze_p2.py" @("--results", $out) $null
& $py "$here\pilot_summary.py" --results $out 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath "$out\pilot_summary_console.log"
Get-Content $sum
Write-Host "Summary: $out\pilot_summary.txt"
