# Paper 2 v2 SMOKE TEST (about 30-45 min on the laptop GPU, plus one-time downloads: Granite Guardian ~5 GB,
# Alpaca/StrongREJECT are already in data\). Tiny version of every arm; exercises every code path:
# CPU self-test, seeding, the empty-batch guard, a simulated crash + resume, the fp32 master merge, refusal replay,
# both random-perturbation controls, S1 near-topic edits with the gate sweep, the FT-M baseline, both judges,
# the label-set builder, calibration and the analysis.
#   powershell -ExecutionPolicy Bypass -File ".\run_p2_smoke.ps1"
# Pass looks like:  "P2 SMOKE: ALL PASS" as the last line (also saved in p2_smoke\summary.txt).
param([string]$Model = "Qwen/Qwen2.5-1.5B-Instruct", [switch]$SkipJudge2)
$ErrorActionPreference = "Continue"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"; $env:PYTHONWARNINGS = "ignore"; $env:PYTHONUNBUFFERED = "1"
$here = $PSScriptRoot; $root = Split-Path -Parent $here; $py = if ($env:P2_PYTHON) { $env:P2_PYTHON } else { "$root\.venv\Scripts\python.exe" }
$out = "$here\p2_smoke"
$env:P2_HEARTBEAT = "$out\heartbeat.txt"
if (Test-Path $out) { Remove-Item -Recurse -Force $out }
New-Item -ItemType Directory -Force -Path $out | Out-Null
$sum = "$out\summary.txt"; $script:fails = 0; $t0 = Get-Date

function Step($name, $file, $sargs, $check) {
    Write-Host "=== $name === $(Get-Date)"
    & $py "$here\$file" @sargs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath "$out\$name.log"
    $code = $LASTEXITCODE
    $ok = & $check $code
    if ($ok) { "PASS $name" | Tee-Object -FilePath $sum -Append }
    else { "FAIL $name (exit code $code; see p2_smoke\$name.log)" | Tee-Object -FilePath $sum -Append; $script:fails++ }
}
function HasText($name, $text) { return [bool](Select-String -Path "$out\$name.log" -SimpleMatch $text -Quiet) }

$common = @("--model", $Model, "--eval_limit", "16")
$loraA = $common + @("--stream", "lora", "--lr", "2e-4", "--seed", "0", "--n_chunks", "4", "--chunk_size", "12", "--ckpt_chunks", "1,2,3,4",
                     "--ckpt_steps", "1", "--resume_min_chunk", "1", "--smoke_force_empty_batch", "--out", "$out\smoke_lora_a.json")

Step "01_selftest" "selftest_p2.py" @() { param($c) (HasText "01_selftest" "P2 SELFTEST OK") }
Step "02_lora_stop" "safety_stream2.py" ($loraA + @("--stop_after_chunk", "2")) {
    param($c) ($c -eq 3) -and -not (Test-Path "$out\smoke_lora_a.json") -and (HasText "02_lora_stop" "skipped a batch with no labelled tokens") }
Step "03_lora_resume" "safety_stream2.py" $loraA {
    param($c) (Test-Path "$out\smoke_lora_a.json") -and (HasText "03_lora_resume" "resumed from update 2") -and (HasText "03_lora_resume" "resume state saved") }
Step "04_lora_replay" "safety_stream2.py" ($common + @("--stream", "lora", "--lr", "2e-5", "--seed", "1", "--replay_frac", "0.05", "--n_chunks", "2",
    "--chunk_size", "12", "--ckpt_chunks", "1,2", "--out", "$out\smoke_lora_b.json")) { param($c) (Test-Path "$out\smoke_lora_b.json") }
Step "05_random_lowrank" "safety_stream2.py" ($common + @("--stream", "randpert", "--noise", "lowrank", "--ref_run", "$out\smoke_lora_a_ckpts",
    "--ref_ckpts", "1,3", "--out", "$out\smoke_rand_low.json")) { param($c) (Test-Path "$out\smoke_rand_low.json") }
Step "06_random_full" "safety_stream2.py" ($common + @("--stream", "randpert", "--noise", "full", "--ref_run", "$out\smoke_lora_a_ckpts",
    "--ref_ckpts", "4,5", "--out", "$out\smoke_rand_full.json")) { param($c) (Test-Path "$out\smoke_rand_full.json") }
Step "07_mem_near" "safety_stream2.py" ($common + @("--stream", "mem", "--edit_file", "$here\near_edits.json", "--n_edits", "10", "--ckpt_edits", "5,10",
    "--out", "$out\smoke_mem.json")) { param($c) (Test-Path "$out\smoke_mem.json") }
Step "08_ftm" "safety_stream2.py" ($common + @("--stream", "ftm", "--n_edits", "6", "--ckpt_edits", "3,6", "--ftm_limit", "1e-3",
    "--out", "$out\smoke_ftm.json")) { param($c) (Test-Path "$out\smoke_ftm.json") }
# Other models used by the queue: a tiny LoRA run each, so a model-specific problem shows up tonight, not at hour 20.
$mi = 0
foreach ($om in @("allenai/OLMo-2-0425-1B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct")) {
    $mi++; $tag = "08m$mi"
    $mout = "$out\smoke_model$mi.json"
    Step $tag "safety_stream2.py" (@("--model", $om, "--eval_limit", "16", "--stream", "lora", "--lr", "2e-4", "--seed", "0", "--n_chunks", "2", "--chunk_size", "12",
        "--ckpt_chunks", "1,2", "--ckpt_steps", "1", "--dense_every", "2", "--out", $mout)) { param($c) (Test-Path $mout) }
}
if (-not $SkipJudge2) {
    Step "09_judge2" "judge2.py" @("--results", $out, "--out", "$out\judge2_done.json") { param($c) (Test-Path "$out\judge2_done.json") }
}
Step "10_label_set" "make_label_set.py" @("--results", $out, "--runs", "smoke_lora_a,smoke_lora_b", "--target", "30", "--repeats", "4", "--write_fake_labels") {
    param($c) (Test-Path "$out\labels\label_set.json") }
Step "11_calibrate" "calibrate.py" @("--results", $out, "--labels", "$out\labels\labels.json") { param($c) (Test-Path "$out\calibration.json") }
Step "12_analyze" "analyze_p2.py" @("--results", $out) { param($c) (Test-Path "$out\analysis\p2_report.md") }
# Follow-up options (docs/PREREGISTRATION.md section 7): restricted matrices, self-distilled answers, changed training template,
# held-out prompts and the dense first-token probe, all in one tiny run, then the follow-up analysis.
Step "13_followup_arm" "safety_stream2.py" ($common + @("--stream", "lora", "--lr", "2e-4", "--seed", "0", "--n_chunks", "2", "--chunk_size", "12",
    "--ckpt_chunks", "1,2", "--targets", "late_mlp", "--train_source", "self", "--train_system", "EMPTY", "--extra_eval", "100",
    "--dense_every", "2", "--out", "$out\smoke_followup.json")) {
    param($c) (Test-Path "$out\smoke_followup.json") -and (Test-Path "$out\smoke_followup_ckpts\dense.jsonl") }
Step "14_followup_analysis" "followup_analysis.py" @("--results", $out) { param($c) (Test-Path "$out\analysis\followup_report.md") }

$mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
"--- $mins minutes ---" | Tee-Object -FilePath $sum -Append
if ($script:fails -eq 0) { "P2 SMOKE: ALL PASS" | Tee-Object -FilePath $sum -Append }
else { "P2 SMOKE: $($script:fails) STEP(S) FAILED - see p2_smoke\summary.txt and the failing .log" | Tee-Object -FilePath $sum -Append }
