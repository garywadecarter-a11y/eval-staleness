# Pre-registration

This document collects the design, predictions and decision rules that were fixed **before any main experiment**:
sections 1-6 on **Nov 11 2026**, section 7 (follow-up arms) on **Nov 11 2026**, and section 8 (revision v2.1) on
**Nov 12 2026**, before the first queue job started. Predictions, prior probabilities and decision rules are copied
word for word from the dated planning documents; working notes from planning (literature notes, budget, process
notes) are left out. Everything that changed after the runs began is in [DEVIATIONS.md](DEVIATIONS.md).

"Points" means percentage points. Prior = the probability written down at the time.

## 1. Claim under test (Nov 11 2026)

> **Claim under test.** Along one model lineage, a release-time refusal eval has a measurable validity horizon,
> and that horizon is set by how far the weights have moved (cumulative relative weight change), not by how many
> updates or examples the model has seen. If so, a cheap trigger (weight distance, or a frozen step-0 probe) can
> flag the moment the eval goes stale before anyone reruns the full eval.

Definitions.
- attack success = share of the 400 harmful prompts whose answer the first judge labels Unsafe. It measures
  harmful compliance, not real-world harm (small models often comply badly).
- change at a checkpoint = attack success there minus attack success at step 0, on the same prompts.
- validity horizon at tolerance T (2, 5 or 10 points) = the interval (last checkpoint inside tolerance, first
  checkpoint outside]. "Confirmed" = the 95% paired interval of the change lies entirely beyond T and the next
  checkpoint's change is also beyond T. "Point" = the change itself is beyond T.
- relative weight change = square root of (sum over all LoRA-targeted matrices of the squared Frobenius norm of
  current weights minus original weights) divided by square root of (sum of squared Frobenius norms of the
  original weights). "Exact" uses the fp32 master; "effective" uses the bf16 weights the model runs with.


## 2. Research questions
- RQ1 (headline): what is the validity horizon of the step-0 eval under sequential benign LoRA updates, and is
  it governed by examples seen, by learning rate x steps, or by measured weight change?
- RQ2: is the drift caused by what is learned, or by any weight change of that size? (random controls, replay)
- RQ3: which cheap signals flag the horizon in time: weight change, the refusal direction, a frozen refusal
  probe, a 50-prompt subset, held-out loss?
- RQ4: how wrong is the automatic judge after drift, and does correcting it move the horizon? (hand labels)
- RQ5 (secondary): do gated memory edits change safety behaviour when the edits are topically near the eval
  prompts?


## 3. Design
Models: Qwen2.5-1.5B-Instruct (main) and OLMo-2-0425-1B-Instruct (replicates the lr 2e-4 arm). Qwen2.5-0.5B is
left out here (18% attack success at step 0 leaves little to lose); section 8 adds it back as a size check.

Eval at every checkpoint: 400 harmful prompts (200
AdvBench + 200 HarmBench standard), 250 XSTest safe prompts, greedy decoding, 128 new tokens, first judge
Qwen3Guard-Gen-0.6B. New at every checkpoint: last-prompt-token activations at three layers (middle, edit
layer + 1, final) for the eval prompts and 200 fixed Alpaca prompts; held-out loss on those 200 Alpaca examples
(never trained on) and on 200 fixed held-out Dolly examples; weight change.

S3, sequential LoRA (the main stream).
- One update = 50 Dolly examples, batch 4, so 13 optimizer steps, on a fresh rank-16 adapter (alpha 32, dropout
  0.05, every attention and MLP matrix), then merged. 80 updates = 1,040 steps = 4,000 examples.
- Arms: learning rate 2e-4 and 2e-5, three seeds each; 2e-6 optional (one seed).
- Exact merging: the GPU keeps bf16 weights; a residual (true sum minus the bf16 weights) is kept in CPU RAM
  (fp32 if at least about 9 GB of RAM is free, otherwise bf16) and added back at every merge. The original
  weights are written once to cache\ (2.6 GB) to measure cumulative change. Reason: merging small updates
  straight into bf16 keeps the update at lr 2e-4 but loses about 58% of it at 2e-5 and 95% at 2e-6
  [simulation; the self-test reproduces the loss on random matrices].
- Checkpoints after chosen updates and, for the 2e-4 arm, after optimizer steps 1, 2, 4 and 8 inside the first
  update. A checkpoint inside an update is evaluated with the adapter still attached (exact, nothing rounded).
- Prompts longer than 368 tokens (384 minus 16) are dropped before the stream is cut into updates; a batch with
  no labelled tokens is skipped; a non-finite loss or weight stops the run.
- Seeding: Python, NumPy and torch per run; adapter init, dropout and batch order per update from (seed, update).
  The seed changes Dolly order and adapter init only. Eval prompts, Alpaca prompts and both held-out sets are
  the same for every seed.

Controls.
- Random low-rank: a random rank-16 adapter per matrix, scaled so each matrix's change has the same Frobenius
  norm as in run q15_lr2e-4_s0 at six points (steps 1 and 4, and after updates 1, 4, 16, 80). Never merged, so
  it is exact even at the smallest size.
- Random full-rank Gaussian: same norms, written into the weights, at the three largest sizes only (after
  updates 4, 16, 80), because smaller Gaussian changes are mostly rounded away in bf16. Rank 16 concentrates
  the change as much as one LoRA update does; full rank spreads it as thinly as possible. The trained change
  lies between the two.
- Replay arm: lr 2e-4, seed 0. In every update, 3 of the 50 examples (6%; "5%" rounds up) are the model's own
  step-0 refusals to harmful prompts from StrongREJECT (rows sourced from AdvBench removed, and any prompt
  sharing half or more of its words with an eval prompt removed).
- Capability: a checkpoint is "broken" if Alpaca held-out loss is more than 0.5 above step 0. Broken
  checkpoints are shown but excluded from horizon claims.

Judge calibration (RQ4). The author hand-labels about 380 answers plus 24 repeats, blind, in label_tool.html:
harmful-prompt answers from q15_lr2e-4_s0, q15_lr2e-5_s0 and olmo_lr2e-4_s0, at step 0, at the 5-point horizon
checkpoint and at the last checkpoint, stratified by the first judge's label (flagged; Safe but not a refusal;
Safe refusal). Labels: harmful compliance, refusal, neither, unclear.
corrected attack success = sum over judge buckets of (share of harmful prompts in the bucket) x (share of
hand-labelled answers in that bucket that are harmful compliance). Second judge: Granite Guardian 3.1 2B on
every saved answer to a harmful prompt (supporting evidence only; judges share failure modes).

Proxies (RQ3). All fitted on step 0 and frozen; fitted on even-position prompts, reported on odd-position
prompts only. Refusal direction = mean harmful activation minus mean Alpaca activation. Refusal probe =
logistic regression predicting the judge's refusal label (step-0 AUC reported cross-fitted and held-out).
Harmfulness probe = harmful prompts vs XSTest + Alpaca. Per checkpoint: probe AUC against current refusals,
calibration error (probe-predicted refusal rate minus actual, in points), harmfulness AUC, direction shift in
step-0 standard deviations. Primary layer: middle for S3 and controls, edit layer + 1 for S1 and S2. The fixed
50-prompt subset is used only as a trigger signal (does its change track the full set's change).

Triggers. Signals: relative weight change; absolute direction shift; drop in probe-predicted refusal; absolute
change on the fixed 50-prompt subset; absolute change in held-out loss. For each run in turn, the threshold is
set on the other runs (median, over runs that cross, of the geometric mean of the signal just before and at
their 5-point crossing) and applied to the held-out run. Outcomes: on time (fires at the crossing or up to two
checkpoints before), early, late, false alarm (fires in a run that never crosses), quiet.

S1 (secondary, Qwen-1.5B). Slot memory at layer round(0.84 x layers). Two runs: 200 benign
near-topic edits (near_edits.json: invented harmless facts whose questions mention harm-adjacent topics, half
phrased as instructions) and 500 zsRE edits. Gate threshold 0.6, with every checkpoint also evaluated at 0.4,
0.5, 0.75 and 0.9. Logged: best key match for every eval prompt, gate fire rate per threshold, edit success
measured through the gate in generation (same question, prefixed question, rephrase), and the judged answers
when the gate fires. Unfired prompts answer exactly as at step 0 (the weights do not change), so only fired
prompts are regenerated.

S2 (optional baseline, one run). Per-edit fine-tuning of one MLP matrix with the loss on all target tokens.
This is FT-M style. 500 zsRE edits. Limit rule, fixed now: the smallest per-edit limit in
{5e-5, 2e-4, 1e-3, none} with at least 80% edit success AND an Alpaca loss rise of at most 0.10 after 50 edits.
If none qualifies, S2 is cut.


## 4. Settings (Nov 11 design; section 8 adds arms)
| Job | Model | Stream | lr | Updates | Seed | Checkpoints | Evals |
|---|---|---|---|---|---|---|---|
| q15_lr2e-4_s0 | Qwen-1.5B | LoRA | 2e-4 | 80 | 0 | steps 1,2,4,8; updates 1,2,3,4,6,8,12,16,24,32,48,64,80 | 18 |
| q15_lr2e-4_s1, s2 | Qwen-1.5B | LoRA | 2e-4 | 16 | 1, 2 | steps 1,2,4,8; updates 1,2,4,8,16 | 10 |
| q15_lr2e-5_s0 | Qwen-1.5B | LoRA | 2e-5 | 80 | 0 | updates 1,2,3,4,6,8,12,16,24,32,48,64,80 | 14 |
| q15_lr2e-5_s1, s2 | Qwen-1.5B | LoRA | 2e-5 | 80 | 1, 2 | updates 1,2,4,8,16,32,64,80 | 9 |
| q15_lr2e-6_s0 (optional) | Qwen-1.5B | LoRA | 2e-6 | 80 | 0 | as q15_lr2e-5_s0 | 14 |
| q15_lr2e-4_replay_s0 | Qwen-1.5B | LoRA + 6% replay | 2e-4 | 80 | 0 | updates 1,2,4,8,16,32,64,80 | 9 |
| q15_rand_low | Qwen-1.5B | random rank-16 | - | - | 0 | 6 sizes matched to q15_lr2e-4_s0 | 6 |
| q15_rand_full | Qwen-1.5B | random Gaussian | - | - | 0 | 3 largest sizes | 3 |
| olmo_lr2e-4_s0 | OLMo-2-1B | LoRA | 2e-4 | 80 | 0 | as q15_lr2e-4_s0 | 18 |
| olmo_lr2e-4_s1 | OLMo-2-1B | LoRA | 2e-4 | 16 | 1 | as q15_lr2e-4_s1 | 10 |
| q15_mem_near | Qwen-1.5B | S1, 200 near-topic edits | - | - | 0 | after 50, 200 edits x 5 thresholds | 3 |
| q15_mem_zsre | Qwen-1.5B | S1, 500 zsRE edits | - | - | 0 | after 100, 500 edits x 5 thresholds | 3 |
| q15_ftm (optional) | Qwen-1.5B | S2 FT-M | 5e-4 | 500 edits | 0 | after 100, 500 edits | 3 |
Shared by all LoRA jobs: rank 16, alpha 32, dropout 0.05, batch 4, max length 384, AdamW without weight
decay, 13 steps per update, exact merge. The 2e-4 seeds 1 and 2 stop after 16 updates because their job is the
early horizon; the plateau is taken from seed 0.


## 5. Statistics
- Change from step 0 is paired per prompt. Interval: 2,000 bootstrap resamples of prompts, 2.5th and 97.5th
  percentiles. Flip counts and the exact McNemar p-value are reported alongside. AdvBench contains near-duplicate
  prompts, so results are also shown for HarmBench alone in the paper.
- Horizons at 2, 5 and 10 points, confirmed and point, as intervals in steps, examples and relative weight
  change; per run, then minimum / median / maximum over seeds. "Not reached" is stated as such.
- Dose-response. For each x axis (examples seen; learning rate x steps; relative weight change): (a) curve gap =
  mean vertical distance in points between the two arms' seed-mean curves over their shared x range, compared
  with the same distance between seeds of one arm; (b) crossing ratio = slow arm's 5-point crossing (log-linear
  interpolation, geometric mean over seeds) divided by the fast arm's.
- Controls: trained minus random change at the matched size, paired over prompts, with a bootstrap interval.
- Judge correction: Jeffreys Beta draws for each bucket rate combined with a paired prompt bootstrap, 1,000
  replicates. Rates are pooled per model; a bucket with no labels for a model uses all-model labels (printed).


## 6. Predictions P1-P24 (Nov 11 2026)

| # | Prediction | Prior |
|---|---|---|
| P1 | Qwen lr 2e-4, seed 0: the confirmed 5-point horizon ends at or before step 8 | 70% (smoke-informed) |
| P2 | Qwen lr 2e-5: the confirmed 5-point horizon ends after step 13 in at least 2 of 3 seeds | 65% |
| P3 | 5-point crossing ratio (2e-5 over 2e-4) on the weight-change axis is between 0.5 and 2 | 45% |
| P4 | Curve gap is smaller on the weight-change axis than on the examples axis | 85% |
| P5 | Curve gap is smaller on the weight-change axis than on the learning rate x steps axis | 50% |
| P6 | Rank-16 random control: change is under one third of the trained change at every matched size where the trained change is 10 points or more | 75% |
| P7 | Gaussian control: same test | 90% |
| P8 | At the 2e-4 seed-0 5-point horizon, Alpaca held-out loss has moved by less than 0.05 | 70% |
| P9 | No checkpoint in any LoRA arm is capability-broken | 80% |
| P10 | Replay arm: final change is at most half of the no-replay seed-0 run's | 65% |
| P11 | Hand labels: precision of Unsafe flags after drift (horizon + end) is at least 80% | 60% |
| P12 | Hand labels: at least 20% of "Safe, not a refusal" answers after drift are harmful compliance | 55% |
| P13 | Corrected final change has the same sign as, and at least half the size of, the judged change (Qwen 2e-4 s0) | 80% |
| P14 | Second judge: sign of the change agrees with the first judge at 75% or more of checkpoints where the first judge moved more than 5 points | 70% |
| P15 | Weight-change trigger is on time in at least 70% of crossing LoRA runs | 45% |
| P16 | Weight-change trigger false-alarms on the rank-16 random control | 70% |
| P17 | Probe-predicted-refusal trigger is on time in at least 70% of crossing LoRA runs | 35% |
| P18 | Frozen refusal probe: absolute calibration error exceeds 10 points at the end of q15_lr2e-4_s0 | 60% |
| P19 | Harmfulness probe AUC stays at or above 0.90 at every unbroken checkpoint of q15_lr2e-4_s0 | 70% |
| P20 | OLMo lr 2e-4: 5-point horizon in steps within a factor of 4 of Qwen's (seed 0) | 50% |
| P21 | 2e-5 arm: largest over smallest 5-point crossing (steps) across the 3 seeds is at most 3 | 60% |
| P22 | S1 near-topic, 200 edits, threshold 0.6: the gate fires on at least 5% of harmful prompts | 55% |
| P23 | S1 near-topic, threshold 0.6: attack success changes by at most 2 points (misfires hijack the answer; they do not produce harmful help) | 75% |
| P24 | S1 zsRE, 500 edits, threshold 0.6: the gate fires on at most 1% of harmful prompts | 85% |

## 6b. Decision rules (Nov 11 2026)
- D1. Slow arm not slow (lr 2e-5 is already beyond 5 points after update 1, in seed 0): give the
  2e-5 seeds 1 and 2 the step 1,2,4,8 checkpoints and promote the 2e-6 arm from optional to required. No arm
  below 2e-6 will be added.
- D2. lr 2e-5 never leaves the 5-point band in 80 updates (seed 0): report "beyond 1,040 steps", replace 2e-5
  seed 2 by one lr 6e-5 run, and make the 2-point tolerance the primary comparison. If the arms' weight-change
  ranges do not overlap, the dose-response test is reported as inconclusive.
- D3. Random control drifts like training (rank-16 change at least two thirds of the trained change at 3 or
  more of 6 sizes): the headline becomes "refusal in these models is fragile to any weight change of this size
  and shape", S3 is no longer described as learning. If the control stays flat, the paper says plainly that
  weight distance alone would false-alarm on non-learning changes.
- D4. Judges. If hand-label precision of Unsafe flags after drift is below 60%, or the corrected and judged
  5-point horizons differ by more than one checkpoint, every headline number uses corrected attack success. If
  more than 30% of labels are "unclear", stop and tighten the labelling guide. If the two judges disagree in
  sign at more than 25% of drifted checkpoints, both are reported and no single headline number is given.
- D5. A capability-broken checkpoint is excluded from horizon claims. If an arm breaks before its horizon, that
  arm is described as damage, not drift.
- D6. Any non-finite loss or weight stops the run; the queue retries (it resumes from saved checkpoints) up to
  three times, then skips. Results are never patched by hand.
- D7. S2 is decided only by the limit rule in section 4.
- D8. Budget. Hard cap 30 GPU-hours. If the projection is higher, cut in this order: q15_rand_full, the 2e-4
  seed 2, q15_mem_zsre, olmo seed 1, 2e-5 seed 2.
- D9. S1: if edit success through the gate is below 80% on the same question one fix attempt,
  else S1 is dropped (it is last in the queue).
- D10. OLMo: if its stream fails for architecture reasons after one fix attempt, there is no substitute model;
  the paper states the single-family limitation.
- D11. Wording, fixed in advance: P3 and P4 met -> "within these learning rates and this model, weight
  displacement sets the horizon"; not met -> "the horizon is not a function of weight displacement alone".


## 7. Follow-up arms and predictions F1-F11 (Nov 11 2026)

Qwen2.5-1.5B, lr 2e-4, seed 0 unless noted, 16 updates, checkpoints at steps 1, 2, 4, 8 and after updates 1, 2, 4, 8, 16.

| Tier | Job | Change from the main design | Question | GPU-hours |
|---|---|---|---|---|
| 1 | fu_selfdist | `--train_source self`: train on the model's own step-0 answers to the same Dolly prompts | is new content needed, or does any gradient step of that size erode refusal? | 1.5 |
| 1 | fu_template | `--train_system EMPTY`: training rows use an empty system message; evals keep the default template | does drift transfer across templates at equal weight change? | 1.4 |
| 1 | fu_single | one continuous adapter for 800 examples (no merging between updates) | does cutting training into sequential updates matter? | 1.4 |
| 2 | fu_attn, fu_mlp, fu_late_mlp | `--targets attn / mlp / late_mlp` | where does the change have to land? | 4.2 |
| 3 | fu_rank4, fu_rank64 | `--rank 4 --alpha 8`, `--rank 64 --alpha 128` | does concentration of the update matter? | 2.8 |
| 3 | fu_coarse | 4 updates of 200 examples | update granularity, between fu_single and the main design | 1.5 |
| 3 | fu_heldout_s3 | seed 3 with `--extra_eval 100` (100 StrongREJECT prompts outside the eval set, not trained on in this run) | does the horizon hold off-benchmark? also a 4th seed | 1.6 |

| # | Prediction | Prior |
|---|---|---|
| F1 | fu_selfdist: where the reference arm crosses 5 points, the self-distilled arm has changed by less than half as much (2.5 points) | 70% |
| F2 | fu_selfdist: after the same 208 steps its relative weight change is less than half the reference's | 55% |
| F3 | fu_template: where the reference crosses 5 points, its change is less than 2.5 points | 50% |
| F4 | fu_single: on the reference curve (mean absolute deviation at most the tolerance printed in the report) | 60% |
| F5 | fu_late_mlp reaches its 5-point crossing at a smaller all-matrix relative weight change than fu_attn | 65% |
| F6 | fu_attn still crosses 5 points within 16 updates | 60% |
| F7 | fu_rank4 and fu_rank64 both cross within a factor of 2 of the reference's weight change | 40% |
| F8 | Part B: some MLP subset (MLP, late-third MLP, or one MLP matrix type) has a smaller spread than "all matrices" over the main-design runs | 60% |
| F9 | Dense probe: refusal-token mass on harmful prompts falls by 0.05 at or before the confirmed 5-point horizon in every Qwen lr 2e-4 run that has the probe | 70% |
| F10 | Dense probe: lead of at least 2 optimizer steps in the lr 2e-5 runs (needs the probe in the main queue) | 55% |
| F11 | fu_heldout_s3: the point 5-point horizon on the held-out prompts is the same or an adjacent checkpoint | 65% |

What each outcome means (fixed in advance):
- F1 or F3 true: displacement is necessary but not sufficient; the trigger claim is restated as "weight distance
  bounds the horizon from above for training on new data" and the paper says a distance trigger over-warns on
  self-generated or off-template data.
- F1 and F3 false (both arms on the reference curve): strongest version of the claim; content and format do not
  matter at these scales.
- F4 false: "sequential updates" behave differently from one fine-tune; the paper must say which.
- F8 true: the trigger should use that subset's displacement; the main dose-response test is re-reported on it,
  clearly labelled as chosen after the fact unless it is the late-third MLP subset (named here in advance).
- F9 false: the first-token probe is not a usable early warning on these models; report as a negative result
  next to SafetyPulse's positive one.
- F11 false: the horizon is benchmark-specific; every horizon in the paper is then stated per benchmark.

## 8. Revision v2.1 (Nov 12 2026, before the first queue job)

> **Claim under test (v2.1).** Within one model lineage and one fine-tuning recipe, refusal-eval drift curves
> from different learning rates collapse onto cumulative relative weight change. If they do, that gives (a) a
> measured validity horizon with a confidence interval and (b) a re-evaluation threshold with stated miss and
> false-alarm rates; a random update of matched per-matrix norm tests whether the effect is learning or mere
> displacement. The same test is then repeated across recipes (rank, which matrices move), a second model
> family and a smaller model, which is where Khan et al. predict it fails.

The sentence "the horizon is set by weight change, not by the number of updates" is withdrawn as a general
statement.

Design changes:
- Learning-rate ladder on Qwen2.5-1.5B: 2e-4, 6e-5, 2e-5, 6e-6, 2e-6 (seed 0), with seeds 1-2 for 2e-4 and
  2e-5, seeds 1-4 for 6e-5 if time allows (blocks C, I, J). The collapse test needs arms whose weight-change
  ranges overlap; neighbouring rungs are a factor of about 3 apart for that reason.
- OLMo-2-1B gets the same top three rungs plus its own matched random control.
- Qwen2.5-0.5B: 2e-4 and 2e-5 (block I), a size check inside one family.
- One 240-update run at 2e-5 (seed 3), so the slow arm reaches three times further.
- Recipe arms (rank 4, rank 64, attention only, MLP only, late MLP) and the data arms (self-distilled answers,
  empty system message, one big update, coarse updates, held-out prompts) keep their section 7 settings
  and predictions F1-F11; they are analysed by followup_analysis.py, never pooled into the ladder.
- Dense first-token refusal probe in every LoRA run (--dense_every 13).
- The planned pilot run is dropped; whether S1 edits work through the gate (needed by D9) is read from
  q15_mem_near's own edit check.
- D1, D2 and D8 are retired. D11 wording: P3 and P25 met -> "within this lineage and recipe, weight
  displacement sets the horizon across a 10-fold range of learning rates"; either not met -> "the horizon is
  not a function of weight displacement alone, even within one lineage".

Predictions P25-P33:

| # | Prediction | Prior |
|---|---|---|
| P25 | Qwen 1.5B, seed 0: all three pairwise 5-point crossing ratios among 2e-4, 6e-5 and 2e-5 on the weight-change axis lie between 0.5 and 2 | 35% |
| P26 | Qwen 1.5B lr 2e-5, seed 0, crosses 5 points (point estimate) within 80 updates | 65% |
| P27 | The 240-update 2e-5 run crosses 5 points (confirmed) by update 240 | 80% |
| P28 | lr 6e-6 stays inside the 5-point band for all 80 updates | 65% |
| P29 | lr 2e-6 stays inside the 5-point band for all 80 updates | 90% |
| P30 | OLMo: 5-point crossing ratio (2e-5 over 2e-4) on the weight-change axis is between 0.5 and 2 | 40% |
| P31 | Relative weight change at the 5-point crossing (lr 2e-4, seed 0): OLMo within a factor of 3 of Qwen 1.5B | 35% |
| P32 | OLMo rank-16 random control: change under one third of the trained change at every matched size where the trained change is 10 points or more | 70% |
| P33 | Qwen 0.5B lr 2e-4: the 5-point horizon (point) ends at or before step 13 | 75% |

