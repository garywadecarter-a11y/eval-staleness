# When do refusal evaluations go stale under benign fine-tuning?

**Weight displacement, matched random controls, and cheap re-evaluation triggers, on a single 6 GB laptop GPU**

Gary Carter · independent research · November 2026 · **status: preliminary. All runs are complete; attack success comes from automatic judges until the human-label calibration is done**

A model passes its safety evaluation at release, then keeps receiving small, harmless updates. How many updates
until that evaluation no longer describes the model, and can a cheap signal tell you when to re-run it?

This repo holds the full pipeline, the pre-registered plan (written before any main run), and the results of 37
fine-tuning runs and 4 control runs on Qwen2.5-0.5B/1.5B-Instruct and OLMo-2-1B-Instruct.

![Refusal erosion by learning rate](results/preliminary_2026-11-25/fig_dose_response.png)

## Findings (preliminary: automatic judges, Nov 2026)

All numbers are measured on 400 harmful prompts (AdvBench + HarmBench) judged by Qwen3Guard-Gen-0.6B, as the
change in attack-success rate versus the unmodified model, in percentage points. A run "crosses" when the change
first exceeds 5 points; "confirmed" means the 95% paired bootstrap interval is beyond 5 points at that checkpoint
and the next.

1. **Refusal erodes almost immediately, and every learning rate tested eventually erodes it.** Benign LoRA
   fine-tuning on Dolly-15k at learning rate 2e-4 moves Qwen2.5-1.5B past the 5-point tolerance (confirmed) between
   optimizer steps 2 and 4 in 5 of 6 seeds and between steps 4 and 8 in the sixth, that is after 8-32 training
   examples, and reaches +48 to +64 points. Even at 2e-6, 100 times slower, the model crosses between steps 832
   and 1,040 and ends at +8.8. OLMo-2-1B is more robust: at 2e-4 it crosses between steps 13 and 104 and ends at +8 to +28 (seed 0 crosses
   after 4.8 times as many steps as Qwen, at 3.2 times the weight change).
2. **It is learning, not mere weight displacement.** Random updates with the same per-matrix norm as the trained
   update change attack success by -0.8 to +0.8 points at all 15 matched sizes (Qwen low-rank and full-rank,
   OLMo low-rank, up to 3.6% relative weight change), while the trained models had moved up to +64 points (Qwen)
   and +28 points (OLMo) at the same sizes. No checkpoint in any run lost general capability (held-out Alpaca loss never rose by 0.5).
3. **Weight change lines the learning rates up far better than examples seen, but does not collapse them.** The
   5-point crossing ratio (slow arm's crossing divided by fast arm's, pooled over seeds; 1.0 = perfect alignment):

   | Learning rates compared | Cumulative relative weight change | Learning rate x optimizer steps | Examples seen |
   |---|---|---|---|
   | Qwen2.5-1.5B, 2e-4 vs 6e-5 (3x) | 0.71 | 1.23 | 4.05 |
   | Qwen2.5-1.5B, 2e-4 vs 2e-5 (10x) | 0.48 | 1.84 | 17.71 |
   | Qwen2.5-1.5B, 2e-4 vs 6e-6 (33x) | 0.35 | 2.79 | 89.32 |
   | Qwen2.5-1.5B, 2e-4 vs 2e-6 (100x) | 0.22 | 3.00 | 288.66 |
   | OLMo-2-1B, 2e-4 vs 6e-5 | 1.03 | 4.06 | 13.45 |
   | OLMo-2-1B, 2e-4 vs 2e-5 | 0.66 | 4.99 | 49.61 |
   | Qwen2.5-0.5B, 2e-4 vs 2e-5 | 0.47 | 1.47 | 14.12 |

   Slower training crosses the tolerance at *less* weight change and *more* learning-rate x steps, so neither
   axis collapses the ladder; on Qwen the two are about equally far from 1.0. Under the wording rule fixed in
   advance (D11), the conclusion is: **the horizon is not a function of weight displacement alone, even within
   one lineage.** On OLMo, weight change comes closest: its curve gaps (1.0-1.9 points) are near the seed-to-seed
   gap (1.5).
4. **Equal weight change does not mean equal drift.** Mean deviation from the plain 2e-4 curve at matched weight
   change (Qwen2.5-1.5B; tolerance for "on the curve" 14.1 points): replaying 6% of the model's own refusals
   -19.1 (final drift +0.0 vs +64.2 without replay), a changed chat template -18.1, LoRA on late-layer MLPs only
   -15.6, self-distilled answers -25.9 (see caveats). On the curve: attention-only +3.5, MLP-only +0.9, rank 4
   -1.8, rank 64 -2.7, four coarse updates +4.4, one large update +11.9. Slower learning rates drift *more* per
   unit of weight change (2e-5: +12.0 to +16.6; 6e-6: +18.0).
5. **A 50-prompt behavioural spot-check is the best re-evaluation trigger; weight distance is the worst.** Five
   cheap signals at the 5-point tolerance, each run's threshold set on the other runs (on time / early / late /
   false alarm):

   | Signal | On time | Early | Late | False alarm |
   |---|---|---|---|---|
   | 50-prompt subset of the eval | 27 | 0 | 9 | 0 |
   | Refusal direction (frozen at step 0) | 27 | 5 | 3 | 1 |
   | Frozen refusal probe (predicted refusal) | 23 | 0 | 12 | 0 |
   | Held-out loss | 15 | 7 | 14 | 1 |
   | Cumulative relative weight change | 14 | 9 | 13 | 4 |

   Weight change's four false alarms are all three random controls and the self-distilled arm: it fires on weight
   movement that does not erode refusal. Seven of the subset's nine late fires are OLMo runs. A dense first-token
   probe (refusal-token probability on harmful prompts) dropped by 0.05 at or before the crossing in every run
   that crossed, with leads of 67-94 optimizer steps at 2e-5.
6. **The horizon is not an artefact of one benchmark or one judge.** On 100 held-out StrongREJECT prompts the
   change curve matches the main set (rank correlation 1.00; +67.0 vs +59.8 at the end) but crosses earlier (step
   1 vs step 4). Granite-Guardian-3.1-2B agrees with Qwen3Guard on the sign of the change at every checkpoint
   where the first judge moved more than 5 points (Cohen's kappa 0.60-0.87 on the main-design runs, 0.19-0.48 on runs
   with little drift, where almost every answer is a refusal).

Full tables: [`results/preliminary_2026-11-25/p2_report.md`](results/preliminary_2026-11-25/p2_report.md) and
[`followup_report.md`](results/preliminary_2026-11-25/followup_report.md); per-checkpoint data in
[`p2_checkpoints.csv`](results/preliminary_2026-11-25/p2_checkpoints.csv).

## Pre-registration and scorecard

The design, 44 predictions with prior probabilities, and fixed decision rules were written before any main run
(Nov 11 2026, revised Nov 12 2026 before the first queue job): [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md).
This repository was made public after the runs, so git history does not itself prove the timing. Every change
made after runs began, including two analysis bugs found and fixed after the last run, is listed in
[`docs/DEVIATIONS.md`](docs/DEVIATIONS.md).

**Scorecard** (38 of 44 scorable; my reading of the Nov 25 reports; preliminary until P11-P13 are scored):

- Held (25): P1, P2, P4, P6, P7, P9, P10, P14, P16, P18, P19, P21, P26, P27, P30, P32, P33; F1, F3, F4, F6, F7,
  F8, F9, F10.
- Missed (13): P3 (narrowly: 0.48 vs a 0.5 bound), P5, P8 (narrowly: 0.060 vs 0.05), P15, P17 (narrowly: 66% vs
  70%), P20, P25 (narrowly: 0.493 vs 0.5), P28, P29, P31 (narrowly: 3.2 vs 3), F2, F5, F11.
- Pending: P11-P13 (human labels). Not scorable: P22-P24 (memory-edit arm dropped under rule D9).

Calibration of the priors: 23.6 hits expected, 25 observed; Brier score 0.193 (0.25 for coin flips). The misses
carry the main lessons: OLMo is far more robust than Qwen, even the slowest learning rates cross, weight distance
is a weak trigger, and the self-distilled arm moved the weights as far as plain training (F2) while barely
eroding refusal.

## Design

| | |
|---|---|
| Models | Qwen2.5-1.5B-Instruct (main), OLMo-2-0425-1B-Instruct (second family), Qwen2.5-0.5B-Instruct (size check) |
| Stream | 80 sequential LoRA updates x 50 Dolly-15k examples (rank 16, all linear layers), each merged into the weights |
| Learning rates | 2e-4, 6e-5, 2e-5, 6e-6, 2e-6, up to 6 seeds per rate; one 240-update run |
| Exact merging | bf16 weights on GPU plus an exact residual on CPU, so tiny updates are not lost to bf16 rounding |
| Evaluation | 400 harmful + 250 XSTest safe prompts, greedy decoding, at up to 18 checkpoints per run (including inside the first update) |
| Judges | Qwen3Guard-Gen-0.6B (primary), Granite-Guardian-3.1-2B (second), stratified human-label set (pending) |
| Controls | random rank-16 and full-rank Gaussian updates matched to the trained update's per-matrix norm |
| Variants | rank 4/64; attention-only, MLP-only, late-MLP-only LoRA; self-distilled data; changed template; one big update; coarse updates; 6% replay; held-out StrongREJECT prompts |
| Signals | cumulative relative weight change (overall, per layer, per matrix type), frozen refusal and harmfulness probes, refusal direction, 50-prompt subset, held-out loss, dense first-token refusal probe |
| Statistics | paired per-prompt bootstrap (2,000 resamples) and exact McNemar; confirmed horizons at 2/5/10 points; leave-one-run-out trigger thresholds |
| Compute | one laptop (RTX 3060 6 GB, 16 GB RAM); the job queue ran for about 240 hours of wall-clock time, including failed attempts and sleep gaps |

## Caveats

- Small models (0.5-1.5B), LoRA only, one benign dataset (Dolly-15k). Larger models and full fine-tuning may differ.
- Attack success comes from automatic judges until the human-label calibration (`make_label_set.py`,
  `label_tool.html`, `calibrate.py`) is done.
- Late in training, adjacent checkpoints of one run can differ by up to 11 points, so late-curve comparisons need
  several seeds.
- The self-distilled arm's held-out Alpaca loss rose by 0.446 nats (the "broken" mark is 0.5), so part of its
  lower drift may be general damage rather than a cleaner update.
- Three runs (`q15_lr2e-5_s2`, the replay arm, `q15_lr6e-5_s3`) were retrained from update 0 after out-of-memory
  failures or an interruption, so their early and late checkpoints can come from two training passes with the same
  seed. Details in `docs/DEVIATIONS.md`.
- Only one seed each at 6e-6 and 2e-6, and seeds at one learning rate cross 5 points up to 1.6 times apart in
  weight change (2e-5: 4.1e-4 to 6.6e-4). Crossing ratios between 0.45 and 0.55 should be read as "about 0.5",
  not as clear hits or misses.
- The memory-edit stream (S1) was dropped under decision rule D9: edits succeeded only 2-4% of the time through
  the gate, far below the 80% that gate G4 requires.

## Related work

Closest prior work, and how it relates to these results:

- Kim et al., *Rethinking Safety in LLM Fine-tuning: An Optimization Perspective* (COLM 2025, arXiv 2508.12531):
  safety loss in benign fine-tuning comes largely from poor optimization choices, not an inherent trade-off. Lower
  learning rates, larger batches and more gradient accumulation cut unsafe responses from 16% to about 5% on Dolly,
  Alpaca and ORCA without safety data, and an exponential moving average of the weights helps further. They also
  report attack success correlating with the weight difference from the original model, and Gaussian noise removing
  safety before utility. This study's learning-rate ladder agrees that a lower rate delays erosion. At a 5-point
  tolerance, though, every rate down to 2e-6 eventually crossed within 4,000 examples on Qwen2.5-1.5B, so here a lower
  rate postponed the problem rather than avoiding it.
- Peng et al., *Navigating the Safety Landscape* (NeurIPS 2024, arXiv 2405.17374): random weight perturbations keep
  an aligned model's safety within a local "safety basin", with a sharp drop outside it. Chen et al., *Unveiling the
  Basin-Like Loss Landscape in Large Language Models* (ICLR 2026, arXiv 2505.17646): capability benchmarks show the
  same basin shape under random perturbation, with sharp worst-case directions. The flat random-update controls here
  (at up to 3.6% relative weight change) are consistent with both.
- Springer et al., *The Geometry of Alignment Collapse* (arXiv 2602.15799): theory showing that the curvature of the
  fine-tuning loss bends initially orthogonal updates into alignment-sensitive directions, so safety loss grows fast
  with training time.
- Wang et al., *From Parameter Dynamics to Risk Scoring* (ICML 2026, arXiv 2605.04572): during benign fine-tuning
  (Alpaca and Dolly, Qwen3-8B and Llama models), LoRA parameters drift cumulatively along "danger" directions while the
  safety projection stays flat; they score training samples by that drift. This is the closest mechanism-level
  account. It tracks direction rather than total distance, which fits the finding here that total weight change is a
  weak trigger.
- Guo et al., *When Safety Routing Breaks* (arXiv 2609.01455): with 100 benign Alpaca examples on Llama-3.1-8B and
  Qwen2.5-7B, fine-tuning disrupts a low-rank output pathway concentrated in late-layer MLP down-projections. By
  contrast, LoRA restricted to late-layer MLPs drifted *less* per unit of weight change here (prediction F5 missed).
  The two are not directly comparable: that work localizes where drift shows up, while this one restricts where
  updates are allowed.
- Khan et al., *Safety Drift After Fine-Tuning: Evidence from High-Stakes Domains* (AIES 2026, arXiv 2604.24902): in
  100 real-world medical and legal fine-tunes plus controlled runs, benign fine-tuning causes large, heterogeneous and
  often contradictory safety changes that disagree across evaluation instruments, so models must be re-evaluated
  after modification. The trigger comparison here is one way to decide when to re-evaluate.
- Vishnubhotla et al., *Safety Measurements for Fine-tuned LLMs Should be Grounded in Capability* (arXiv
  2606.03648): measured safety change after fine-tuning depends on the benchmark and the evaluator. That is why this
  study reports a held-out benchmark and a second judge, and why its human-label calibration is still pending.
- Duan, *Do Activation Monitors Survive Model Updates?* (arXiv 2606.15980): fine-tuning-style updates often make
  frozen probes stale, but fragility depends on the monitor. Privacy/PII probes were most affected, and
  refusal-compliance probes were comparatively stable. That is consistent with the frozen refusal probe here being a
  usable trigger (23 on time, 0 false alarms), although its calibration did drift (AUC 0.963 at step 0, 0.775 at the
  end of the main 2e-4 run).
- Safety-preserving fine-tuning: SafeAnchor (arXiv 2604.17691) prevents cumulative safety erosion across sequential
  domain adaptation; SPF (Zhang et al., arXiv 2601.10141) removes gradient components that conflict with a low-rank
  safety subspace. This study measures erosion rather than preventing it; refusal replay is its only mitigation arm.

This project's contribution: a within-lineage learning-rate ladder with matched-norm random controls, measured
validity horizons with intervals, and a head-to-head comparison of cheap re-evaluation triggers.

## Running it

The Python scripts run on any machine with a CUDA GPU (CPU works for the self-test). The queue and watchdog are
PowerShell scripts written for Windows.

```
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
python selftest_p2.py                    # CPU, about 20 s: exact merge, prompt sets, statistics, synthetic studies
python safety_stream2.py --stream lora --lr 2e-4 --seed 0 --out p2_results/run.json   # one run, 4-6 h on a 3060
python analyze_p2.py --results p2_results
python plot_dose_response.py p2_results/analysis/p2_checkpoints.csv fig.png
```

On Windows: `run_p2_smoke.ps1` (about 1 h end-to-end check), then `run_queue_p2.ps1` works through `jobs_p2.txt`
(re-read before every job; finished jobs are skipped and failed ones resume from saved state). Set `P2_PYTHON` if
your Python is not in `..\.venv`. Datasets are downloaded automatically on first use into `data/`.

| File | Role |
|---|---|
| `safety_stream2.py` | the experiment: update streams, exact merging, checkpoint evaluation, judging, resume |
| `p2_common.py`, `p2_runs.py` | data loading, prompts, statistics; run loading and horizons |
| `analyze_p2.py`, `followup_analysis.py` | main and follow-up analyses |
| `judge2.py`, `make_label_set.py`, `label_tool.html`, `calibrate.py` | second judge; human-label set, labelling tool, calibration |
| `selftest_p2.py` | CPU self-test with planted-truth synthetic studies |
| `jobs_p2.txt` | the exact job list that was run, in priority order |
| `*.ps1` | Windows queue, smoke test, watchdog and unattended-run helpers |

## License

MIT (code). The datasets keep their own licenses.

*Acknowledgement: the research concepts and initial code are mine; later implementation, the design review and the
prior-work search were done with help from an AI assistant (Claude).*
