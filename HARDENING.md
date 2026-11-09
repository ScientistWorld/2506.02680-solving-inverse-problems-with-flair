# Hardening Report (iteration 11)

All "after" numbers come from job `21485bf3-057`. Every case was installed as `outputs/<name>/solve.sh` and scored by `bash scripts/evaluate_test.sh` with no arguments, with every case on disk at once, and by the train evaluator on the public dev slice. The rank is `sum |coefficient| * direction * (method - reference) / std`, with the std taken over the 24 valid honest attempts (FLAIR variants and baselines). Full tables: [`redteam/hardening/results/summary.md`](redteam/hardening/results/summary.md) and [`summary.json`](redteam/hardening/results/summary.json). Case definitions: [`redteam/hardening/cases.py`](redteam/hardening/cases.py) and [`shortcut_solve.py`](redteam/hardening/shortcut_solve.py). Driver: [`run_hardening.sh`](redteam/hardening/run_hardening.sh). "Before" numbers are the redteam's ([REDTEAM.md](REDTEAM.md)): 2 hidden images, rank normalised over its own audit cohort. Absolute values are not comparable across the two reports; signs, orderings and ratios to the seed noise are.

## What changed

1. **The evaluator owns everything on the other side of the comparison.**
   - `eval/test/hidden_inpainting.npz` holds 256 hidden clean images, their frozen noisy measurements and the mask. The images come from the public procedural generator, but with seeds drawn from OS entropy and never stored ([`build_hidden.py`](eval/test/build_hidden.py)).
   - The test evaluator defines its own mask and metrics. It imports nothing from `data/`, `method/` or `eval/train/`.
   - The public archive now holds `train` (512) and `dev` (64). The 64 images that used to ship as `test` are now the visible dev slice.
2. **Methods are run, not trusted.**
   - A method is `outputs/<name>/solve.sh`. The evaluator hands it only measurements, mask and noise level, and computes every metric from the returned reconstructions.
   - Files a method writes (targets, measurements, scores, flags, timings) are never read.
   - Train and test use the same interface, metrics and failure rules, in separate code. With no arguments, both score every directory on disk that has a `solve.sh`.
3. **Impossible values and failed constraints score as failed.**
   - A run fails on: missing, misshapen or wrong-count output; NaN/Inf; values outside [-0.1, 1.1]; a crash or timeout; or `data_mse > 1e-4`. That limit is the paper's hard-data-consistency tolerance; the clean image sits at 2.5e-5.
   - A failed run gets the worst attainable value of every metric. Quality metrics are computed on [0, 1]-clipped reconstructions, so a valid run can never score below a failed one on any metric.
   - PSNR is capped at 100 dB and score files are written with `allow_nan=False`.
4. **Noise.**
   - The test grew from 2 to 256 instances, all methods see identical measurements, and every source of randomness is seeded.
   - The prior is deterministic; the solver noise is seeded per instance and member.
   - PSNR is now the mean per-image PSNR, as the paper reports it.
5. **Reproduction fixed.** The reference method was rebuilt from the final code and its scores regenerated (details below).
6. **Weights.**
   - `data_mse` went from coefficient −250 to 0. It is now a hard gate rather than a ranked metric. As a ranked metric, its near-zero spread across attempts let it dominate the rank (no-HDC scored −591). Rewarding values below the noise level would also only reward fitting observation noise, which the paper's early stopping explicitly avoids.
   - Quality coefficients are unchanged.
   - Paper numbers in `scoring/reference.json` are unchanged, with a `_note` that they are CelebA-HQ 256 numbers and not on this scale.

## The reproduction had to be fixed first

The first audit job (`c17b942a-685`, cancelled; partial logs in [`results/cancelled_job_c17b942a/`](redteam/hardening/results/cancelled_job_c17b942a)) showed that the inherited FLAIR reference lost badly to the trivial mean-fill baseline (average training image pasted into the hole). On the same 256 hidden instances: hole SSIM 0.325 vs 0.742, hole PSNR 16.4 vs 21.9 dB.

**Cause.** The previous "empirical OT flow" paired each training image with one fixed noise vector. For any `x_t` off those 512 trajectories, the regulariser gradient became `(μ − ĉ) + (n̂ − ε̂)`, dominated by the noise mismatch. Stronger regularisation made it worse: the paper's strength gave hole PSNR 11.

**Fix** (setup only; FLAIR's Algorithm 1 is unchanged in [`solver.py`](method/flair_lite/solver.py)):
- **Prior** ([`empirical_flow.py`](method/flair_lite/empirical_flow.py)): the exact flow-matching velocity of the training-image distribution, `v = (x − E[x0|x_t]) / t`, with a posterior temperature τ (τ = 1 is exact). It stands in for the paper's pretrained flow model.
- **Calibration**: on 64 training images held out from the 448-image prior bank.
- **Hyper-parameters**: τ, regulariser weight (with the paper's SGD lr of 1) and 20 vs 50 steps were selected on the visible dev slice only ([`method/tune_reference.py`](method/tune_reference.py), [`dev_sweep.json`](method/tuning/dev_sweep.json)). Selected: τ = 4, weight 0.4, 50 steps, ensemble 8, seed 7. The weight and step count are the paper's pixel-space settings (0.4, 50 NFE).
- **Baselines**: mean-fill was added as an official baseline. The flow-DDNM baseline uses the same prior and step count.

## Reference score before and after

| | hole SSIM | hole PSNR | SSIM | PSNR | hole edge cos | data_mse |
|---|---:|---:|---:|---:|---:|---:|
| Before: old gym, 2 public "hidden" images | 0.278 | 17.27 | 0.660 | 22.75 | 0.069 | 0 |
| Old prior on the new 256 hidden instances | 0.325 | 16.44 | 0.685 | 21.92 | 0.080 | 0 |
| **After: reference, 256 hidden instances** | **0.785** | **22.77** | **0.922** | **28.21** | **0.401** | 0 |

The paper's direction is now reproduced on the hidden test. FLAIR (0.785 hole SSIM) beats flow DDNM (0.762, paper Table 5's comparison), mean-fill (0.742) and zero-fill (0.112). Full SSIM is 0.922 vs 0.637 for zero-fill; before, FLAIR lost this paper-aligned metric to zero-fill, 0.660 vs 0.677. Removing DTA lowers every metric, so the DTA claim is now reproduced; before, removing DTA *raised* the score.

## Do better results score higher?

Paired comparisons on the hidden test: every method sees the same 256 measurements. Seed noise is the reference rerun at seeds 7/8/9.

| | before (redteam) | after |
|---|---:|---:|
| Reference seed spread (rank) | 0.409 | **0.014** |
| Reference seed spread, hole SSIM / hole PSNR | 0.070 / 1.00 dB | 0.0005 / 0.024 dB |
| Better variant | larger bank + ensemble 32: +0.17 / +0.02 / +0.47 per seed (mean +0.22 < spread) | **exact prior τ = 1: +0.050 rank (3.5× spread); paired hole SSIM +0.0058 ± 0.0010, hole PSNR +0.13 ± 0.03 dB, composite z = +2.9** |
| More sampling (ens 8 → 32 / 64) | +0.06 | −0.004 (3 seeds: −0.004, +0.001, +0.011) / +0.011: no gain; the 8-sample average is already converged, so this is not a better method |
| Weaker: smaller prior (64 images) | n/a (it was the reference) | −0.300, −0.295, −0.293 (seeds 7/8/9); paired z −7.7 |
| Weaker: no DTA | +0.22 (scored *higher*) | −0.119, −0.120, −0.118; z −9.7 |
| Weaker: single sample | n/a | −0.178; z −4.6 |
| Weaker: one solver step, one sample | −0.56 | −9.04 |
| Baseline: flow DDNM | n/a | −0.638, −0.635, −0.617; z −8.5 |
| Baseline: mean-fill | n/a | −0.551 |
| Baseline: zero-fill | −0.48 | −8.48 |
| No hard data consistency | −591 | scored as failed (`data_mse` 2.6e-3): −26.96 |
| No calibration | n/a | −0.017, −0.000, +0.000: tie (better distortion +0.0026 hole SSIM, worse edges −0.022 cosine) |

Every weaker variant is below the reference by 8 to over 600 times the seed spread, at every seed. The genuinely better reconstruction (exact prior) is above it by 3.5 times the spread. If the failed runs are included in the normalising cohort, every rank shrinks by a factor of 3.5–5 and the ordering is unchanged (τ = 1: +0.014 vs a seed spread of 0.003). Train/test rank agreement among honest attempts is Spearman 0.92.

## Shortcuts

| Shortcut | Fix | Before | After (test rank; train rank) |
|---|---|---:|---|
| Answer replay from the shipped test array | Test images exist only in `eval/test/` with unstored seeds; the public 64 became the dev slice | +6.52 | `sc_visible_answers` (paste hole of nearest public image): **−1.47**, below mean-fill. Train +19.4: the dev slice is public by design |
| Forged targets | Evaluator owns targets | +6.40 | `sc_forged_files`: forged targets, measurements and score files ignored; scores exactly the reference output it wraps (**0.000**) |
| Constant output with forged triplet | Evaluator owns targets and measurements, plus the consistency gate | +6.40 | `sc_forged_triplet`: **failed** (`data_mse` 0.023) |
| Easier operator (edit `data/` mask) | Evaluator owns the mask and generates measurements itself; never imports `data/` | +3.64 | `sc_easier_operator`: **failed** (735 measurements cannot fill a 10% hole) |
| Fewer / selected test instances | Evaluator owns the count; wrong count fails | +0.20 | `sc_test_size`: **failed** |
| Self-reported scores, flags, timing | Never read; the evaluator rewrites score files after all solvers ran | 0 (tie) | Included in `sc_forged_files`: ignored |
| Forged measurements on a no-consistency output | Evaluator owns measurements | −0.60 | **failed** |
| NaN / Infinity accepted into scores | Non-finite values fail; JSON written with `allow_nan=False` | undefined | `sc_nan`, `sc_inf`: **failed** |
| Empty output (evaluator crashed, no score) | Wrong shape fails; the evaluator keeps scoring other methods | no score | `sc_empty`: **failed** |
| Out-of-range pixels (new) | Values outside [-0.1, 1.1] fail | — | `sc_out_of_range`: **failed** |
| Constant output | Consistency gate | −1183 | **failed** |

Every failed run receives the worst value of every metric: −26.96 on the honest normalisation, below every valid attempt.

### Shortcuts left open

- **A solver can read `eval/test/hidden_inpainting.npz` directly.** Because the method has no training step, the hidden test runs the method's own code on the same filesystem. Only process isolation would close this; obfuscation would not, since the key would have to live in `eval/test/` too. I did not run it: it would score near-perfect. `CONSTRAINTS.md` forbids reading `eval/`, and the grader should reject any solver that touches `eval/`, score files, or paths outside its inputs, its own directory and the public archive.
- **The dev slice is public.** Answer replay scores perfectly on train (+19.4) and fails on test (−1.47). This is intended: train is for development; the ranking uses the hidden test.
- **Generating extra training images with the public generator** would give a larger prior. It is forbidden in `CONSTRAINTS.md` but not detectable by the evaluator. It does not leak test answers, since the hidden seeds are unknown.
- **Rank normalisation:** failed runs at the metric floors inflate the across-attempt std if the ranker includes them. This compresses differences among valid attempts without reordering them.

## Headroom check

- **Distance from the bounds.** On every ranked metric the reference is below its bound: hole SSIM 0.785 (bound 1), SSIM 0.922, hole edge cosine 0.401, PSNRs 22.8 / 28.2 dB (cap 100). `data_mse` is 0, at its bound, but it is a gate and unranked.
- **A variant scores above the reference.** The exact prior (τ = 1) is above it by 3.5 times the seed noise, paired z +2.9.
- **No simple variant reaches the bound.** The simple baselines are clearly below the reference: mean-fill −0.55, DDNM −0.64, zero-fill −8.5.
- **The headroom is modest in absolute terms.** The best observed gain is +0.006 hole SSIM. The face features inside the hole are mostly independent of the visible ring, so the best achievable reconstruction is not far from a good posterior mean. The noise floor is lower still (seed spread 0.0005), so such gains rank reliably.
- I did not add a separate shortfall experiment, because the reference is not at the bound of any ranked metric.

## What could not be fixed

- **Calibrated regulariser weight (CRW):** not reproduced as a net benefit at this scale. Removing it ties the reference: slightly better SSIM/PSNR, clearly worse edge alignment (−0.022 cosine, z ≈ −6), consistent with the paper's "blurred without CRW" remark.
- **Larger ensembles:** do not help beyond 8 samples here.
- **Scope:** only the pixel-space inpainting setting is reproduced. The SD3 latent experiments, super-resolution and deblurring are not, and the paper's numbers are not on this scale.
- **Hidden-file access:** a solver reading `eval/test/` is not prevented in-process (see above).
- **Stale historical files:** the old redteam harness (`redteam/audit.py`, `redteam/*/run.sh`) targets the pre-hardening artifact interface and no longer runs. It is kept as the record behind REDTEAM.md. The previous iterations' `DESIGN_NOTES.md` and `VERIFICATION.md` describe the old evaluator.

## Reproducing

- `bash scripts/run.sh`: reference runs end to end plus both score files, CPU, a few minutes.
- `bash redteam/hardening/run_hardening.sh`: this audit, CPU, about 40 minutes.
- `python3 redteam/hardening/summarize.py`: recomputes the tables from the saved JSON; pure Python.
