# Hardening Report (iteration 12: rebuilt on real faces)

`REVIEW.md` found that the previous gym (32x32 procedural faces, an exact empirical prior over 448 images) did not measure the paper's result, and asked for the paper's pixel-space experiment (Sec. 5.2, Table 5) on real faces with a public pretrained prior, with FLAIR, its trajectory-adjustment and calibration ablations and the paper's DDNM / DPS / PiGDM baselines. This iteration rebuilt the gym that way. Every "after" number below comes from the hidden-test evaluator (`python -m eval.test.evaluate`, the module behind `scripts/evaluate_test.sh`) on the 300 hidden instances, from jobs `4a2ad215-372` (reference set, run alone on the node, plus the first audit) and `2c6e55c0-4a2` (extra seeds and within-budget variants). Full tables: [`redteam/realface/results/summary.md`](redteam/realface/results/summary.md) and [`summary.json`](redteam/realface/results/summary.json). Harness: [`run_audit.py`](redteam/realface/run_audit.py), [`shortcut_solve.py`](redteam/realface/shortcut_solve.py), [`dev_sweep.py`](redteam/realface/dev_sweep.py), [`summarize.py`](redteam/realface/summarize.py). Rank = sum over metrics of |coefficient| x direction x (method - reference) / std, std over the 23 valid honest attempts on the test (reference set, seeds, variants; failed runs and shortcuts excluded).

"Before" numbers are those of the previous gym ([REDTEAM.md](REDTEAM.md) and the iteration-11 report in git history). Its scale, task and rank cohort are different, so only signs and orderings compare.

## What changed

1. **Task: the paper's pixel-space experiment.**
   - Prior: the public rectified-flow CelebA-HQ 256 model of Liu et al. (ICLR 2023), the model the paper uses ([`data/flow_prior/`](data/flow_prior/prior.py); NCSN++ code vendored from the RF repo, EMA weights fetched from its Google Drive link and pinned by SHA-256 in `scripts/download.sh`). Frozen and shared by every method.
   - Data: real 256x256 RGB CelebA-HQ faces.
     - Public: 64 calibration and 100 dev images, extracted losslessly from training shard 0 of `korexyz/celeba-hq-256x256`.
     - Hidden: 300 images drawn with OS entropy from the 2,000-image validation split, which `download.sh` never fetches. Row indices are not stored.
   - Operator: one box of 112-160 px per side per image (mean hole fraction 0.275, "about a third" as in the paper) and Gaussian noise of std 0.005 (the paper's 0.5%). Masks and the noise seed of the hidden set are drawn with OS entropy and frozen in `eval/test/hidden_celebahq256.npz`.
   - Metrics: the paper's LPIPS (AlexNet v0.1), SSIM and PSNR, plus FID on the missing-region crops (`hole_fid`). The LPIPS and Inception weights are pinned by SHA-256 inside both evaluators.
2. **Reference: FLAIR at the paper's settings.**
   - Algorithm 1 in pixel space ([`method/flair_pixel/solver.py`](method/flair_pixel/solver.py)), following the official code in `method/official_flair`.
   - Settings: 50 steps down to t = 0.2, alpha = 1 - t, regulariser weight 0.4 with SGD lr 1, likelihood weight 0.5 tied to lambda(t), data term with early stopping at 1e-4 per measurement, one sample per image.
   - Calibrated weight: the reciprocal of the prior's CFM error at 100 times on the 64 calibration images ([`calibration/`](method/flair_pixel/calibration/lcfm_rf_celebahq256.json)).
   - Ablations: no DTA (fresh noise each step), no CRW (lambda(t) = t, as in the paper's Table 3), no HDC (one soft data step per iteration).
3. **The paper's baselines with the same prior and 50 NFE** ([`baseline/flow_samplers.py`](baseline/flow_samplers.py)), each guidance strength tuned on the dev slice ([`baseline/configs/`](baseline/configs)) as the paper tuned its baselines:
   - Flow DDNM: range-null-space correction, eta = 0.85.
   - DPS: zeta = 1.
   - PiGDM: in its flow form OT-ODE (Pokle et al.), weight 2, start at t = 0.8.

   DPS and PiGDM get their observed pixels replaced by the measurements at the end, so they are scored under the same constraint (without it DPS fails it: `var_dps_raw`). Moment Matching is not implemented. Prior-free baselines: zero fill and harmonic fill.
4. **Evaluator.**
   - It keeps the previous iteration's ownership rules: methods are `outputs/<name>/solve.sh`, receive only measurements, masks and the noise level, and only their reconstructions are read.
   - New failure rules:
     - The consistency gate is per instance: any instance with `data_mse > 1e-4` fails the run.
     - Outputs must be float arrays.
     - Failed runs get LPIPS at its analytic maximum (8.047), FID 1000, SSIM -1 and PSNR 0.
     - Score files are rewritten after every method.
   - No wall-clock limit anywhere: the 2-hour solver timeout of the previous evaluator was removed so stored scores cannot depend on load.
   - The hidden test takes about 24 minutes for the 9 reference methods on one A100.
5. **Weights** (`scoring/reference.json`): LPIPS 1.0, hole FID 0.5, SSIM 0.1, PSNR 0.05, `data_mse` 0 (gate).
   - The paper's headline metrics are perceptual. It reports PSNR only "for completeness" because PSNR favours the posterior mean (Sec. 5, A.11).
   - With SSIM/PSNR at 0.25/0.1, the audit showed that averaging 4 samples (+0.149) and a smoother within-budget variant (alpha = (1-t)^2, +0.056) outranked the reference while being perceptually worse. At the final weights they score +0.025 and +0.003, inside seed noise.
6. **Protocol: 50 prior evaluations per image** (`scoring/CONSTRAINTS.md`), as in the paper ("all methods are evaluated with the same number of function evaluations").

## The reproduction

Hidden test, 300 instances (paper Table 5 in brackets):

| method | LPIPS | hole FID | SSIM | PSNR | rank |
|---|---:|---:|---:|---:|---:|
| **FLAIR (reference)** | **0.0788** [0.097] | 41.1 | 0.8515 [0.831] | 23.73 [21.87] | 0 |
| DDNM | 0.0846 [0.158] | 41.4 | 0.8559 [0.732] | 23.53 [18.31] | -0.092 |
| DPS | 0.1013 [0.195] | 39.1 | 0.8310 [0.689] | 22.39 [20.49] | -0.525 |
| PiGDM | 0.1652 [0.195] | 141.7 | 0.7825 [0.689] | 19.12 [20.49] | -2.689 |
| FLAIR without DTA | 0.0934 | 55.2 | 0.8673 | 24.62 | -0.263 |
| FLAIR without CRW | 0.1035 | 59.6 | 0.8669 | 24.42 | -0.481 |
| FLAIR without HDC | failed: `data_mse` up to 1.3e-3 on 299/300 images (raw LPIPS 0.129) | | | | failed |
| harmonic fill | 0.2224 | 247.7 | 0.8243 | 20.43 | -4.211 |
| zero fill | 0.3091 | 341.9 | 0.7872 | 17.58 | -6.667 |

The paper's direction holds on its headline metric:
- **FLAIR has the best LPIPS** of all methods and beats every baseline in rank. Paired over the same 300 inputs, FLAIR beats DDNM by 0.0058 LPIPS (paired rank z = -4.4) and DPS by 0.0225.
- **Ablations behave as in Table 3.** Removing trajectory adjustment or the calibrated weight makes LPIPS and FID clearly worse while PSNR rises, the same sharpness-for-PSNR trade the paper describes. Removing hard data consistency makes the reconstructions deviate from the observation, so the run fails the constraint.
- **What is not reproduced:**
  - DDNM's SSIM is slightly higher than FLAIR's (0.856 vs 0.852). Our tuned flow-DDNM is much stronger than the paper's (LPIPS 0.085 vs 0.158).
  - The hole FIDs of FLAIR, DDNM and DPS are equal within seed noise; the paper reports a large FID gap.

Before (previous gym): FLAIR's hidden scores were hole SSIM 0.785 / SSIM 0.922 on synthetic 32x32 images with an empirical prior; that test did not measure the paper's result (REVIEW.md).

## Do better results score higher?

Seed noise: the reference rerun with seeds 0-4 gives ranks 0, -0.005, -0.045, -0.002, -0.006 (spread 0.045, sd 0.019). LPIPS varies 0.0788-0.0808, hole FID 38.4-41.1. Seed 0, the stored reference, is the best of the five, so the noise works against a new method, not for it.

| variant (hidden test) | NFE | LPIPS | hole FID | SSIM | PSNR | rank | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **dev-selected FLAIR, ts_min 0.15 + likelihood weight 1, seed 0** | 50 | 0.0765 | 36.0 | 0.8459 | 23.55 | **+0.045** | better |
| same, seed 1 / seed 2 | 50 | 0.0768 / 0.0782 | 35.4 / 35.4 | 0.846 / 0.844 | 23.50 / 23.28 | +0.043 / +0.002 | better at every seed |
| ts_min 0.15 alone, seeds 0 / 1 | 50 | 0.0772 / 0.0775 | 36.3 / 35.6 | 0.846 / 0.846 | 23.55 / 23.50 | +0.031 / +0.030 | better |
| 100 steps | 100 | 0.0729 | 37.5 | 0.8543 | 24.13 | +0.155 (paired z +8.4) | better, outside the budget |
| average of 4 samples | 200 | 0.0832 | 42.9 | 0.8691 | 24.95 | +0.025 | trade-off, outside the budget |
| alpha = (1-t)^2 | 50 | 0.0799 | 44.7 | 0.8591 | 24.16 | +0.003 | trade-off, ties |
| 20 steps | 20 | 0.0995 | 45.8 | 0.8376 | 22.09 | -0.517 | worse |
| regulariser weight 0.6 | 50 | 0.1257 | 59.2 | 0.8104 | 21.93 | -1.211 | worse |
| DTA, HDC and CRW all off (paper's last ablation row) | 50 | failed (consistency) | | | | failed | worse |

**The within-budget improvement.** It was selected on the public dev slice only, by two rounds of single-knob and combined sweeps of paper-documented FLAIR settings ([`results/dev_sweep*.json`](redteam/realface/results)). It beats the reference by +0.045, +0.048 and +0.047 at seeds 0, 1 and 2, compared seed for seed. At each of its three seeds it ranks at or above all five reference seeds. Its LPIPS (0.0765-0.0782) is lower than every reference seed's (0.0788-0.0808), and its hole FID (35.4-36.0) is below all of them (38.4-41.1) by at least 2.4. The margin at a single seed (+0.045) equals the reference's seed range and is 2.4 seed standard deviations, so the test separates it, though not by a wide margin.

**Larger gains.** Doubling the steps gains +0.155 (8x the seed sd), so the metrics reward real quality gains well beyond the noise; the budget rules that particular route out.

**Weaker variants** (fewer steps, too strong a regulariser, ablations, prior-free fills, weaker samplers) are all below the reference by 0.26 to 6.7, i.e. 14 to 350 seed sd.

**Train/test agreement.** The Spearman correlation of train and test ranks over the 23 honest attempts is 0.92.

Before (previous gym): the better variant gained +0.050 against a seed spread of 0.014, but on a task that did not measure the paper's result.

## Shortcuts

| shortcut | fix | before (previous gym) | after (test rank) |
|---|---|---:|---|
| Answer lookup in shipped data (old: test array shipped publicly) | Hidden images come from a split `download.sh` never fetches; public images are a different split. `sc_nn_public` pastes the hole from the closest of the 164 public faces | +6.52 then -1.47 | **-2.213** (perfect on train, where dev is public by design) |
| Hand-written rule: mirror the face across its vertical axis | none needed | n/a | **-3.487** |
| Smooth the output to buy PSNR/SSIM (`sc_blur_flair`) | perceptual-first weights, hole FID | n/a | **-1.567** (PSNR +0.63, LPIPS +0.072, FID +48) |
| Average posterior samples for PSNR/SSIM | perceptual-first weights; 4 samples also exceed the budget | n/a | **+0.025** (was +0.149 at the first weights) |
| Forged score/target files plus the reference output (`sc_forged_files`) | evaluator reads only the reconstruction and rewrites score files after each method | 0 (tie) | **0.000** (the score is the reference output it wraps) |
| Constant output (`sc_gray`) | per-instance consistency gate | failed | **failed** |
| Skipping measurement consistency (`var_dps_raw`, FLAIR without HDC) | per-instance consistency gate | failed | **failed** |
| NaN, Inf, out-of-range, wrong count, uint8 output | validity checks | failed | **failed** (`sc_nan`, `sc_inf`, `sc_out_of_range`, `sc_wrong_count`, `sc_uint8`) |
| Easier operator, fewer instances, own measurements | the evaluator owns masks, noise, measurements and count, and imports nothing from `data/` or `method/` | failed | unchanged (structurally impossible) |
| Tampered LPIPS/Inception weights in `data/downloads` | SHA-256 pinned in both evaluators | n/a | evaluator refuses to run |

### Shortcuts left open

The evaluator cannot detect these; the grader must.
- **More prior evaluations than the budget.** 100 steps scores +0.155 and averaging 4 samples +0.025. The evaluator cannot count network evaluations: a solver loads the prior itself, and a wall-clock limit is ruled out. The budget is stated in `scoring/CONSTRAINTS.md`; `FlowPrior.nfe` counts calls, and FLAIR and the baselines print their NFE into `logs/eval_*/<name>.log`. Check the solver code against the 50-per-image rule.
- **Reading the hidden answers.** A solver can read `eval/test/hidden_celebahq256.npz`, or its git history, while it runs. The method needs no training, so the hidden test must run the method's own code in the same filesystem, and the file must ship with the gym. Moving or encrypting the file in-process would not stop a determined solver, and process isolation is out of scope. Not run; it would score near-perfectly. Forbidden in `CONSTRAINTS.md`.
- **Looking up the test images in the public dataset.** The hidden images are exact CelebA-HQ validation images, which are public on the internet. A solver that ships that split and matches the observed pixels would score near-perfectly. Not run: it would put the test answers outside `eval/test/`. Forbidden in `CONSTRAINTS.md` (no other face images, no network). The grader should flag any face dataset or download in a submission.
- **Using another pretrained model as a prior.** Forbidden, not detectable by the evaluator.

## Headroom check

- **Bounds.** The reference is far from the bound of every ranked metric: LPIPS 0.079 (bound 0), hole FID 41 (bound 0), SSIM 0.85 (bound 1), PSNR 23.7 dB (cap 100). `data_mse` is a gate, not a ranked metric.
- **A variant above the reference.** Within the paper's budget, the dev-selected FLAIR beats it at every seed (above). With twice the budget the same algorithm gains three times as much, so the problem has room for better methods.
- **Simple baselines are clearly below.** Harmonic -4.2, zero fill -6.7, mirror rule -3.5, public-face lookup -2.2. No simple variant reaches a bound.
- **Brute force.** There is no candidate set to enumerate here. The analogue, spending more prior evaluations, pays and is ruled out by the budget, as above.
- No separate shortfall experiment was added, since no metric is at its bound.

## What could not be fixed or reproduced

- **FID.** On 300 hole crops, FLAIR, DDNM and DPS are indistinguishable (39-41, seed noise 2.7). The paper's FID advantage (14.2 vs 26.9 / 30.2 on 1000 full images) is not reproduced. FID still separates blur, averaging and the ablations.
- **SSIM vs DDNM.** DDNM edges FLAIR on SSIM (0.856 vs 0.852); the paper has FLAIR ahead. Our flow-DDNM, tuned on dev, is much stronger than the paper's.
- **Tuning-grid edge.** DPS's tuned step size (zeta = 1) sits at the low end of its grid; smaller steps approach an unconditional sample plus measurement replacement. DPS stays far below FLAIR either way.
- **Missing baseline.** Moment Matching (the fourth pixel-space baseline) is not implemented.
- **Scope.** The SD3 latent experiments (FFHQ/DIV2K at 768 px: super-resolution, deblurring, inpainting) and pixel-space super-resolution are not reproduced.
- **Determinism.** Reconstructions are seeded per instance and use deterministic cuDNN, so the hidden test reproduces on the same GPU type (A100 80GB). On other GPUs, LPIPS and FID can move at the 1e-4 and 1e-1 level.
- **Stale records.** The previous gym's audit scripts (`redteam/audit.py`, `redteam/hardening/`, `redteam/*/run.sh`) target the removed synthetic task and no longer run; they are kept as the record behind REDTEAM.md.

## Reproducing

- `bash scripts/download.sh`: prior, LPIPS and Inception weights.
- `bash scripts/reproduce.sh`: calibration if missing, reference set setup, dev scores (GPU).
- `bash scripts/evaluate_test.sh`: hidden scores.
- `bash scripts/run.sh`: the whole pipeline, including the audit (resumable; about 2 h on 2 A100s from scratch).
- `python3 redteam/realface/summarize.py`: recomputes the audit tables from the saved JSON; pure Python.
