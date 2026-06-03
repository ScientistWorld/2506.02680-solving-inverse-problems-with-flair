# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-03 08:30] - method_runs
- Continuing audit reset the working milestone one level below the previous claim.
- Reviewed the method, evaluator, scoring files, scripts, and paper table values.

### [2026-06-03 08:30] - core_claim
- Packaged a scaled pixel-space FLAIR reproduction for inpainting with the paper's flow-matching regularizer, calibrated timestep weights, deterministic trajectory adjustment, and hard data-consistency projection.
- Reproduced the minimum central claim on a non-trivial synthetic inverse-problem benchmark: FLAIR improves PSNR and SSIM over the pseudoinverse baseline while preserving measurement consistency.
- Current scores: pseudoinverse PSNR 18.78, SSIM 0.655, data MSE 1.14e-6; FLAIR PSNR 22.45, SSIM 0.670, data MSE 0.0.

### [2026-06-03 08:30] - core_claim
- Restored `core_claim` after audit: the implementation contains identifiable FLAIR steps and the evaluator reads saved method outputs independently.
- Fixed a reference-labeling issue by renaming the paper-reported pixel-space baseline from `pseudoinverse` to `ddnm` in `scoring/reference.json`.
- Fixed the `--no-hdc` ablation path before submitting an ablation job.

### [2026-06-03 08:45] - secondary_claims
- Job `698e1f26-585` completed the inpainting ablation suite and `python validate.py --compare` passed in the compute container.
- Full FLAIR remained above the local pseudoinverse baseline: PSNR 22.45 vs. 18.78, SSIM 0.670 vs. 0.655, with exact data MSE 0.0.
- The no-HDC ablation supports a secondary component claim: SSIM drops to 0.339 and data MSE rises to 8.21e-3 when measurement consistency is disabled.
- The no-DTA and no-calibration variants did not degrade on this scaled benchmark, so those component claims are not reproduced here.

## Stop Justification
- Completed at milestone `secondary_claims`; the core inpainting claim and hard-data-consistency component are reproduced, but SR4 and the DTA/calibration component ablations are not successful on this scaled benchmark.
