# Reproduction Milestones

**Current: core_claim**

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

## Stop Justification
- Completed at milestone `core_claim`; only one inverse-problem setting is successful, so higher milestones are not claimed.
