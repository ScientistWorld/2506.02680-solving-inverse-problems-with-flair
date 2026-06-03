# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-03 08:30] - core_claim
- Packaged a scaled pixel-space FLAIR reproduction for inpainting with the paper's flow-matching regularizer, calibrated timestep weights, deterministic trajectory adjustment, and hard data-consistency projection.
- Reproduced the minimum central claim on a non-trivial synthetic inverse-problem benchmark: FLAIR improves PSNR and SSIM over the pseudoinverse baseline while preserving measurement consistency.
- Current scores: pseudoinverse PSNR 18.78, SSIM 0.655, data MSE 1.14e-6; FLAIR PSNR 22.45, SSIM 0.670, data MSE 0.0.

## Stop Justification
- Completed at milestone `core_claim`; only one inverse-problem setting is successful, so higher milestones are not claimed.
