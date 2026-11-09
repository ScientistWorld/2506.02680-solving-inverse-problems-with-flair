# Evaluation Targets

## Primary: scaled_pixel_inpainting

Restoration quality when a fixed 17x17 central region of a 32x32 image is unobserved and the rest is observed with noise (sigma = 0.005). 256 held-out test instances; 64 public development instances.

- **Paper-aligned primary metric**: `ssim` (full-image SSIM, higher is better), the metric the paper reports alongside `psnr`.
- **Ranked metrics** (coefficients in `scoring/reference.json`): `hole_ssim` 1.0, `hole_psnr` 0.6, `ssim` 0.35, `psnr` 0.2, `hole_hf_cosine` 0.25. The hidden-region metrics carry most of the weight because that is the content a method has to infer.
- **Constraint**: `data_mse <= 1e-4` (observed pixels must agree with the measurements up to the noise level). Violations, and malformed, non-finite or out-of-range outputs, score the run as failed with every metric at its worst value. `data_mse` itself is not ranked.
- **Reference levels on the hidden test** (`scoring/scores_test.json`): the reference method scores hole SSIM 0.785, hole PSNR 22.77 dB, SSIM 0.922, PSNR 28.21 dB, hole edge cosine 0.401, `data_mse` 0. Simple baselines score clearly lower: mean-fill 0.742 hole SSIM, a flow range-null-space sampler 0.762, zero-fill 0.112.
- **Diagnostic variants** in the score files: three component ablations of the reference method. One of them violates the measurement constraint and is scored as failed by design.
- **Noise level**: rerunning the reference with seeds 7, 8, 9 moves hole SSIM by at most 0.0005 and hole PSNR by 0.024 dB; differences much smaller than that are not meaningful.
- **How to run**: set up a method as `outputs/<name>/solve.sh` (see `briefing/evaluation.md`), then `bash scripts/evaluate_train.sh` (visible dev slice). `bash scripts/reproduce.sh` rebuilds the reference runs.
