# Evaluation Targets

## Primary: celebahq256_box_inpainting

Restoration of 256x256 CelebA-HQ face photographs with one missing rectangle (112-160 px per side, about a third of the image) and Gaussian noise (sigma = 0.005) on the observed pixels, using the frozen rectified-flow CelebA-HQ prior with at most 50 prior evaluations per image. 300 held-out test instances; 100 public development instances.

- **Primary metric**: `lpips` (lower is better), the paper's headline perceptual metric.
- **Ranked metrics** (coefficients in `scoring/reference.json`): `lpips` 1.0, `hole_fid` 0.5, `ssim` 0.1, `psnr` 0.05. Perceptual quality dominates; SSIM and PSNR, which favour averaged fills, break ties.
- **Constraint**: every instance's `data_mse` (observed-pixel residual against the noisy measurements) must be at most 1e-4. A violation, or a malformed, non-float, non-finite or out-of-range output, fails the run with every metric at its worst value. `data_mse` itself is not ranked. The 50-evaluation budget is a protocol rule (`scoring/CONSTRAINTS.md`).
- **Reference levels on the hidden test** (`scoring/scores_test.json`): the reference method scores LPIPS 0.0788, hole FID 41.1, SSIM 0.852, PSNR 23.73 dB. Posterior-sampling baselines with the same prior and budget: DDNM 0.0846 / 41.4 / 0.856 / 23.53, DPS 0.1013 / 39.1 / 0.831 / 22.39, PiGDM 0.1652 / 141.7 / 0.783 / 19.12. Prior-free fills: harmonic 0.2224 / 247.7, zero fill 0.3091 / 341.9.
- **Diagnostic variants** in the score files: three component ablations of the reference method. One of them violates the measurement constraint and is scored as failed by design.
- **Noise level**: rerunning the reference with five seeds moves LPIPS by up to 0.0020, hole FID by up to 2.7, SSIM by 0.0022 and PSNR by 0.26 dB (rank standard deviation about 0.019). Single-run differences of that size are not meaningful; compare several seeds when a gain is small.
- **How to run**: set up a method as `outputs/<name>/solve.sh` (see `briefing/evaluation.md`), then `bash scripts/evaluate_train.sh` (public dev slice). `bash scripts/reproduce.sh` rebuilds and scores the reference runs (GPU).
