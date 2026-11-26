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

### [2026-06-03 09:05] - secondary_claims
- Aligned the standalone evaluator with the train/test evaluators by adding hidden-region PSNR, SSIM, and high-frequency cosine metrics.
- Kept `ssim` as the declared reference primary metric because it is the paper-reported quality metric, while adding hole metrics as gym diagnostics.
- Submitting a CPU refresh job to regenerate all score files inside the packaged container.

### [2026-06-03 09:07] - secondary_claims
- Re-checked the paper's method summary and confirmed the compact implementation still contains the FLAIR computational loop rather than an end-to-end surrogate.
- Reran `python validate.py --compare`; all scoring and structural checks passed.
- Left the milestone at `secondary_claims`: the inpainting core claim and hard-data-consistency component claim are supported, while a second inverse-problem setting is not yet successful.

### [2026-06-03 09:20] - secondary_claims
- Final verification passed `python validate.py --compare`.
- Updated method-agnostic documentation to match the shipped inpainting-only gym.
- Refreshed `scoring/scores.json` with hidden-region diagnostics from the completed train/test score artifacts.

### [2026-11-09 04:40] - secondary_claims
- Hardening iteration: evaluator now owns 256 hidden test instances (unstored seeds), the mask, noise and count; methods are run through `outputs/<name>/solve.sh` on measurements only; invalid output or `data_mse > 1e-4` scores as failed.
- Replaced the broken fixed-noise prior stand-in with the exact empirical flow-matching velocity (held-out calibration, dev-tuned tau/weight/steps). The old reference lost to mean-fill (hidden hole SSIM 0.325 vs 0.742); the new one scores 0.785 / 22.77 dB / SSIM 0.922 and beats flow DDNM (0.762), mean-fill (0.742) and zero-fill (0.112).
- Secondary claims reproduced on the hidden test: hard data consistency (without it the run fails the constraint) and deterministic trajectory adjustment (removing it lowers every metric, paired z −9.7). Calibrated weighting is not reproduced as a net gain (tie; only edge alignment favours it).
- Seed noise 0.014 rank; better variant (exact prior) +0.050; weaker variants −0.12 to −9. See HARDENING.md.

### [2026-11-26] - secondary_claims
- Rebuilt the gym on the paper's pixel-space experiment (REVIEW.md): real CelebA-HQ 256 faces, the public rectified-flow CelebA-HQ prior the paper uses, box inpainting with 0.5% noise, 50 NFE, LPIPS / hole FID / SSIM / PSNR on 300 hidden validation images.
- Core claim reproduced on the hidden test: FLAIR (paper settings) LPIPS 0.0788 vs flow DDNM 0.0846, DPS 0.1013, PiGDM 0.1652 (paper: 0.097 vs 0.158 / 0.195 / 0.195), PSNR 23.73 (paper 21.87), with exact data consistency.
- Secondary claims reproduced: removing deterministic trajectory adjustment (LPIPS 0.0934) or the calibrated regulariser weight (0.1035) worsens perceptual quality while PSNR rises, as in Table 3; removing hard data consistency violates the measurement constraint. Not reproduced: FLAIR's FID and SSIM advantage over DDNM (ties). SD3 latent experiments remain out of scope.

## Stop Justification
- Completed at milestone `secondary_claims`.
