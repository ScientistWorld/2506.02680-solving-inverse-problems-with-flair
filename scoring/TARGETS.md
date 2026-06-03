# Evaluation Targets

## Primary: scaled_pixel_inpainting

Tests restoration quality when a central region is missing from the observed image.
- **Metrics**: `ssim` and `psnr` (higher is better)
- **Constraint**: `data_mse` must remain low so observed pixels are preserved. This is a benchmark-only hard-consistency metric; the paper reports hard data consistency as part of the method but does not provide a table value for this residual.
- **Diagnostic variants**: the score file includes component-removal baselines. A future improvement should keep or improve `flair` quality while preserving low `data_mse`; the no-measurement-consistency variant is expected to violate this constraint.
- **How to run**: `bash scripts/reproduce.sh` regenerates method outputs and writes `scoring/scores.json`. `bash scripts/evaluate.sh --runs ... --names ...` can also be used to score any compatible output directories.
