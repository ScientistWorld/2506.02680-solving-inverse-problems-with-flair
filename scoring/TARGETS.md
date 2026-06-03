# Evaluation Targets

## Primary: scaled_pixel_inpainting

Tests restoration quality when a central region is missing from the observed image.
- **Paper-aligned primary metric**: `ssim` (higher is better), matching the paper's reported metric.
- **Gym diagnostics**: `hole_ssim` and `hole_psnr` measure the hidden region directly, while `hole_hf_cosine` tracks hidden-region edge structure.
- **Constraint**: `data_mse` must remain low so observed pixels are preserved. This is a benchmark-only hard-consistency metric; the paper reports hard data consistency as part of the method but does not provide a table value for this residual.
- **Diagnostic variants**: the score file includes additional reference submissions that intentionally stress the measurement-consistency constraint. A future improvement should keep or improve the strongest bundled method's quality while preserving low `data_mse`.
- **How to run**: `bash scripts/reproduce.sh` regenerates method outputs and writes `scoring/scores.json`. `bash scripts/evaluate.sh --runs ... --names ...` can also be used to score any compatible output directories.
