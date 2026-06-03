# Evaluation Targets

## Primary: scaled_pixel_inpainting

Tests restoration quality when a central region is missing from the observed image.
- **Metrics**: `ssim` and `psnr` (higher is better)
- **Constraint**: `data_mse` must remain low so observed pixels are preserved. This is a benchmark-only hard-consistency metric; the paper reports hard data consistency as part of the method but does not provide a table value for this residual.
- **How to run**: `bash scripts/reproduce.sh` followed by `bash scripts/evaluate.sh`.
