# Evaluation Targets

## Primary: scaled_pixel_inpainting

Tests restoration quality when a central region is missing from the observed image.
- **Metrics**: `ssim` and `psnr` (higher is better), `hf_l1` (lower is better)
- **Constraint**: `data_mse` must remain low so observed pixels are preserved.
- **How to run**: `bash scripts/reproduce.sh` followed by `bash scripts/evaluate.sh`.

## Primary: scaled_pixel_sr4

Tests restoration quality when only a low-resolution observation is available.
- **Metrics**: `ssim` and `psnr` (higher is better), `hf_l1` (lower is better)
- **Constraint**: `data_mse` must remain low so the reconstructed image matches the low-resolution measurement.
- **How to run**: `bash scripts/reproduce.sh` followed by `bash scripts/evaluate.sh`.
