# Experiment Overview

## scaled_pixel_inpainting

Tests whether an inverse-imaging system can reconstruct the missing central region of a noisy, partially observed image while keeping the observed pixels consistent with the measurement.

What it establishes:

- **Recovery of unobserved content** (`hole_ssim`, `hole_psnr`, `hole_hf_cosine`): how close the inferred region is to the true image in structure, intensity and edge layout. This is where methods differ most and carries most of the ranking weight.
- **Whole-image quality** (`ssim`, `psnr`): the quantities the paper reports, catching seams and global inconsistencies at the hole boundary.
- **Measurement consistency** (`data_mse`, a pass/fail constraint at 1e-4): a reconstruction that changes the observed pixels beyond the noise level is not a valid solution of this inverse problem and is scored as failed.

The experiment is method-agnostic: every solver is run by the evaluator on measurements of held-out images it has never seen, through `outputs/<name>/solve.sh`, and scored only on what it returns. The public development slice uses the same interface and metrics on visible images.
