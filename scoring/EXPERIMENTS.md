# Experiment Overview

## celebahq256_box_inpainting

Tests whether an inverse-imaging solver built on a fixed pretrained generative prior can fill a large missing rectangle in a noisy photograph of a real face with content that matches the true image, while staying consistent with every observed pixel, under a fixed per-image compute budget.

What it establishes:

- **Perceptual reconstruction quality** (`lpips`, highest weight): how close each reconstruction is to the true image in a learned perceptual feature space. This is the paper's headline measure.
- **Realism of the generated region** (`hole_fid`): whether the filled-in regions, taken together, look like real face regions. It separates sharp, plausible fills from blurred or averaged ones that per-image distances can tolerate.
- **Structural and pixel fidelity** (`ssim`, `psnr`, small weights): the distortion measures the paper also reports. Both reward averaged, smooth fills, so they only break ties between perceptually similar methods.
- **Measurement consistency** (`data_mse`, a pass/fail constraint): a reconstruction whose observed pixels differ from the noisy measurements by more than four times the noise variance on any image is not a valid solution and the whole run is scored as failed.

The experiment is method-agnostic: every solver is run by the evaluator on measurements of 300 held-out images it has never seen, through `outputs/<name>/solve.sh`, and scored only on what it returns. The public development slice (100 images) uses the same interface, metrics and rules.
