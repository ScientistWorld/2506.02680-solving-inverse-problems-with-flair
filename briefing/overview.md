# Overview

- **Paper ID:** 2506.02680
- **Title:** Solving Inverse Problems with FLAIR
- **Domain:** Computer Vision / Inverse Imaging
- **TL;DR:** FLAIR uses flow-matching generative priors as a training-free variational regularizer for image restoration while separately enforcing hard measurement consistency.

## Short Summary

The paper tackles ill-posed image restoration (inpainting, super-resolution, motion deblurring). Its solver alternates flow-prior regularisation with hard data-consistency updates, adds deterministic trajectory adjustment, and calibrates the regulariser by time step. Main results use Stable Diffusion 3 on FFHQ and DIV2K at 768 px; an additional pixel-space experiment uses a rectified-flow model trained on CelebA-HQ 256.

## This Gym

The gym rebuilds the paper's pixel-space inpainting experiment (Table 5): the same public rectified-flow CelebA-HQ 256 prior, real CelebA-HQ faces, one box of about a third of the image per instance, 0.5% noise, 50 prior evaluations per image, LPIPS / FID / SSIM / PSNR. Methods are run by the evaluator on 300 hidden instances through `outputs/<name>/solve.sh`.

## Key Results

- Paper (pixel space, inpainting, 1000 images): FLAIR LPIPS 0.097, SSIM 0.831, PSNR 21.87; DDNM 0.158 / 0.732 / 18.31; DPS and PiGDM 0.195 / 0.689 / 20.49.
- This gym (hidden test, 300 images): FLAIR LPIPS 0.0788, hole FID 41.1, SSIM 0.852, PSNR 23.73; DDNM 0.0846 / 41.4 / 0.856 / 23.53; DPS 0.1013 / 39.1 / 0.831 / 22.39; PiGDM 0.1652 / 141.7 / 0.783 / 19.12. Removing trajectory adjustment or the calibrated weight worsens LPIPS and FID; removing hard data consistency breaks the measurement constraint.
