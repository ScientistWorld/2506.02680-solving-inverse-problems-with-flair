# Overview

- **Paper ID:** 2506.02680
- **Title:** Solving Inverse Problems with FLAIR
- **Domain:** Computer Vision / Inverse Imaging
- **TL;DR:** FLAIR uses flow-matching generative priors as a training-free variational regularizer for image restoration while separately enforcing hard measurement consistency.

## Short Summary

The paper tackles ill-posed image restoration problems such as inpainting, super-resolution, and motion deblurring. Its solver alternates flow-prior regularization with hard data consistency updates, adds deterministic trajectory adjustment, and calibrates the regularizer by timestep. The reported results show large perceptual-quality gains over several posterior-sampling baselines on FFHQ and DIV2K, with an additional pixel-space CelebA-HQ experiment showing the approach is not limited to latent diffusion backbones.

## Key Results

- On FFHQ 768, the paper reports LPIPS 0.213 for x8 super-resolution and 0.184 for inpainting, outperforming the compared baselines.
- In pixel space on CelebA-HQ 256, the paper reports FLAIR SSIM 0.831 for inpainting and 0.712 for super-resolution.
- The reproduction package includes the official released SD3 code plus a compact executable pixel-space benchmark that preserves the FLAIR update procedure.
