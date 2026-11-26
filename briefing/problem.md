# Problem Definition

## Research Question

Recover a clean image from an incomplete, noisy observation when many clean images explain the same measurement, using a pretrained generative image model as the prior and no task-specific training. The benchmark is box inpainting of real 256x256 RGB face photographs (CelebA-HQ): in every image one rectangle of 112-160 px per side (about a third of the image, usually covering part of the face) is unobserved, and the observed pixels carry additive Gaussian noise with standard deviation 0.005 (0.5% of the [0, 1] intensity range).

## Prior and Data

- **Prior**: a frozen, publicly released rectified-flow (flow-matching) model trained on CelebA-HQ at 256x256 (Liu, Gong & Liu, ICLR 2023), wrapped in `data/flow_prior/` as a velocity field `v(x_t, t)` with `x_t = (1 - t) x_0 + t eps` (t = 1 noise, t = 0 data) on images in [-1, 1]. It is the only learned model a method may use, and it may be evaluated at most 50 times per image (see `scoring/CONSTRAINTS.md`).
- **Public images**: `data/celebahq256/public_celebahq256.npz` holds 64 calibration images (for any offline estimation a method needs) and 100 development images (the visible train slice of the evaluator). Loader: `data.celebahq256.images.load_public("calib" | "dev")`.
- **Held-out test**: 300 other CelebA-HQ images, with their masks and noise, owned by `eval/test/`. Methods only ever receive their measurements.

## Why It Matters

Large generative models are strong image priors, but turning them into reliable inverse-problem solvers is hard: the likelihood under the noisy intermediate states is intractable, the prior can pull reconstructions toward high-density images that contradict the observation, and posterior averages look blurry. A good solver produces sharp, plausible content in the missing region that matches the true image, while staying consistent with every observed pixel.

## Success Criteria

High perceptual similarity to the hidden clean images (LPIPS, and realism of the filled region measured by FID), with structural and pixel fidelity (SSIM, PSNR) as secondary measures, while every reconstruction agrees with the noisy measurements on the observed pixels to within four times the noise variance. See `briefing/evaluation.md` for the interface and `scoring/` for the exact weights and rules.
