# Problem Definition

## Research Question

Recover a clean image from an incomplete, noisy observation when the forward measurement operator is ill-posed and many clean images could explain the same measurement. The shipped benchmark is center-mask image inpainting on 32x32 grayscale face-like images: a 17x17 central region (about 28% of the pixels, covering eyes, nose and mouth) is unobserved, and the observed pixels carry Gaussian noise with standard deviation 0.005.

## Data

`data/scaled_synthetic/synthetic_faces.npz` holds 512 training images (the only image data a method may learn from or build a prior on) and 64 public development images. A separate held-out set of 256 images from the same generator is used for the test; methods only see its measurements.

## Why It Matters

Strong image priors can restore plausible content in difficult inverse problems, but useful restorations must also remain consistent with the actual measurements. A good solver should improve reconstruction quality in the unobserved region without contradicting the observed pixels.

## Success Criteria

A successful method produces reconstructions with high similarity to the held-out clean images, above all inside the unobserved region, while keeping its observed pixels consistent with the measurements (`data_mse <= 1e-4`). Methods are run on measurements they have not seen; see `briefing/evaluation.md` for the interface.
