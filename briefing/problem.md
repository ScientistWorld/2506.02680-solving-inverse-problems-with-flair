# Problem Definition

## Research Question

Recover a clean image from an incomplete or degraded observation, such as a masked image or a low-resolution image, when the forward measurement operator is ill-posed and many clean images could explain the same observation.

## Why It Matters

Strong image priors can restore plausible fine details in difficult inverse problems, but useful restorations must also remain consistent with the actual measurements. A good solver should improve perceptual quality without hallucinating content that contradicts the observed pixels or low-resolution measurements.

## Success Criteria

A successful method produces high-quality reconstructions with strong similarity to the held-out clean image, preserves measurement consistency under the known forward operator, and works across at least inpainting and super-resolution settings.
