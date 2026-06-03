# Problem Definition

## Research Question

Recover a clean image from an incomplete observation when the forward measurement operator is ill-posed and many clean images could explain the same measurement. The shipped benchmark focuses on center-mask image inpainting.

## Why It Matters

Strong image priors can restore plausible fine details in difficult inverse problems, but useful restorations must also remain consistent with the actual measurements. A good solver should improve perceptual quality without hallucinating content that contradicts the observed pixels.

## Success Criteria

A successful method produces high-quality reconstructions with strong similarity to the held-out clean image while preserving measurement consistency under the known inpainting operator.
