# Research Direction

## Research Problem

The benchmark studies training-free inverse imaging with a pretrained generative prior: recovering a clean image from an incomplete, noisy measurement with a fixed flow-matching model, a known measurement operator and a fixed budget of model evaluations.

## Core Contribution

The paper's contribution is a variational posterior formulation for flow-matching priors that combines prior-driven restoration with exact measurement consistency. Improvements should stay in the family of training-free posterior inference with the given flow prior.

## Approach Scope

Scientists may change how the prior is used within the budget: the objective and its time weighting, the time schedule and stopping point, how noise is drawn or guided along the trajectory, initialisation, how and when measurement consistency is enforced, step sizes, and how a final reconstruction is formed from the 50 evaluations. Offline calibration on the public calibration images is allowed.

## Out of Bounds

Do not train or fine-tune networks, use other pretrained models or other face images, exceed 50 prior evaluations per image, change the measurement operator, read the evaluator's files, or evaluate on a different test set. Smoothing or averaging reconstructions to raise PSNR/SSIM is not progress on this problem: the ranking is dominated by perceptual metrics.
