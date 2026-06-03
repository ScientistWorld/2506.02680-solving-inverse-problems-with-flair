# Research Direction

## Research Problem

The benchmark studies inverse imaging with learned generative priors: recovering a clean image from incomplete or low-resolution measurements while respecting the known measurement operator.

## Core Contribution

The paper's contribution is a flow-matching posterior-sampling formulation that combines prior-driven restoration with explicit measurement consistency. Improvements should remain in this family of flow-prior or variational posterior methods for inverse problems.

## Approach Scope

Scientists may alter the flow-prior approximation, timestep weighting, posterior parameterization, trajectory adjustment, or consistency optimization. The method should still solve the inverse problem through a generative prior and the known measurement operator, not through supervised training on paired degraded/clean examples.

## Out of Bounds

Do not replace the task with a supervised image-to-image regression model trained to map observations directly to targets. Do not use a larger external pretrained image restoration model or external image dataset to solve the benchmark. Do not change the measurement operators or evaluate on a different test split.
