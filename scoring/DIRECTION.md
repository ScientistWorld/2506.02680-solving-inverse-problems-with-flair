# Research Direction

## Research Problem

The benchmark studies inverse imaging with generative priors: recovering a clean image from an incomplete, noisy measurement while respecting the known measurement operator.

## Core Contribution

The paper's contribution is a training-free, flow-matching variational posterior formulation that combines prior-driven restoration with explicit measurement consistency. Improvements should remain in this family of flow-prior or variational posterior methods for inverse problems.

## Approach Scope

Scientists may alter the flow prior (as long as it is built only from the training images), timestep weighting and calibration, posterior parameterisation, trajectory adjustment, consistency optimisation, the number of solver steps, and how posterior samples are combined. The method should solve the inverse problem through a generative prior and the known measurement operator.

## Out of Bounds

Do not replace the task with a supervised image-to-image regression model trained to map observations directly to targets. Do not use external pretrained models or external images. Do not change the measurement operator, read the evaluator's files, or evaluate on a different test set.
