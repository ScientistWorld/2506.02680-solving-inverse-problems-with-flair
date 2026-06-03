# Paper's Method

## Key Contribution

FLAIR is a training-free variational solver for inverse imaging problems that uses a flow-matching generative prior while enforcing hard consistency with the observed measurement.

## Approach

The method represents the unknown clean image as the mean of a deterministic variational posterior. It traverses flow-matching time from noise toward data, compares the learned velocity field with the reference velocity of the variational distribution, and updates the image estimate with that regularizer. After each prior update, it separately optimizes the data term so the current reconstruction agrees with the known forward operator. FLAIR also calibrates the regularizer weight from offline conditional flow-matching error estimates and uses deterministic trajectory adjustment to replace part of the random noising path with a model-predicted endpoint.

## Main Claims

The primary claim is that flow-matching priors can solve inverse imaging problems with better perceptual reconstruction quality than prior diffusion- and flow-based posterior samplers while preserving data consistency. Secondary claims are that deterministic trajectory adjustment improves sample quality and diversity, calibrated timestep weighting improves robustness, and the same idea works in both latent-space SD3 experiments and pixel-space flow-model experiments.
